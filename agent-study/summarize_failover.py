"""Publish H5 measurements from completed checkpoints and their source traces."""

import json
import re
from collections import Counter

from replay import COUNTERS, KV_USAGE, WAITING
from study import FAILOVER_BASE, RESULTS, ROOT, save
from summarize import percentile, read_jsonl, relative

FIELDS = {
    "target_elapsed_s": "Scheduled injection time from replay start, seconds",
    "kill_time_s": "Actual SIGKILL time from replay start, seconds",
    "kill_elapsed_s": "Actual SIGKILL time from replay start, seconds",
    "router_peak_held": "Peak sessions holding a survivor slot",
    "moved_sessions": "Sessions completing a turn on the survivor after original assignment to GPU 3",
    "failed_requests": "Failed upstream attempts, including interrupted streams",
    "retried_requests": "Client retry attempts",
    "detect_time_s": "Seconds from SIGKILL to first moved dispatch",
    "probe_delay_s": "Seconds from SIGKILL to first failed GPU 3 health check",
    "first_moved_ttft_p50_s": "Median first moved turn TTFT from survivor request start, seconds",
    "first_moved_ttft_p95_s": "P95 first moved turn TTFT from survivor request start, seconds",
    "first_moved_ttft_max_s": "Maximum first moved turn TTFT from survivor request start, seconds",
    "survivor_preemptions": "GPU 2 preemption increase since the final pre-kill sample",
    "survivor_peak_waiting": "Post-kill peak sampled GPU 2 engine waiting requests",
    "survivor_peak_kv": "Post-kill peak sampled GPU 2 KV fraction",
    "resident_later_p95_s": "Later-turn p95 TTFT for resident requests started after injection, seconds",
    "router_queue_peak": "Peak distinct displaced sessions waiting for router admission",
    "router_longest_wait_s": "Longest displaced session admission wait in seconds",
}


def read_checkpoint(path, size):
    sweep = json.loads(path.read_text())
    result = ROOT / sweep["results"][str(size)]
    row = json.loads(result.read_text())
    run = row["run"]
    assert sweep["status"] == "complete" and row["valid"] and run["errors"] == 0
    ready = [json.loads((ROOT / p).read_text()) for p in sweep["ready"]]
    assert {r["gpu"] for r in ready} == {2, 3}
    assert all(r["config"] == run["config"] and r["run_id"] == sweep["run_id"] == run["run_id"]
               and run["replica_gpus"][r["base_url"]] == r["gpu"] for r in ready)
    cleanup = json.loads((ROOT / sweep["cleanup"]).read_text())
    assert cleanup["memory_released"] and all(v["idle"] for v in cleanup["postrun_idle"].values())
    f = row["failover"]
    turns = read_jsonl(ROOT / row["turns_path"])
    assert len(turns) == size * run["turns"] and len({(r["turn"], r["session"]) for r in turns}) == len(
        turns
    )
    assert len(ready) == 2
    assert {(r["session"], r["turn"]) for r in turns} == {
        (session, turn) for session in f["original_assignments"] for turn in range(1, run["turns"] + 1)
    }
    survivor, victim = run["replicas"]
    assert Counter(f["original_assignments"].values()) == {survivor: size // 2, victim: size // 2}
    retries = 0
    for turn in turns:
        attempts = turn["attempts"]
        assert len(attempts) in (1, 2) and turn["stream_done"] and not turn["error"]
        if len(attempts) == 2:
            first, last = attempts
            assert first["history_sha256"] == last["history_sha256"]
            assert first["replica"] == victim and first["error"] and last["replica"] == survivor
            retries += 1
    assert retries == f["failed_requests"] == f["retried_requests"]
    assert f["moved_sessions"] == size // 2
    kill = f["kill_monotonic"]
    assert kill <= f["failed_probe_monotonic"] <= f["first_moved_dispatch_monotonic"]
    assert f["survivor_baseline"]["monotonic"] < kill <= f["survivor_first_post_sample"]["monotonic"]
    first_dispatch = min(a["dispatch_monotonic"] for t in turns if f["original_assignments"][t["session"]] == victim
                         for a in t["attempts"] if a["replica"] == survivor)
    assert first_dispatch == f["first_moved_dispatch_monotonic"]
    assert first_dispatch - kill == f["detect_time_s"]
    probes = f["probes"]
    assert all(p["ok"] for p in probes if p["replica"] == survivor)
    assert [p["ok"] for p in probes if p["replica"] == victim].count(False) == 1
    assert all(
        a["replica"] == survivor
        for t in turns
        for a in t["attempts"]
        if a["dispatch_monotonic"] >= f["failed_probe_monotonic"]
    )
    if run["config"] == "F2-cap":
        admitted = sorted(f["admissions"].values(), key=lambda a: a["arrival"])
        assert len(admitted) == size // 2 and f["router_peak_held"] <= 14
        assert [a["admitted"] for a in admitted] == sorted(a["admitted"] for a in admitted)
    if size == 4:
        assert any(
            t["turn"] == 2
            and len(t["attempts"]) == 2
            and t["attempts"][0]["ttft_seconds"] is not None
            and not t["attempts"][0]["stream_done"]
            for t in turns
        )
    else:
        reference = json.loads((ROOT / f["timing_source"]).read_text())
        assert f["kill_time_s"] == f["kill_elapsed_s"]
        assert sweep["onset_s"] == (size if row["preemptions"] else "absent at 24")
        assert sweep["queueing_onset_s"] == (size if row["peak_waiting"] else "absent at 24")
        samples = [s for batch in read_jsonl(ROOT / row["metrics_path"]) for s in batch if s["replica"] == survivor]
        post = [s["metrics"] for s in samples if s["monotonic"] >= kill]
        baseline = [s for s in samples if s["monotonic"] < kill][-1]
        assert baseline == f["survivor_baseline"]
        assert post[-1][COUNTERS[0]] - baseline["metrics"][COUNTERS[0]] == f["survivor_preemptions"]
        assert max(s[WAITING] for s in post) == f["survivor_peak_waiting"]
        assert max(s[KV_USAGE] for s in post) == f["survivor_peak_kv"]
        moved = f["first_success_by_moved_session"]
        assert set(moved) == {session for session, replica in f["original_assignments"].items() if replica == victim}
        for session, record in moved.items():
            first = min((r for r in turns if r["session"] == session and r["replica"] == survivor), key=lambda r: r["turn"])
            assert all(record[k] == first[k] for k in ("turn", "ttft_seconds", "prompt_tokens", "cached_tokens"))
            assert record["ttft_s"] == first["ttft_seconds"]
        assert percentile([r["ttft_s"] for r in moved.values()], .95) == f["first_moved_ttft_p95_s"]
        assert f["target_elapsed_s"] == reference["run"]["elapsed_seconds"] / 2
    return result, f


def publish():
    paper = {}
    table = [
        "## H5 failover at 24 sessions",
        "",
        "| Run | Moved sessions | Failed attempts | Retries | Detect (s) | First moved p95 TTFT (s) | Survivor preemptions | Survivor peak waiting |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    details = []
    for name in FAILOVER_BASE:
        sweep = max((RESULTS / name).glob("sweep-*.json"))
        path, f = read_checkpoint(sweep, 24)
        prefix = name.lower().replace("-", "")
        source = relative(path)
        for field, description in FIELDS.items():
            value = f[field]
            display = f"{value:.3f}" if type(value) is float else str(value)
            paper[prefix + "_" + field] = {
                "value": str(value),
                "display": display,
                "source": source,
                "what": description,
            }
        table.append(
            f"| [{name}]({path.relative_to(RESULTS)}) | {f['moved_sessions']} | {f['failed_requests']} | {f['retried_requests']} | {f['detect_time_s']:.3f} | {f['first_moved_ttft_p95_s']:.3f} | {f['survivor_preemptions']} | {f['survivor_peak_waiting']} |"
        )
        moved = list(f["first_success_by_moved_session"].values())
        prompts = [r["prompt_tokens"] for r in moved]
        cached = [r["cached_tokens"] for r in moved]
        details.append(
            f"{name} moved sessions on turns {min(r['turn'] for r in moved)}–{max(r['turn'] for r in moved)} with {min(prompts):,}–{max(prompts):,} prompt tokens and {min(cached):,}–{max(cached):,} cached tokens. {sum(r['ttft_seconds'] > 2.6 for r in moved)} of {len(moved)} exceeded 2.6 s."
        )
        if name == "F2-cap":
            details.append(
                f"The 14-session cap queued up to {f['router_queue_peak']} distinct displaced sessions. The longest admission wait was {f['router_longest_wait_s']:.3f} s."
            )
    save(RESULTS / "paper_values_failover.json", paper)
    summary = RESULTS / "summary.md"
    heading = table[0]
    paragraphs = [
        "TTFT starts when the client sends the successful survivor request and includes router admission. Detect time ends at the first displaced dispatch. Survivor peak waiting counts requests in the GPU 2 engine.",
        *details,
        "The 32 s estimate represents aggregate prefill work for twelve turn-8 histories. The fixed midpoint injection reached shorter histories. Each full run sampled one load, so queueing and preemption observations apply to 24 sessions. [Paper values](paper_values_failover.json)",
    ]
    section = "\n".join(table) + "\n\n" + "\n\n".join(paragraphs) + "\n"
    content = summary.read_text()
    pattern = re.compile(r"^" + re.escape(heading) + r"$.*?(?=^## |\Z)", re.MULTILINE | re.DOTALL)
    if pattern.search(content):
        content = pattern.sub(lambda _: section + "\n", content, count=1)
    else:
        content = content.rstrip() + "\n\n" + section
    summary.write_text(content.rstrip() + "\n")


if __name__ == "__main__":
    publish()
