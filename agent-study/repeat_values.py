"""Validate repeat sweep evidence and publish the repeat tables."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def read(path):
    return json.loads(path.read_text())


def prompts(path):
    rows = map(json.loads, path.with_name("turns.jsonl").read_text().splitlines())
    return {(row["session"], row["turn"]): row["prompt_tokens"] for row in rows}


def queue_stats(row, size):
    paths = []
    totals = dict(count=0, sum=0, fast=0)
    for replica, samples in row["histogram_deltas"].items():
        for name in ("request_queue_time_seconds", "iteration_tokens_total"):
            hist = {k: v for k, v in samples.items() if k.startswith("vllm:" + name + "_")}
            assert hist and all(v is not None and v >= 0 for v in hist.values())
            def metric(suffix, label=None):
                return next(v for k, v in hist.items() if k.startswith("vllm:" + name + suffix + "{")
                            and (label is None or label in k))
            count = metric("_count")
            assert metric("_bucket", 'le="+Inf"') == count
            if name == "request_queue_time_seconds":
                totals["count"] += count
                totals["sum"] += metric("_sum")
                totals["fast"] += metric("_bucket", 'le="0.3"')
                paths.extend("$.histogram_deltas[" + json.dumps(replica) + "][" + json.dumps(k) + "]" for k in hist)
    assert totals["count"] == size * 8
    return totals["sum"] / totals["count"], totals["fast"] / totals["count"], paths


def main():
    paper = {}
    reasons = {}
    waits = ["| Sweep | Sessions | Peak capacity | Peak deferred |", "|---|---:|---:|---:|"]
    prompt_checks = []
    table = ["| Sweep | Onset | Preemptions 32 | Preemptions 48 | Peak KV 24 | Peak KV 32 | Peak KV 48 | Later p95 TTFT 32 (s) | Later p95 TTFT 48 (s) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    queues = ["| Sweep | Sessions | Mean queue (s) | Share at or under 0.3 s |", "|---|---:|---:|---:|"]
    fields = dict(weights_GiB="model_loading_gib", kv_tokens="kv_cache_tokens", conc32k="max_concurrency",
                  function_checks="status", ttft_later_s="later_p95", hit_pct="prefix_hit_pct")
    for cfg in ("C2", "C4", "C3"):
        manifests = sorted((RESULTS / cfg).glob("sweep-*.json"))
        if cfg == "C3":
            manifests = [p for p in manifests if p.name >= "sweep-20261128T181103.552840Z.json"]
        assert len(manifests) == 3
        template = read(RESULTS / ("paper_values_" + cfg.lower() + ".json"))
        baseline = {}
        seeds = {}
        for index, manifest in enumerate(manifests, 1):
            sweep = read(manifest)
            assert sweep["status"] == "complete"
            label = cfg + "r" + str(index)
            prefix = label.lower() + "_"
            if index > 1:
                assert read(ROOT / sweep["cleanup"])["memory_released"]
                assert all(read(ROOT / ready)["max_num_batched_tokens"] > 0 for ready in sweep["ready"])
            rows = {}
            for n, source in sweep["results"].items():
                path = ROOT / source
                size = int(n)
                row = read(path)
                rows[size] = row
                if index == 1:
                    baseline[size] = prompts(path)
                    seeds[size] = row["run"]["seed"]
                    queues.append(f"| {label} | {size} | unavailable | unavailable |")
                    continue
                assert row["valid"]
                assert row["run"]["seed"] == seeds[size]
                original_path = ROOT / read(manifests[0])["results"][n]
                assert read(original_path).keys() <= row.keys()
                peaks = {}
                metrics_path = path.with_name("metrics.jsonl")
                with path.with_name("metrics.jsonl").open() as samples:
                    for line_no, line in enumerate(samples, 1):
                        for slot, replica in enumerate(json.loads(line)):
                            gauges = replica["metrics"]
                            for reason in ("capacity", "deferred"):
                                key, = [k for k in gauges if "waiting_by_reason" in k and f'reason="{reason}"' in k]
                                value = gauges[key]
                                if reason not in peaks or value > peaks[reason]["value"]:
                                    peaks[reason] = dict(value=value, display=format(value, "g"),
                                        source=str(metrics_path.relative_to(ROOT)), line=line_no,
                                        json_path=f"$[{slot}].metrics[{json.dumps(key)}]")
                for reason, entry in peaks.items():
                    reasons[f"{prefix}s{size}_peak_waiting_{reason}"] = entry
                waits.append(f"| {label} | {size} | {peaks['capacity']['display']} | {peaks['deferred']['display']} |")
                actual = prompts(path)
                assert len(actual) == size * 8
                assert actual.keys() == baseline[size].keys()
                differences = [(key, value - baseline[size][key]) for key, value in actual.items() if value != baseline[size][key]]
                assert all(turn != 1 for (_, turn), delta in differences)
                prompt_checks.append(f"| {label} | {size} | 0 | {len(differences)} of {size * 7} | {max((abs(delta) for _, delta in differences), default=0)} |")
                mean, share, paths = queue_stats(row, size)
                paper[f"{prefix}s{size}_queue_histogram_paths"] = dict(
                    source=source, display="Queue histogram fields by replica", json_paths=paths)
                for key, value, display in (("queue_mean_s", mean, f"{mean:.6f}"), ("queue_share_le_0_3", share, f"{share:.2%}")):
                    operand = "_sum{" if key == "queue_mean_s" else r'le=\"0.3\"'
                    operands = [path for path in paths if "_count{" in path or operand in path]
                    assert len(operands) == 4
                    paper[f"{prefix}s{size}_{key}"] = dict(value=value, display=display, source=source, json_paths=operands)
                queues.append(f"| {label} | {size} | {mean:.6f} | {share:.2%} |")
            table.append(f"| {label} | {sweep['onset_s']} | {rows[32]['preemptions']} | {rows[48]['preemptions']} | {rows[24]['peak_kv']:.2%} | {rows[32]['peak_kv']:.2%} | {rows[48]['peak_kv']:.2%} | {rows[32]['later_p95']:.3f} | {rows[48]['later_p95']:.3f} |")
            if index == 1:
                continue
            for key, original in template.items():
                suffix = key.split("_", 1)[1]
                load = re.fullmatch(r"s(\d+)_(.*)", suffix)
                field = load[2] if load else suffix
                if load:
                    source = sweep["results"][load[1]]
                elif suffix == "function_checks":
                    source = sweep[suffix]
                elif suffix.endswith("onset_s"):
                    source = str(manifest.relative_to(ROOT))
                else:
                    source = sweep["ready"][0]
                field = fields.get(field, field)
                value = read(ROOT / source)[field]
                spec = ".3f" if field == "later_p95" else ".1f" if field.endswith("_pct") else "," if field in ("kv_cache_tokens", "external_hit_tokens", "external_query_tokens") else ""
                paper[prefix + suffix] = dict(value=value, display=format(value,spec), source=source,json_path="$."+field)
    assert {k: v for k, v in paper.items() if not k.startswith("c3")} == read(RESULTS / "paper_values_repeats.json")
    for filename, data in (("paper_values_c3_repeats.json", {k: v for k, v in paper.items() if k.startswith("c3")}),
                           ("paper_values_wait_reasons.json", reasons)):
        (RESULTS / filename).write_text(json.dumps(data, indent=2) + "\n")
    heading = "\n## C2, C3 and C4 repeat sweeps\n"
    summary = RESULTS / "summary.md"
    summary.write_text(summary.read_text().split("\n## C2 and C4 repeat sweeps\n")[0].split(heading)[0] + heading + "\n" + "\n".join(table) + "\n\n" + "\n".join(queues) +
                       "\n\nvLLM 0.21.0 records queue time when a request finishes, from its first QUEUED event to its first SCHEDULED event. This excludes waits after a preemption.\n\n"
                       + "| Sweep | Sessions | Turn 1 mismatches | Later-turn mismatches | Largest absolute token difference |\n"
                       + "|---|---:|---:|---:|---:|\n" + "\n".join(prompt_checks) +
                       "\n\n### Waiting requests by reason\n\n"
                       "In vLLM 0.21.0, capacity counts requests in the scheduler waiting queue "
                       "(`vllm/v1/core/sched/scheduler.py:1889`, `vllm/v1/metrics/loggers.py:1075`). "
                       "Deferred counts requests in the skipped waiting queue "
                       "(`vllm/v1/core/sched/scheduler.py:1890`, `vllm/v1/metrics/loggers.py:1078`). "
                       "Each peak is the largest sample on either replica.\n\n" + "\n".join(waits) + "\n")


if __name__ == "__main__":
    main()
