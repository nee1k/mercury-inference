"""Run the gated H5 fault-injection study on GPUs 2 and 3."""

import hashlib
import json
import os
import signal
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

from replay import (
    COUNTERS,
    KV_USAGE,
    SEED,
    SYSTEM,
    TASK,
    TOOL,
    WAITING,
    calibrate,
    document,
    routing_stats,
    scrape,
    stream_turn,
)
from router import Router
from run_config import controllers, record_cache_config, select_gpus, select_ports
from shutdown import release
from study import (
    FAILOVER_BASE,
    MODEL,
    RESULTS,
    REVISION,
    ROOT,
    VERSION,
    base_url,
    descendant,
    identity,
    managed,
    neighbors,
    request,
    same_process,
    sample_idle,
    save,
    stamp,
)
from summarize import percentile, relative, write_run_result

PIN = RESULTS / "C2/full-S24-T8-20261127T073708.471166Z/result.json"
clock = time.monotonic


class FailoverRouter(Router):
    def __init__(self, port, replicas, cap):
        super().__init__("failover", port, replicas)
        self.cap = cap
        self.changed = threading.Condition(self.lock)
        self.original = {}
        self.held = set()
        self.queue = deque()
        self.waits = {}
        self.peak = 0
        self.peak_held = 0
        self.down = None
        self.dispatch = {}

    def mark_down(self):
        with self.changed:
            if self.down is None:
                self.down = clock()
            self.changed.notify_all()

    def order(self, session, headers):
        survivor, victim = self.replicas
        with self.changed:
            if session not in self.original:
                self.original[session] = min(self.replicas, key=self.counts.__getitem__)
                self.counts[self.original[session]] += 1
            target = self.original[session]
            if (
                target == victim
                and headers["x-attempt"] == "2"
                and not self.changed.wait_for(lambda: self.down is not None, timeout=5)
            ):
                raise RuntimeError("Client retry preceded confirmed health failure by over 5s")
            if target == victim and self.down is not None:
                target = survivor
                if self.cap and session not in self.held:
                    arrival = clock()
                    if self.queue or len(self.held) >= self.cap:
                        self.queue.append(session)
                        self.peak = max(self.peak, len(self.queue))
                        if not self.changed.wait_for(
                            lambda: self.queue[0] == session and len(self.held) < self.cap, timeout=175
                        ):
                            self.queue.remove(session)
                            self.changed.notify_all()
                            raise TimeoutError("Admission deadline")
                        self.queue.popleft()
                    self.waits[session] = {"arrival": arrival, "admitted": clock()}
            if target == survivor:
                self.held.add(session)
                self.peak_held = max(self.peak_held, len(self.held))
                self.changed.notify_all()
            self.assignments[session] = target
            self.dispatch[headers["x-request-id"]] = clock()
            return (target,), self.replay

    def finish(self, session):
        with self.changed:
            self.held.discard(session)
            self.changed.notify_all()


class Injection:
    def __init__(self, record, stack):
        if managed("gpu3") != record or record["gpu"] != 3 or record["uid"] != os.getuid():
            raise RuntimeError("Unexpected injection target")
        gpu = neighbors(record)
        self.record = record
        self.lock = threading.Lock()
        self.sent = None
        self.handle = os.pidfd_open(record["pid"])
        stack.callback(os.close, self.handle)
        self.children = []
        pending = [record["pid"]]
        while pending:
            parent = pending.pop()
            for task in Path(f"/proc/{parent}/task").glob("*/children"):
                for pid in map(int, task.read_text().split()):
                    child = identity(pid)
                    if child["uid"] != record["uid"] or not descendant(pid, record["pid"]):
                        raise RuntimeError("Worker identity changed")
                    self.children.append(child)
                    pending.append(pid)
        if not set(gpu["pids"]) <= {child["pid"] for child in self.children} | {record["pid"]}:
            raise RuntimeError("Missing GPU worker identity")

    def kill(self):
        with self.lock:
            if self.sent is not None:
                return
            if managed("gpu3") != self.record or not same_process(self.record):
                raise RuntimeError("GPU 3 process identity changed before injection")
            signal.pidfd_send_signal(self.handle, signal.SIGKILL)
            self.sent = clock()

    def release_workers(self):
        for child in self.children:
            if same_process(child):
                try:
                    fd = os.pidfd_open(child["pid"])
                except ProcessLookupError:
                    continue
                try:
                    if same_process(child):
                        signal.pidfd_send_signal(fd, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                finally:
                    os.close(fd)


def logical_turn(endpoint, messages, session, turn, abort, router, on_token):
    digest = hashlib.sha256(json.dumps(messages).encode()).hexdigest()
    attempts = []
    for index in (1, 2):
        key = f"{session}/{turn}/{index}"
        attempt, answer = stream_turn(
            endpoint,
            messages,
            session,
            abort,
            headers={"x-request-id": key, "x-attempt": str(index)},
            on_token=on_token,
        )
        attempt.update(dispatch_monotonic=router.dispatch.get(key), history_sha256=digest)
        attempts.append(attempt)
        if not attempt["error"] or attempt["replica"] != router.replicas[1]:
            break
    row = {
        **attempts[-1],
        "turn": turn,
        "timestamp": stamp(),
        "vllm_version": VERSION,
        "attempts": attempts,
    }
    row["end_to_end_seconds"] += attempts[-1]["start_monotonic"] - attempts[0]["start_monotonic"]
    return row, answer


def aggregate(rows, batches, router, injection):
    survivor, victim = router.replicas
    kill = injection.sent
    post, pre = [], []
    last_victim = None
    for batch in batches:
        for sample in batch:
            if sample["replica"] == victim and "metrics" in sample:
                last_victim = sample
            if sample["replica"] == survivor:
                (pre if sample["monotonic"] < kill else post).append(sample)
    moved = {}
    resident = []
    dispatches = []
    failed = retries = 0
    for row in sorted(rows, key=lambda row: row["turn"]):
        session = row["session"]
        attempts = row["attempts"]
        failed += sum(bool(a["error"]) for a in attempts)
        retries += len(attempts) - 1
        if router.original[session] == survivor:
            if row["turn"] > 1 and attempts[0]["start_monotonic"] >= kill and not row["error"]:
                resident.append(row["ttft_seconds"])
            continue
        dispatches.extend(a["dispatch_monotonic"] for a in attempts if a["replica"] == survivor)
        if row["replica"] != survivor or row["error"] or session in moved:
            continue
        token = row["start_monotonic"] + row["ttft_seconds"]
        moved[session] = {k: row[k] for k in ("turn", "prompt_tokens", "cached_tokens", "ttft_seconds")}
        moved[session].update(
            original_turn_to_token_s=token - attempts[0]["start_monotonic"],
            dispatch_to_token_s=token - row["dispatch_monotonic"],
        )
    times = [m["ttft_seconds"] for m in moved.values()]
    if not pre or not post or not last_victim or not dispatches or router.down is None:
        raise RuntimeError("Missing failover timing or telemetry")
    counter = COUNTERS[0]
    return {
        "first_success_by_moved_session": moved,
        "moved_sessions": len(moved),
        "failed_requests": failed,
        "retried_requests": retries,
        "first_moved_dispatch_monotonic": min(dispatches),
        "detect_time_s": min(dispatches) - kill,
        "failed_probe_monotonic": router.down,
        "probe_delay_s": router.down - kill,
        "first_moved_ttft_p50_s": percentile(times, 0.50),
        "first_moved_ttft_p95_s": percentile(times, 0.95),
        "first_moved_ttft_max_s": max(times),
        "survivor_preemptions": int(post[-1]["metrics"][counter] - pre[-1]["metrics"][counter]),
        "survivor_baseline": pre[-1],
        "survivor_first_post_sample": post[0],
        "victim_last_sample": last_victim,
        "survivor_peak_kv": max(s["metrics"][KV_USAGE] for s in post),
        "survivor_peak_waiting": int(max(s["metrics"][WAITING] for s in post)),
        "resident_later_p95_s": percentile(resident, 0.95),
        "router_queue_peak": router.peak,
        "router_peak_held": router.peak_held,
        "admissions": router.waits,
        "router_longest_wait_s": max(
            (w["admitted"] - w["arrival"] for w in router.waits.values()), default=0
        ),
    }


def experiment(config, phase, folder, router, endpoint, injection, run_id):
    dry = phase == "dry-run"
    sessions, turns = (4, 3) if dry else (24, 8)
    replicas = router.replicas
    calibration = calibrate(replicas[0])
    system = {
        "role": "system",
        "content": document(SYSTEM, repr((SEED, "system")), calibration["system"]["words"]),
    }
    target = json.loads(PIN.read_text())["run"]["elapsed_seconds"] / 2
    start_all = threading.Barrier(sessions)
    second_turn = threading.Barrier(sessions)
    stop, abort = threading.Event(), threading.Event()
    lock = threading.Lock()
    rows, batches, probes = [], [], []
    begin = clock()

    def work(index, out):
        session = f"s{sessions:02d}-{index:02d}"
        initial = document(
            TASK.format(session=session), repr((SEED, session, 1)), calibration["task"]["words"]
        )
        history = [system, {"role": "user", "content": initial}]
        start_all.wait(20)
        try:
            for turn in range(1, turns + 1):
                if dry and turn == 2:
                    second_turn.wait(60)

                def token(replica, turn_number=turn):
                    if dry and turn_number == 2 and replica == replicas[1]:
                        injection.kill()

                row, answer = logical_turn(endpoint, history, session, turn, abort, router, token)
                with lock:
                    rows.append(row)
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                if row["error"] or turn == turns:
                    break
                tool = document(
                    TOOL.format(session=session, turn=turn + 1),
                    repr((SEED, session, turn + 1)),
                    calibration["tool"]["words"],
                )
                history.extend(
                    [{"role": "assistant", "content": answer}, {"role": "user", "content": tool}]
                )
        finally:
            router.finish(session)

    def sample(out):
        batch = []
        for replica in replicas:
            item = {"replica": replica, "timestamp": stamp(), "vllm_version": VERSION}
            try:
                if replica == replicas[1] and injection.sent is not None:
                    item["unavailable_after_kill"] = True
                else:
                    item["metrics"] = scrape(replica)
            except OSError:
                if replica != replicas[1] or injection.sent is None:
                    raise
                item["unavailable_after_kill"] = True
            item.update(monotonic=clock(), elapsed_seconds=clock() - begin)
            batch.append(item)
        batches.append(batch)
        out.write(json.dumps(batch) + "\n")
        out.flush()

    def probe():
        for replica in replicas:
            if replica == replicas[1] and router.down is not None:
                if same_process(injection.record):
                    raise RuntimeError("Killed process still live")
                continue
            try:
                with request(replica, "/health", timeout=0.8) as response:
                    ok = response.status == 200
            except OSError:
                ok = False
            probes.append({"replica": replica, "monotonic": clock(), "ok": ok})
            if not ok:
                if replica != replicas[1] or injection.sent is None:
                    raise RuntimeError("Unexpected health failure")
                router.mark_down()

    def periodic(action):
        tick = begin
        while not stop.is_set():
            action()
            tick += 1
            stop.wait(max(0, tick - clock()))

    def timed_kill():
        if not stop.wait(max(0, begin + target - clock())):
            injection.kill()

    with (
        (folder / "turns.jsonl").open("w") as out,
        (folder / "metrics.jsonl").open("w") as metrics,
        ThreadPoolExecutor(sessions + 3) as pool,
    ):
        monitors = [pool.submit(periodic, probe), pool.submit(periodic, lambda: sample(metrics))]
        if not dry:
            monitors.append(pool.submit(timed_kill))
        try:
            for future in [pool.submit(work, i, out) for i in range(sessions)]:
                future.result()
        finally:
            stop.set()
            for future in monitors:
                future.result()
        sample(metrics)
    f = aggregate(rows, batches, router, injection)
    f.update(
        replay_start_monotonic=begin,
        kill_monotonic=injection.sent,
        kill_elapsed_s=injection.sent - begin,
        target_elapsed_s=None if dry else target,
        timing_source=relative(PIN),
        probes=probes,
        victim_process=injection.record,
        victim_children=injection.children,
        original_assignments=router.original,
    )
    errors = sum(bool(row["error"]) for row in rows)
    ok = (
        not errors
        and len(rows) == sessions * turns
        and sorted(router.counts.values()) == [sessions // 2] * 2
        and f["moved_sessions"] == sessions // 2
        and 0 <= f["probe_delay_s"] <= f["detect_time_s"]
        and not same_process(injection.record)
        and (not router.cap or router.peak_held <= router.cap)
    )
    if dry:
        ok = ok and any(
            row["turn"] == 2
            and len(row["attempts"]) == 2
            and row["attempts"][0]["ttft_seconds"] is not None
            and not row["attempts"][0]["stream_done"]
            and row["replica"] == replicas[0]
            and not row["error"]
            for row in rows
        )
    run = {
        "config": config,
        "phase": phase,
        "sessions": sessions,
        "turns": turns,
        "run_id": run_id,
        "model": MODEL,
        "revision": REVISION,
        "vllm_version": VERSION,
        "seed": SEED,
        "calibration": calibration,
        "router_mode": "sticky",
        "replicas": replicas,
        "replica_gpus": dict(zip(replicas, (2, 3))),
        "routing": routing_stats(rows, replicas, router.assignments),
        "errors": errors,
        "attempted": len(rows),
        "elapsed_seconds": clock() - begin,
        "status": "complete" if ok else "incomplete",
        "failover": f,
    }
    save(folder / "run.json", run)
    path, row = write_run_result(folder / "run.json")
    return path, row


def run(config, phase):
    run_id = stamp()
    root = RESULTS / config
    root.mkdir(exist_ok=True)
    dry = phase == "dry-run"
    folder = root / (("dry-run-S4-T3-" if dry else "full-S24-T8-") + run_id)
    folder.mkdir()
    sweep = {
        "config": config,
        "run_id": run_id,
        "phase": phase,
        "ready": [],
        "results": {},
        "status": "incomplete",
    }
    launched = False
    try:
        select_gpus([2, 3], root, run_id, exact=True)
        sweep["prelaunch"] = relative(root / f"prelaunch-{run_id}.json")
        ports = select_ports(None)
        replicas = tuple(map(base_url, ports[:2]))
        launched = True
        controllers(config, run_id, [2, 3], ports[:2])
        sweep["ready"] = [relative(root / f"gpu{gpu}-{run_id}-ready.json") for gpu in (2, 3)]
        if config == "F3":
            for gpu, replica in zip((2, 3), replicas):
                record_cache_config("C3", replica, root / f"gpu{gpu}-{run_id}-cache-config.txt")
        for gpu in (2, 3):
            record = managed(f"gpu{gpu}")
            if record["run_id"] != run_id or record["config"] != config:
                raise RuntimeError("Replica ownership mismatch")
            neighbors(record)
        with ExitStack() as stack:
            injection = Injection(managed("gpu3"), stack)
            stack.callback(injection.release_workers)
            router = stack.enter_context(
                FailoverRouter(ports[2], replicas, 14 if config == "F2-cap" else None)
            )
            server = threading.Thread(target=router.serve_forever)
            server.start()
            stack.callback(server.join)
            stack.callback(router.shutdown)
            path, row = experiment(config, phase, folder, router, base_url(ports[2]), injection, run_id)
        sweep["results"][row["run"]["sessions"]] = relative(path)
        if not row["valid"]:
            raise RuntimeError(f"{config} {phase} failed its replay gate")
        if not dry:
            sweep.update(
                onset_s=24 if row["preemptions"] else "absent at 24",
                queueing_onset_s=24 if row["peak_waiting"] else "absent at 24",
            )
        sweep["status"] = "complete"
    except BaseException as exc:
        sweep["reason"] = str(exc)
        raise
    finally:
        try:
            if launched:
                cleanup = release(config, run_id)
                sweep["cleanup"] = cleanup["source"]
                with ThreadPoolExecutor(2) as pool:
                    idle = dict(zip((2, 3), pool.map(sample_idle, (2, 3))))
                cleanup["postrun_idle"] = idle
                save(ROOT / cleanup["source"], cleanup)
                if not cleanup["memory_released"] or not all(check["idle"] for check in idle.values()):
                    raise RuntimeError("GPU release gate failed")
        except BaseException:
            sweep["status"] = "cleanup incomplete"
            raise
        finally:
            save(root / (("dry-checkpoint-" if dry else "sweep-") + run_id + ".json"), sweep)


if __name__ == "__main__":
    run("F2", "dry-run")
    for config in FAILOVER_BASE:
        run(config, "full")
