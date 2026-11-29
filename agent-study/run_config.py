"""Run one approved configuration and clean up all verified study processes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch
from urllib.error import URLError

import c1_probe
from replay import FULL_SESSIONS, replay
from serve import FLAGS, verify_flags
from shutdown import release
from study import (
    BF16_CHECKS, CONFIGS, FAILOVER_BASE, MODEL, PORTS, RESULTS, ROOT, VERSION, available_port, base_url, gpu_snapshot,
    launch, managed, neighbors, request, same_process, sample_idle, save, stamp,
)
from summarize import (current_sweeps, make_summary, relative, sweep_onset, write_paper_values,
                       write_run_result)


def run_function_checks(config, record):
    # The existing checks are scoped to their 8B deployment. Supply the
    # verified 32B study record and GPU telemetry without changing that study.
    import function_checks

    def owned_server(base):
        if base != record["base_url"]:
            raise ValueError("Function checks must target the selected study replica")
        neighbors(record)
        return record

    def check_neighbors(state, sample):
        try:
            neighbors(state)
        except (OSError, RuntimeError, ValueError) as error:
            return [str(error)]
        return []

    folder = RESULTS / config / f"function-checks-{stamp()}"
    with patch.multiple(function_checks, MODEL=MODEL, owned_server=owned_server,
                        gpu_snapshot=lambda: neighbors(record), check_neighbors=check_neighbors):
        result_path = function_checks.run(record["base_url"], folder)
    evidence = json.loads(result_path.read_text())
    print(f"Function checks {evidence['status']}: {result_path}", flush=True)
    return result_path


def record_cache_config(config, endpoint, path):
    with request(endpoint, "/metrics") as response:
        samples = [line for line in response.read().decode().splitlines()
                   if line.startswith("vllm:cache_config_info{")]
    path.write_text("\n".join(samples) + "\n")
    required = {'cache_dtype="fp8"', 'calculate_kv_scales="False"', 'block_size="16"'}
    if config == "C4":
        required = {'cache_dtype="auto"', 'block_size="16"', 'kv_offloading_backend="native"'}
    if len(samples) == 1:
        labels = samples[0].partition("{")[2].partition("}")[0].split(",")
        size_ok = config != "C4" or bool({'kv_offloading_size="100"', 'kv_offloading_size="100.0"'}.intersection(labels))
        if required.issubset(labels) and size_ok:
            return
    raise RuntimeError(f"Unexpected {config} KV configuration at {endpoint}, see {path.name}")


def start_router(config, run_id, router_port, replicas):
    mode = CONFIGS[config][0]
    endpoint = base_url(router_port)
    folder = RESULTS / config
    record = launch(
        "router", [sys.executable, "-B", str(ROOT / "router.py"), mode,
                   str(router_port), *replicas],
        folder / f"router-{stamp()}.log",
        config=config, run_id=run_id, port=router_port, base_url=endpoint, mode=mode,
        vllm_version=VERSION,
    )
    expires = time.monotonic() + 20
    while same_process(record) and time.monotonic() < expires:
        try:
            with request(endpoint, "/v1/models", timeout=2) as response:
                payload = json.load(response)
            if MODEL in [row["id"] for row in payload["data"]]:
                return endpoint
        except (URLError, TimeoutError):
            pass
        time.sleep(0.4)
    raise RuntimeError("Study router did not become ready")


def controllers(config, run_id, gpus, ports):
    launchers = []
    for gpu, port in zip(gpus, ports):
        command = [str(ROOT / "serve.sh"), config, str(gpu), str(port), *CONFIGS[config][1]]
        env = {**os.environ, "MERCURY_AGENT_STUDY_RUN_ID": run_id}
        launchers.append(subprocess.Popen(command, env=env))
    expires = time.monotonic() + int(os.environ.get("MERCURY_REPLICA_STARTUP_SECONDS", "900")) + 50
    while any(process.poll() is None for process in launchers):
        if time.monotonic() >= expires:
            raise TimeoutError("Replica startup exceeded the controller deadline")
        time.sleep(2)
    if any(process.returncode != 0 for process in launchers):
        raise RuntimeError("Replica startup failed; see launcher logs")


def available_memory():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            _, amount, unit = line.split()
            if unit == "kB":
                return {"timestamp": stamp(), "MemAvailable_KiB": int(amount)}
    raise RuntimeError("Missing MemAvailable in /proc/meminfo")


def sample_host_baseline():
    samples = [available_memory()]
    for _ in range(10):
        time.sleep(1)
        samples.append(available_memory())
    return samples


def record_host_recovery(prelaunch):
    baseline = prelaunch["host_memory"]
    minimum = baseline["min_KiB"]
    deadline = time.monotonic() + 120
    samples = [available_memory()]
    while samples[-1]["MemAvailable_KiB"] < minimum and time.monotonic() < deadline:
        time.sleep(min(2, max(0, deadline - time.monotonic())))
        samples.append(available_memory())
    final = samples[-1]["MemAvailable_KiB"]
    return {"samples": samples, "final_KiB": final, "baseline_min_KiB": minimum,
            "delta_from_min_KiB": final - minimum,
            "delta_from_prelaunch_KiB": final - baseline["final_KiB"],
            "recovered": final >= minimum}


def select_gpus(preferred, folder, run_id, *, exact=False):
    checks = {}
    host_check = folder.name == "C4"
    with ThreadPoolExecutor(max_workers=3 if host_check else 2) as pool:
        host_samples = pool.submit(sample_host_baseline) if host_check else None
        checks.update(zip(preferred, pool.map(sample_idle, preferred)))
        if not exact and not all(check["idle"] for check in checks.values()):
            remaining = [gpu for gpu in range(4) if gpu not in preferred]
            checks.update(zip(remaining, pool.map(sample_idle, remaining)))
    idle = [gpu for gpu, check in checks.items() if check["idle"]]
    path = folder / f"prelaunch-{run_id}.json"
    evidence = {"checks": checks, "idle": idle, "vllm_version": VERSION}
    if host_check:
        samples = [*host_samples.result(), available_memory()]
        values = [row["MemAvailable_KiB"] for row in samples]
        evidence["host_memory"] = {"samples": samples, "min_KiB": min(values),
                                   "max_KiB": max(values), "final_KiB": values[-1],
                                   "required_KiB": 240 * 1024**2}
    save(path, evidence)
    if host_check and values[-1] < evidence["host_memory"]["required_KiB"]:
        raise RuntimeError(f"Less than 240 GiB MemAvailable; see {path.name}")
    if len(idle) < 2:
        raise RuntimeError(f"Fewer than two GPUs passed the idle check; see {path.name}")
    return idle[:2]


def select_ports(ports):
    if ports:
        if len(set(ports)) != 3:
            raise ValueError("Choose three distinct study ports")
        for port in ports:
            available_port(port)
        return ports
    free = []
    for port in PORTS:
        try:
            available_port(port)
        except OSError:
            continue
        free.append(port)
        if len(free) == 3:
            return free
    raise RuntimeError("Fewer than three study ports are free")


def run_config(config, phase, gpus, ports, *, repeat=False):
    if phase == "checks-only":
        if config != "C2":
            raise ValueError("checks-only requires C2")
        config = BF16_CHECKS
    elif config == BF16_CHECKS:
        raise ValueError("Use C2 checks-only for the BF16 control")
    dry_shapes = {"C1": (2, 2), "C2": (4, 2)}
    if phase == "dry-run" and config not in dry_shapes:
        raise ValueError("No dry-run shape for this configuration")
    if len(set(gpus)) != 2:
        raise ValueError("Choose two distinct preferred GPU indices")
    folder = RESULTS / config
    folder.mkdir(parents=True, exist_ok=True)
    run_id = stamp()
    sweep = {"config": config, "run_id": run_id, "results": {}, "ready": [],
             "function_checks": None, "onset_s": None, "cleanup": None,
             "status": "incomplete", "vllm_version": VERSION}
    rows = {}
    attempted_launch = False
    try:
        try:
            verify_flags((*FLAGS, "--port", *CONFIGS[config][1]))
        except ValueError as exc:
            sweep.update(status="skipped", reason=str(exc))
            print(str(exc), flush=True)
            return False
        if config == "C4":
            sweep["prelaunch"] = relative(folder / f"prelaunch-{run_id}.json")
        gpus = select_gpus(gpus, folder, run_id, exact=repeat or config in (BF16_CHECKS, "C3", "C4"))
        ports = select_ports(ports)
        replicas = tuple(base_url(port) for port in ports[:2])
        print(f"Starting {config} {phase} on GPUs {gpus}, replicas {replicas}", flush=True)
        if config == "C1" and phase == "full":
            c1_probe.record(["date", "-u", "+%FT%TZ"])
            c1_probe.gpu_facts(gpus)
        attempted_launch = True
        controllers(config, run_id, gpus, ports[:2])
        sweep["ready"] = [relative(folder / f"gpu{gpu}-{run_id}-ready.json") for gpu in gpus]
        router = start_router(config, run_id, ports[2], replicas)
        if config in ("C3", "C4"):
            sweep["cache_config"] = []
            for gpu, endpoint in zip(gpus, replicas):
                path = folder / f"gpu{gpu}-{run_id}-cache-config.txt"
                sweep["cache_config"].append(relative(path))
                record_cache_config(config, endpoint, path)
        if config in (BF16_CHECKS, "C3", "C4"):
            record = managed(f"gpu{gpus[0]}")
            sweep["function_checks"] = relative(run_function_checks(config, record))
            checks = json.loads((ROOT / sweep["function_checks"]).read_text())
            expected = ["model_list", "chat", "streaming", "tool_call", "json_schema"]
            if (checks["status"] != "PASS" or [c["name"] for c in checks["checks"]] != expected
                    or any(c["status"] != "PASS" for c in checks["checks"])):
                raise RuntimeError(f"Function checks failed: {sweep['function_checks']}")
        shapes = [dry_shapes[config]] if phase == "dry-run" else [(size, 8) for size in FULL_SESSIONS]
        if phase == "checks-only":
            shapes = []
        for sessions, turns in shapes:
            run_folder, result = replay(config, router, replicas, sessions, turns, phase)
            path, rows[sessions] = write_run_result(run_folder / "run.json")
            sweep["results"][sessions] = relative(path)
            if result["status"] == "aborted" or (phase == "dry-run" and not rows[sessions]["valid"]):
                raise RuntimeError("Replay did not complete; remaining shapes are paused")
        if phase == "full":
            sweep["onset_s"] = sweep_onset(rows)
            if config in ("C3", "C4") and sweep["onset_s"] is not None:
                sweep["queueing_onset_s"] = min((s for s, row in rows.items() if row["peak_waiting"] > 0), default="none")
            if config == "C1" and all(row["valid"] for row in rows.values()):
                c1_probe.record(["c1_probe.py", "live", str(gpus[0])], study_python=True)
        if all(row["valid"] for row in rows.values()):
            sweep["status"] = "complete"
    except Exception as exc:
        sweep["reason"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        try:
            if attempted_launch:
                cleanup = release(config, run_id)
                sweep["cleanup"] = cleanup["source"]
                if config == "C4":
                    prelaunch = json.loads((ROOT / sweep["prelaunch"]).read_text())
                    cleanup["host_memory"] = record_host_recovery(prelaunch)
                    save(ROOT / cleanup["source"], cleanup)
                if not cleanup["memory_released"]:
                    sweep["status"] = "cleanup incomplete"
        finally:
            prefix = "sweep" if phase == "full" else "dry-checkpoint"
            if phase == "checks-only":
                prefix = "checks-only"
            path = folder / f"{prefix}-{run_id}.json"
            save(path, sweep)
            print(f"Checkpoint evidence: {path}", flush=True)
            if not repeat:
                if config == "C1":
                    if phase == "full" and sweep["status"] == "complete":
                        write_paper_values({"C1": (path, sweep)},
                                           RESULTS / "paper_values_c1_rerun.json",
                                           include_request_hits=True)
                elif config in ("C3", "C4") and sweep["status"] == "complete":
                    write_paper_values({config: (path, sweep)}, RESULTS / f"paper_values_{config.lower()}.json",
                                       include_request_hits=True)
                elif config not in (BF16_CHECKS, "C3", "C4"):
                    write_paper_values(current_sweeps())
                if config == "C1" and phase == "full" and sweep["status"] == "complete":
                    for gpu in gpus:
                        c1_probe.record(["c1_probe.py", "copies", str(gpu)], study_python=True)
                if config not in (BF16_CHECKS, "C3", "C4"):
                    summary = make_summary()
                    print(f"Summary contains {len(summary)} runs", flush=True)
    return sweep["status"] == "complete"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", choices=[name for name in CONFIGS if name != BF16_CHECKS and name not in FAILOVER_BASE])
    parser.add_argument("phase", choices=("dry-run", "full", "checks-only"))
    parser.add_argument("--gpus", nargs=2, type=int, choices=range(4), default=(2, 3))
    parser.add_argument("--ports", nargs=3, type=int)
    parser.add_argument("--repeat", action="store_true", help="Keep the original paper summaries")
    args = parser.parse_args()
    try:
        ok = run_config(args.config, args.phase, args.gpus, args.ports, repeat=args.repeat)
    except Exception as exc:
        folder = BF16_CHECKS if args.config == "C2" and args.phase == "checks-only" else args.config
        save(RESULTS / folder / f"failure-{stamp()}.json",
             {"error": type(exc).__name__, "vllm_version": VERSION})
        raise
    raise SystemExit(not ok)
