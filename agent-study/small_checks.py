"""Run one fresh GSM8K quality or 16-session C2 budget measurement."""
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as parquet
import replay
import run_config
import serve
import shutdown
from study import CONFIGS, RESULTS, REQUEST_SETTINGS, base_url, request, sample_idle, save, stamp
from summarize import write_run_result

REV = "740312add88f781978c0658806c59bc2815b9866"
INSTRUCTION = 'End your response with "Answer: <number>".'
NUMBER = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"


def grade(item, endpoint):
    i, row = item
    body = dict(REQUEST_SETTINGS, max_tokens=1024, stream=False,
                messages=[dict(role="user", content=row["question"] + "\n\n" + INSTRUCTION)])
    body.pop("stream_options")
    with request(endpoint, "/v1/chat/completions", body, timeout=600) as response:
        result = json.load(response)
    choice = result["choices"][0]
    content = choice["message"]["content"].replace(",", "")
    lines = re.findall(r"(?im)^\s*Answer:[ \t]*(.*)$", content)
    if lines:
        match = re.match(NUMBER, lines[-1].strip())
        answer = match[0] if match else None
    else:
        numbers = re.findall(NUMBER, content)
        answer = numbers[-1] if numbers else None
    reference = row["answer"].rsplit("####", 1)[1].strip().replace(",", "")
    return dict(question_id=i, extracted_answer=answer, reference=reference, correct=answer == reference,
                completion_tokens=result["usage"]["completion_tokens"], finish_reason=choice["finish_reason"])


def main(label):
    quality = label.startswith(("bf16", "fp8"))
    config = "C3" if label.startswith("fp8") else "C2"
    root = RESULTS / ("quality" if quality else "C2-budget")
    folder = root / label
    folder.mkdir(parents=True, exist_ok=False)
    run_id = stamp()
    os.environ["MERCURY_AGENT_STUDY_RUN_ID"] = run_id
    serve.RESULTS = shutdown.RESULTS = replay.RESULTS = run_config.RESULTS = folder
    flags = CONFIGS[config][1]
    if label.startswith("large"):
        flags += ("--max-num-batched-tokens", "32768")
        CONFIGS[config] = ("sticky", flags)
    ports = run_config.select_ports(None)
    gpus = [2] if quality else [2, 3]
    save(folder / "settings.json", dict(config=config, flags=[*serve.FLAGS, *flags], run_id=run_id,
         **(dict(dataset="openai/gsm8k", revision=REV, split="main/test", instruction=INSTRUCTION,
                 max_tokens=1024, concurrency=32) if quality else {})))
    try:
        try:
            with ThreadPoolExecutor(len(gpus)) as pool:
                list(pool.map(lambda g: serve.serve(config, g, ports[g-2], flags), gpus))
            endpoints = [base_url(p) for p in ports[:len(gpus)]]
            if quality:
                if config == "C3":
                    run_config.record_cache_config(config, endpoints[0], folder / "cache-config.txt")
                rows = parquet.read_table(sys.argv[2]).to_pylist()
                assert len(rows) == 1319
                with (folder / "questions.jsonl").open("x") as out, ThreadPoolExecutor(32) as pool:
                    for start in range(0, len(rows), 32):
                        for answer in pool.map(lambda item: grade(item, endpoints[0]),
                                               enumerate(rows[start:start+32], start)):
                            out.write(json.dumps(answer) + "\n")
                        out.flush()
            else:
                router = run_config.start_router(config, run_id, ports[2], endpoints)
                path, _ = replay.replay(config, router, endpoints, 16, 8, "full")
                _, result = write_run_result(path / "run.json")
                assert result["valid"]
        finally:
            released = shutdown.release(config, run_id)
            idle = {g: sample_idle(g) for g in (2, 3)}
            save(folder / "idle-after.json", idle)
            assert all(item["idle"] for item in idle.values()) and released["memory_released"]
    except BaseException:
        folder.rename(root / ("partial-" + stamp()))
        raise


if __name__ == "__main__":
    main(sys.argv[1])
