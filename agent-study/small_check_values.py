"""Validate the seven small checks and export source-linked paper values."""
import json

from repeat_values import ROOT, RESULTS, prompts, queue_stats, read


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def publish(paper, folder, values, sources):
    source = folder / "measurements.json"
    write(source, {**values, "inputs": [str(p.relative_to(ROOT)) for p in sources]})
    for field, value in values.items():
        paper[folder.name.replace("-", "_") + "_" + field] = dict(
            value=value, display=format(value, ".6f") if isinstance(value, float) else str(value),
            source=str(source.relative_to(ROOT)), json_path="$." + field)


def main():
    quality = {}
    correct = {}
    root = RESULTS / "quality"
    for label in ("bf16-1", "bf16-2", "fp8-1", "fp8-2"):
        folder = root / label
        rows = list(map(json.loads, (folder / "questions.jsonl").read_text().splitlines()))
        assert [r["question_id"] for r in rows] == list(range(1319))
        correct[label] = [r["correct"] for r in rows]
        publish(quality, folder, dict(accuracy=sum(correct[label])/len(rows), graded=len(rows),
                                      token_limit=sum(r["finish_reason"] == "length" for r in rows)), [folder / "questions.jsonl"])
    pairs = [("bf16-1", "bf16-2"), ("fp8-1", "fp8-2"), ("bf16-1", "fp8-1")]
    publish(quality, root, {f"{a}_{b}_different".replace("-", "_"): sum(x != y for x,y in zip(correct[a],correct[b]))
                            for a,b in pairs}, [root / label / "questions.jsonl" for label in correct])
    write(RESULTS / "paper_values_quality.json", quality)
    budget = {}
    baseline = read(RESULTS / "C2/sweep-20261127T072909.617020Z.json")
    originals = prompts(ROOT / baseline["results"]["16"])
    for label in ("control", "large-1", "large-2"):
        folder = RESULTS / "C2-budget" / label
        path, = folder.glob("C2/full-*/result.json")
        row = read(path)
        actual = prompts(path)
        assert actual.keys() == originals.keys() and all(actual[k] == originals[k] for k in actual if k[1]==1)
        mean, share, _ = queue_stats(row,16)
        values = {key:row[key] for key in ("peak_waiting","later_p95","preemptions")}
        values.update(queue_mean_s=mean,queue_share_le_0_3=share)
        samples = [r["metrics"] for line in path.with_name("metrics.jsonl").read_text().splitlines()
                   for r in json.loads(line)]
        for reason in ("capacity","deferred"):
            values["peak_waiting_"+reason] = max(next(v for k,v in s.items() if "waiting_by_reason" in k and
                                                      f'reason="{reason}"' in k) for s in samples)
        for gpu in (2,3):
            ready, = folder.glob(f"C2/gpu{gpu}-*-ready.json")
            evidence = read(ready)
            assert evidence["max_num_batched_tokens"] == (8192 if label=="control" else 32768)
            values[f"gpu{gpu}_kv_tokens"] = evidence["kv_cache_tokens"]
        publish(budget, folder, values, [path, path.with_name("metrics.jsonl"), *sorted(folder.glob("C2/*-ready.json"))])
    write(RESULTS / "paper_values_budget.json",budget)


if __name__ == "__main__":
    main()
