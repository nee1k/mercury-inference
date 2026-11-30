# Agent serving results

Latency uses successful turns and is in seconds. Context is the final-turn range of prompt plus completion tokens. Counter changes are summed across replicas. Peak KV is the highest per-replica sample, with 100% meaning full. Peak running is the highest sampled running-request count on each replica.

| Config | Run | Sessions | Turn 1 TTFT p50 / p95 | Later TTFT p50 / p95 | End to end p95 | Preemptions | Prefix hit rate | Peak KV | Peak waiting | Peak running per replica | Errors / attempted | Final context | Result |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| C1 | dry-run | 2 | 0.369 / 0.371 | 0.435 / 0.437 | 6.762 | — | — | — | — | — | 0 / 4 | 5,642–5,751 | [complete](C1/dry-run-S2-T2-20261126T052917.085819Z/run.json) · [turns](C1/dry-run-S2-T2-20261126T052917.085819Z/turns.jsonl) · [metrics](C1/dry-run-S2-T2-20261126T052917.085819Z/metrics.jsonl) |
| C2 | dry-run | 4 | 0.497 / 0.517 | 0.351 / 0.352 | 6.849 | 0 | 48.2% | 3.7% | 0 | GPU 2 (2) / GPU 3 (2) | 0 / 8 | 5,690–5,751 | [complete](C2/dry-run-S4-T2-20261126T202609.599273Z/run.json) · [result](C2/dry-run-S4-T2-20261126T202609.599273Z/result.json) · [turns](C2/dry-run-S4-T2-20261126T202609.599273Z/turns.jsonl) · [metrics](C2/dry-run-S4-T2-20261126T202609.599273Z/metrics.jsonl) |
| C1 | full | 8 | 0.744 / 0.760 | 0.501 / 1.551 | 10.790 | 0 | 67.8% | 29.1% | 0 | GPU 2 (5) / GPU 3 (6) | 0 / 64 | 19,582–19,911 | [complete](C1/full-S8-T8-20261126T202940.659391Z/run.json) · [result](C1/full-S8-T8-20261126T202940.659391Z/result.json) · [turns](C1/full-S8-T8-20261126T202940.659391Z/turns.jsonl) · [metrics](C1/full-S8-T8-20261126T202940.659391Z/metrics.jsonl) |
| C1 | full | 16 | 0.976 / 1.043 | 0.670 / 1.877 | 18.484 | 0 | 66.6% | 73.8% | 0 | GPU 2 (11) / GPU 3 (12) | 0 / 128 | 19,861–19,911 | [complete](C1/full-S16-T8-20261126T203053.918470Z/run.json) · [result](C1/full-S16-T8-20261126T203053.918470Z/result.json) · [turns](C1/full-S16-T8-20261126T203053.918470Z/turns.jsonl) · [metrics](C1/full-S16-T8-20261126T203053.918470Z/metrics.jsonl) |
| C1 | full | 24 | 1.314 / 1.501 | 0.761 / 4.637 | 32.947 | 0 | 36.4% | 98.0% | 3 | GPU 2 (15) / GPU 3 (16) | 0 / 192 | 19,399–19,911 | [complete](C1/full-S24-T8-20261126T203237.179455Z/run.json) · [result](C1/full-S24-T8-20261126T203237.179455Z/result.json) · [turns](C1/full-S24-T8-20261126T203237.179455Z/turns.jsonl) · [metrics](C1/full-S24-T8-20261126T203237.179455Z/metrics.jsonl) |
| C1 | full | 32 | 1.396 / 1.991 | 1.154 / 17.541 | 58.308 | 0 | 23.0% | 99.9% | 7 | GPU 2 (21) / GPU 3 (22) | 0 / 256 | 19,807–19,911 | [complete](C1/full-S32-T8-20261126T203504.619335Z/run.json) · [result](C1/full-S32-T8-20261126T203504.619335Z/result.json) · [turns](C1/full-S32-T8-20261126T203504.619335Z/turns.jsonl) · [metrics](C1/full-S32-T8-20261126T203504.619335Z/metrics.jsonl) |
| C1 | full | 48 | 2.223 / 2.974 | 1.908 / 53.140 | 92.681 | 4 | 16.6% | 100.0% | 19 | GPU 2 (28) / GPU 3 (33) | 0 / 384 | 19,649–19,911 | [complete](C1/full-S48-T8-20261126T203839.705224Z/run.json) · [result](C1/full-S48-T8-20261126T203839.705224Z/result.json) · [turns](C1/full-S48-T8-20261126T203839.705224Z/turns.jsonl) · [metrics](C1/full-S48-T8-20261126T203839.705224Z/metrics.jsonl) |
| C2 | full | 8 | 0.769 / 0.779 | 0.577 / 1.658 | 9.167 | 0 | 80.0% | 29.2% | 0 | GPU 2 (4) / GPU 3 (4) | 0 / 64 | 19,816–19,911 | [complete](C2/full-S8-T8-20261127T073438.512592Z/run.json) · [result](C2/full-S8-T8-20261127T073438.512592Z/result.json) · [turns](C2/full-S8-T8-20261127T073438.512592Z/turns.jsonl) · [metrics](C2/full-S8-T8-20261127T073438.512592Z/metrics.jsonl) |
| C2 | full | 16 | 1.006 / 1.053 | 1.659 / 2.766 | 11.899 | 0 | 80.6% | 57.6% | 2 | GPU 2 (8) / GPU 3 (8) | 0 / 128 | 19,873–19,911 | [complete](C2/full-S16-T8-20261127T073545.011676Z/run.json) · [result](C2/full-S16-T8-20261127T073545.011676Z/result.json) · [turns](C2/full-S16-T8-20261127T073545.011676Z/turns.jsonl) · [metrics](C2/full-S16-T8-20261127T073545.011676Z/metrics.jsonl) |
| C2 | full | 24 | 1.328 / 1.522 | 0.625 / 2.955 | 14.911 | 0 | 80.6% | 78.8% | 2 | GPU 2 (12) / GPU 3 (12) | 0 / 192 | 19,385–19,911 | [complete](C2/full-S24-T8-20261127T073708.471166Z/run.json) · [result](C2/full-S24-T8-20261127T073708.471166Z/result.json) · [turns](C2/full-S24-T8-20261127T073708.471166Z/turns.jsonl) · [metrics](C2/full-S24-T8-20261127T073708.471166Z/metrics.jsonl) |
| C2 | full | 32 | 1.254 / 1.964 | 1.565 / 9.023 | 32.724 | 0 | 39.3% | 99.9% | 7 | GPU 2 (16) / GPU 3 (16) | 0 / 256 | 19,683–19,911 | [complete](C2/full-S32-T8-20261127T073849.913134Z/run.json) · [result](C2/full-S32-T8-20261127T073849.913134Z/result.json) · [turns](C2/full-S32-T8-20261127T073849.913134Z/turns.jsonl) · [metrics](C2/full-S32-T8-20261127T073849.913134Z/metrics.jsonl) |
| C2 | full | 48 | 2.136 / 2.958 | 4.076 / 35.661 | 76.209 | 4 | 19.0% | 100.0% | 13 | GPU 2 (24) / GPU 3 (24) | 0 / 384 | 19,514–19,911 | [complete](C2/full-S48-T8-20261127T074110.977028Z/run.json) · [result](C2/full-S48-T8-20261127T074110.977028Z/result.json) · [turns](C2/full-S48-T8-20261127T074110.977028Z/turns.jsonl) · [metrics](C2/full-S48-T8-20261127T074110.977028Z/metrics.jsonl) |
| C1 | historical-full | 8 | 0.619 / 0.770 | 0.466 / 1.992 | 11.284 | 0 | 68.3% | 33.3% | 0 | GPU 2 (5) / GPU 3 (6) | 0 / 64 | 19,657–19,911 | [complete](C1/full-S8-T8-20261126T053812.727870Z/run.json) · [turns](C1/full-S8-T8-20261126T053812.727870Z/turns.jsonl) · [metrics](C1/full-S8-T8-20261126T053812.727870Z/metrics.jsonl) |
| C1 | historical-full | 16 | 1.004 / 1.029 | 0.689 / 1.985 | 18.094 | 0 | 67.3% | 72.8% | 0 | GPU 2 (11) / GPU 3 (12) | 0 / 128 | 19,873–19,911 | [complete](C1/full-S16-T8-20261126T053929.020067Z/run.json) · [turns](C1/full-S16-T8-20261126T053929.020067Z/turns.jsonl) · [metrics](C1/full-S16-T8-20261126T053929.020067Z/metrics.jsonl) |
| C1 | historical-full | 24 | 1.129 / 1.488 | 0.589 / 3.320 | 29.231 | 0 | 57.8% | 99.7% | 3 | GPU 2 (17) / GPU 3 (18) | 0 / 192 | 19,756–19,911 | [complete](C1/full-S24-T8-20261126T054109.956456Z/run.json) · [turns](C1/full-S24-T8-20261126T054109.956456Z/turns.jsonl) · [metrics](C1/full-S24-T8-20261126T054109.956456Z/metrics.jsonl) |
| C1 | historical-full | 32 | 1.630 / 2.012 | 1.125 / 19.879 | 58.340 | 0 | 19.7% | 99.7% | 8 | GPU 2 (22) / GPU 3 (23) | 0 / 256 | 19,483–19,911 | [complete](C1/full-S32-T8-20261126T054324.907749Z/run.json) · [turns](C1/full-S32-T8-20261126T054324.907749Z/turns.jsonl) · [metrics](C1/full-S32-T8-20261126T054324.907749Z/metrics.jsonl) |
| C1 | historical-full | 48 | 2.104 / 2.970 | 1.866 / 53.689 | 95.962 | 1 | 16.7% | 99.7% | 20 | GPU 2 (29) / GPU 3 (35) | 0 / 384 | 19,444–19,911 | [complete](C1/full-S48-T8-20261126T054700.400354Z/run.json) · [turns](C1/full-S48-T8-20261126T054700.400354Z/turns.jsonl) · [metrics](C1/full-S48-T8-20261126T054700.400354Z/metrics.jsonl) |

## First observed preemption

- C1 — first observed at [S=48](C1/sweep-20261126T202631.742740Z.json).
- C2 — first observed at [S=48](C2/sweep-20261127T072909.617020Z.json).
- C3 — [None through 48 sessions](C3/sweep-20261128T181103.552840Z.json).
- C4 — [32 sessions](C4/sweep-20261128T184543.363766Z.json).

## C1 cache measurement rerun

The baseline is the sweep referenced by `paper_values.json`. Later-turn p95 TTFT covers turns 2–8. Each source links to the corresponding per-load result.

| S | Baseline prefix hit % | Rerun request hit % | Rerun prefix hit % | Later-turn p95 TTFT, baseline → rerun (s) | Peak waiting, baseline → rerun | Preemptions, baseline → rerun | Sources |
|---:|---:|---:|---:|---:|---:|---:|---|
| 8 | 67.84 | 69.91 | 69.91 | 1.551 → 1.243 | 0 → 0 | 0 → 0 | [Baseline](C1/full-S8-T8-20261126T202940.659391Z/result.json) · [Rerun](C1/full-S8-T8-20261127T064435.724608Z/result.json) |
| 16 | 66.61 | 68.24 | 68.24 | 1.877 → 1.719 | 0 → 0 | 0 → 0 | [Baseline](C1/full-S16-T8-20261126T203053.918470Z/result.json) · [Rerun](C1/full-S16-T8-20261127T064549.437144Z/result.json) |
| 24 | 36.35 | 61.75 | 50.85 | 4.637 → 3.382 | 3 → 1 | 0 → 0 | [Baseline](C1/full-S24-T8-20261126T203237.179455Z/result.json) · [Rerun](C1/full-S24-T8-20261127T064729.483884Z/result.json) |
| 32 | 23.01 | 47.39 | 20.89 | 17.541 → 18.095 | 7 → 8 | 0 → 0 | [Baseline](C1/full-S32-T8-20261126T203504.619335Z/result.json) · [Rerun](C1/full-S32-T8-20261127T064948.564899Z/result.json) |
| 48 | 16.62 | 41.41 | 16.85 | 53.140 → 56.012 | 19 → 20 | 4 → 3 | [Baseline](C1/full-S48-T8-20261126T203839.705224Z/result.json) · [Rerun](C1/full-S48-T8-20261127T065319.773208Z/result.json) |

## C2 sticky-routing sweep

C2 used two Qwen3-32B replicas with BF16 KV cache on GPUs 2 and 3. It retained the C1 rerun’s model snapshot, vLLM 0.21.0, seed 0, idle-GPU checks, prompt-token reporting, and metrics scrape. The router sent each new session to the replica with fewer assigned sessions and kept all eight turns there. At 8, 16, 24, 32, and 48 concurrent sessions, the replicas split sessions evenly. All 1,024 turns completed without errors. [Sweep](C2/sweep-20261127T072909.617020Z.json) · [Routing and turn records at S=48](C2/full-S48-T8-20261127T074110.977028Z/turns.jsonl)

Queueing first appeared at S=16. Preemption first appeared at S=48, with four preemptions. At S=48, p95 time to first token for turns 2–8 was 35.661 s, compared with 56.012 s in the round-robin C1 rerun. At that load, request usage reported 38.37% of prompt tokens cached, and the replica prefix-cache counters gave a 19.01% hit rate. [C2 at S=16](C2/full-S16-T8-20261127T073545.011676Z/result.json) · [C2 at S=48](C2/full-S48-T8-20261127T074110.977028Z/result.json) · [C1 rerun at S=48](C1/full-S48-T8-20261127T065319.773208Z/result.json)

The published files include both replica readiness records and startup logs, per-load run metadata, results, turn records, and metrics. Each C2 paper value cites its source file. Both GPUs returned to their prelaunch memory levels after shutdown. [C2 paper values](paper_values_c2.json) · [Cleanup record](C2/released-20261127T074614.571921Z.json)

## C3 FP8 KV sweep

Each replica provided 502,224 KV tokens (1,004,448 across GPUs 2 and 3). Both reported FP8 KV, `calculate_kv_scales=False`, and a 16-token block size. [GPU 2 readiness](C3/gpu2-20261128T181103.552840Z-ready.json) · [GPU 3 readiness](C3/gpu3-20261128T181103.552840Z-ready.json) · [GPU 2 cache config](C3/gpu2-20261128T181103.552840Z-cache-config.txt) · [GPU 3 cache config](C3/gpu3-20261128T181103.552840Z-cache-config.txt)

BF16 and FP8 each passed all five checks with the Hermes parser enabled, covering model list, chat, streaming with usage, automatic tool calling, and JSON schema. [BF16 checks](C2-bf16-checks/function-checks-20261128T180821.053331Z/function-checks.json) · [FP8 checks](C3/function-checks-20261128T181520.982431Z/function-checks.json)

All 1,024 turns completed. Each load split sessions evenly between the replicas, and every session stayed on its assigned replica. Queueing first appeared at 24 sessions. The sweep recorded no preemption through 48 sessions. [Sweep](C3/sweep-20261128T181103.552840Z.json) · [GPU release](C3/released-20261128T182410.071376Z.json)

| Sessions | Preemptions | Cached prompt tokens from request usage | Turns 2–8 p95 TTFT (s) | Evidence |
|---:|---:|---:|---:|---|
| 8 | 0 | 80.00% | 0.901 | [Result](C3/full-S8-T8-20261128T181523.700438Z/result.json) |
| 16 | 0 | 80.57% | 1.705 | [Result](C3/full-S16-T8-20261128T181629.941582Z/result.json) |
| 24 | 0 | 80.57% | 2.915 | [Result](C3/full-S24-T8-20261128T181753.923903Z/result.json) |
| 32 | 0 | 80.56% | 4.015 | [Result](C3/full-S32-T8-20261128T181935.757809Z/result.json) |
| 48 | 0 | 80.57% | 4.399 | [Result](C3/full-S48-T8-20261128T182127.441117Z/result.json) |

## C4 native host-offload sweep

C4 kept C2’s BF16 weights, default BF16 KV, 16-token GPU blocks, and balanced sticky routing. GPUs 2 and 3 provided 251,104 and 251,104 GPU KV tokens respectively, each backed by a 100 GiB native host tier. All five function checks passed, all 1,024 turns completed, and each session stayed on its assigned replica. [GPU 2 cache config](C4/gpu2-20261128T184543.363766Z-cache-config.txt) · [GPU 3 cache config](C4/gpu3-20261128T184543.363766Z-cache-config.txt) · [Function checks](C4/function-checks-20261128T185107.143347Z/function-checks.json) · [C4 sweep](C4/sweep-20261128T184543.363766Z.json)

Each pair gives C2 / C4. Request hit rate is cached prompt tokens divided by total prompt tokens across successful requests. It includes host hits on C4. The external hit column shows the increase in the connector’s hit-token counter summed across replicas. Deferred requests can cause repeated prefix lookups, so the table uses stream usage for the hit percentage. [vLLM 48860](https://github.com/vllm-project/vllm/pull/48860)

| Sessions | Preemptions | Request hit rate | External hit tokens | Turns 2–8 p95 TTFT (s) | Evidence |
|---:|---:|---:|---:|---:|---|
| 8 | 0 / 0 | 79.99% / 80.00% | 0 / 0 | 1.658 / 0.893 | [C2](C2/full-S8-T8-20261127T073438.512592Z/result.json) · [C4](C4/full-S8-T8-20261128T185110.186168Z/result.json) |
| 16 | 0 / 0 | 80.56% / 80.56% | 0 / 0 | 2.766 / 2.808 | [C2](C2/full-S16-T8-20261127T073545.011676Z/result.json) · [C4](C4/full-S16-T8-20261128T185217.589584Z/result.json) |
| 24 | 0 / 0 | 80.57% / 80.56% | 0 / 0 | 2.955 / 2.229 | [C2](C2/full-S24-T8-20261127T073708.471166Z/result.json) · [C4](C4/full-S24-T8-20261128T185341.288780Z/result.json) |
| 32 | 0 / 3 | 71.32% / 80.56% | 0 / 233,856 | 9.023 / 3.725 | [C2](C2/full-S32-T8-20261127T073849.913134Z/result.json) · [C4](C4/full-S32-T8-20261128T185522.890271Z/result.json) |
| 48 | 4 / 7 | 38.37% / 80.12% | 0 / 1,797,376 | 35.661 / 14.847 | [C2](C2/full-S48-T8-20261127T074110.977028Z/result.json) · [C4](C4/full-S48-T8-20261128T185725.201438Z/result.json) |

Queueing first appeared at 16 sessions. Preemption first appeared at 32 sessions. At 32 sessions, later-turn p95 TTFT was 3.725 s with C4 versus 9.023 s with C2. The connector reported 233,856 external hit tokens and transferred 57.20 GiB from host to GPU. At 48 sessions, later-turn p95 TTFT was 14.847 s with C4 versus 35.661 s with C2. The connector reported 1,797,376 external hit tokens and transferred 448.90 GiB from host to GPU. Both high-load measurements support H4. [32 sessions](C4/full-S32-T8-20261128T185522.890271Z/result.json) · [48 sessions](C4/full-S48-T8-20261128T185725.201438Z/result.json)

Transfer counters report bytes and cumulative seconds by direction. Histogram bucket bounds and sums are in bytes, and counts are operations. The per-load result files include the external hit and query deltas for each replica and the transfer series with direction labels. [C4 paper values](paper_values_c4.json)

Both GPUs returned to idle. Host MemAvailable was 1,073.813 GiB before launch and 1,079.958 GiB after shutdown (+6.185 GiB relative to the prelaunch minimum of 1,073.774 GiB). [Prelaunch](C4/prelaunch-20261128T184543.363766Z.json) · [Release](C4/released-20261128T190045.348565Z.json)

## H5 failover at 24 sessions

| Run | Moved sessions | Failed attempts | Retries | Detect (s) | First moved p95 TTFT (s) | Survivor preemptions | Survivor peak waiting |
|---|---:|---:|---:|---:|---:|---:|---:|
| [F2](F2/full-S24-T8-20261128T212734.310401Z/result.json) | 12 | 12 | 12 | 0.574 | 18.032 | 2 | 11 |
| [F2-cap](F2-cap/full-S24-T8-20261128T213752.845907Z/result.json) | 12 | 12 | 12 | 0.569 | 70.836 | 0 | 2 |
| [F3](F3/full-S24-T8-20261129T025746.294302Z/result.json) | 12 | 12 | 12 | 0.559 | 17.564 | 0 | 9 |

TTFT starts when the client sends the successful survivor request and includes router admission. Detect time ends at the first displaced dispatch. Survivor peak waiting counts requests in the GPU 2 engine.

F2 moved sessions on turns 5–6 with 12,440–14,659 prompt tokens and 2,064–2,064 cached tokens. 12 of 12 exceeded 2.6 s.

F2-cap moved sessions on turns 5–6 with 12,391–14,572 prompt tokens and 2,064–2,064 cached tokens. 12 of 12 exceeded 2.6 s.

The 14-session cap queued up to 10 distinct displaced sessions. The longest admission wait was 65.139 s.

F3 moved sessions on turns 5–6 with 12,369–14,596 prompt tokens and 2,064–2,064 cached tokens. 12 of 12 exceeded 2.6 s.

The 32 s estimate represents aggregate prefill work for twelve turn-8 histories. The fixed midpoint injection reached shorter histories. Each full run sampled one load, so queueing and preemption observations apply to 24 sessions. [Paper values](paper_values_failover.json)

## C2, C3 and C4 repeat sweeps

| Sweep | Onset | Preemptions 32 | Preemptions 48 | Peak KV 24 | Peak KV 32 | Peak KV 48 | Later p95 TTFT 32 (s) | Later p95 TTFT 48 (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C2r1 | 48 | 0 | 4 | 78.79% | 99.88% | 99.98% | 9.023 | 35.661 |
| C2r2 | 32 | 2 | 1 | 85.06% | 99.98% | 99.92% | 10.011 | 32.887 |
| C2r3 | 32 | 1 | 2 | 85.78% | 99.92% | 99.94% | 5.388 | 35.774 |
| C4r1 | 32 | 3 | 7 | 85.47% | 99.99% | 99.94% | 3.725 | 14.847 |
| C4r2 | 48 | 0 | 3 | 85.70% | 99.89% | 99.99% | 4.323 | 14.841 |
| C4r3 | 32 | 5 | 4 | 85.61% | 100.00% | 99.97% | 4.504 | 16.566 |
| C3r1 | none | 0 | 0 | 42.69% | 57.04% | 85.22% | 4.015 | 4.399 |
| C3r2 | none | 0 | 0 | 42.99% | 53.41% | 84.60% | 3.178 | 3.215 |
| C3r3 | none | 0 | 0 | 39.16% | 57.19% | 85.13% | 3.390 | 4.565 |

| Sweep | Sessions | Mean queue (s) | Share at or under 0.3 s |
|---|---:|---:|---:|
| C2r1 | 8 | unavailable | unavailable |
| C2r1 | 16 | unavailable | unavailable |
| C2r1 | 24 | unavailable | unavailable |
| C2r1 | 32 | unavailable | unavailable |
| C2r1 | 48 | unavailable | unavailable |
| C2r2 | 8 | 0.000004 | 100.00% |
| C2r2 | 16 | 0.000888 | 100.00% |
| C2r2 | 24 | 0.000323 | 100.00% |
| C2r2 | 32 | 0.698624 | 87.11% |
| C2r2 | 48 | 6.603474 | 53.39% |
| C2r3 | 8 | 0.000004 | 100.00% |
| C2r3 | 16 | 0.009316 | 98.44% |
| C2r3 | 24 | 0.016148 | 98.96% |
| C2r3 | 32 | 0.542062 | 80.08% |
| C2r3 | 48 | 6.949044 | 57.81% |
| C4r1 | 8 | unavailable | unavailable |
| C4r1 | 16 | unavailable | unavailable |
| C4r1 | 24 | unavailable | unavailable |
| C4r1 | 32 | unavailable | unavailable |
| C4r1 | 48 | unavailable | unavailable |
| C4r2 | 8 | 0.000005 | 100.00% |
| C4r2 | 16 | 0.002463 | 100.00% |
| C4r2 | 24 | 0.004733 | 99.48% |
| C4r2 | 32 | 0.285898 | 84.77% |
| C4r2 | 48 | 2.991256 | 50.78% |
| C4r3 | 8 | 0.000004 | 100.00% |
| C4r3 | 16 | 0.000176 | 100.00% |
| C4r3 | 24 | 0.010444 | 98.44% |
| C4r3 | 32 | 0.361832 | 87.50% |
| C4r3 | 48 | 3.022932 | 50.00% |
| C3r1 | 8 | unavailable | unavailable |
| C3r1 | 16 | unavailable | unavailable |
| C3r1 | 24 | unavailable | unavailable |
| C3r1 | 32 | unavailable | unavailable |
| C3r1 | 48 | unavailable | unavailable |
| C3r2 | 8 | 0.000005 | 100.00% |
| C3r2 | 16 | 0.001236 | 100.00% |
| C3r2 | 24 | 0.027847 | 93.75% |
| C3r2 | 32 | 0.031051 | 96.88% |
| C3r2 | 48 | 0.066463 | 93.49% |
| C3r3 | 8 | 0.000004 | 100.00% |
| C3r3 | 16 | 0.000005 | 100.00% |
| C3r3 | 24 | 0.002428 | 100.00% |
| C3r3 | 32 | 0.035870 | 95.31% |
| C3r3 | 48 | 0.184789 | 82.55% |

vLLM 0.21.0 records queue time when a request finishes, from its first QUEUED event to its first SCHEDULED event. This excludes waits after a preemption.

| Sweep | Sessions | Turn 1 mismatches | Later-turn mismatches | Largest absolute token difference |
|---|---:|---:|---:|---:|
| C2r2 | 8 | 0 | 34 of 56 | 338 |
| C2r2 | 16 | 0 | 14 of 112 | 37 |
| C2r2 | 24 | 0 | 94 of 168 | 259 |
| C2r2 | 32 | 0 | 118 of 224 | 126 |
| C2r2 | 48 | 0 | 164 of 336 | 368 |
| C2r3 | 8 | 0 | 18 of 56 | 83 |
| C2r3 | 16 | 0 | 7 of 112 | 23 |
| C2r3 | 24 | 0 | 68 of 168 | 458 |
| C2r3 | 32 | 0 | 128 of 224 | 231 |
| C2r3 | 48 | 0 | 213 of 336 | 352 |
| C4r2 | 8 | 0 | 32 of 56 | 305 |
| C4r2 | 16 | 0 | 13 of 112 | 10 |
| C4r2 | 24 | 0 | 101 of 168 | 315 |
| C4r2 | 32 | 0 | 76 of 224 | 258 |
| C4r2 | 48 | 0 | 196 of 336 | 423 |
| C4r3 | 8 | 0 | 25 of 56 | 107 |
| C4r3 | 16 | 0 | 25 of 112 | 66 |
| C4r3 | 24 | 0 | 93 of 168 | 315 |
| C4r3 | 32 | 0 | 67 of 224 | 71 |
| C4r3 | 48 | 0 | 191 of 336 | 420 |
| C3r2 | 8 | 0 | 33 of 56 | 145 |
| C3r2 | 16 | 0 | 48 of 112 | 209 |
| C3r2 | 24 | 0 | 117 of 168 | 259 |
| C3r2 | 32 | 0 | 87 of 224 | 329 |
| C3r2 | 48 | 0 | 203 of 336 | 387 |
| C3r3 | 8 | 0 | 40 of 56 | 169 |
| C3r3 | 16 | 0 | 48 of 112 | 209 |
| C3r3 | 24 | 0 | 130 of 168 | 465 |
| C3r3 | 32 | 0 | 84 of 224 | 124 |
| C3r3 | 48 | 0 | 241 of 336 | 426 |

### Waiting requests by reason

In vLLM 0.21.0, capacity counts requests in the scheduler waiting queue (`vllm/v1/core/sched/scheduler.py:1889`, `vllm/v1/metrics/loggers.py:1075`). Deferred counts requests in the skipped waiting queue (`vllm/v1/core/sched/scheduler.py:1890`, `vllm/v1/metrics/loggers.py:1078`). Each peak is the largest sample on either replica.

| Sweep | Sessions | Peak capacity | Peak deferred |
|---|---:|---:|---:|
| C2r2 | 8 | 0 | 0 |
| C2r2 | 16 | 1 | 0 |
| C2r2 | 24 | 3 | 0 |
| C2r2 | 32 | 7 | 0 |
| C2r2 | 48 | 11 | 0 |
| C2r3 | 8 | 0 | 0 |
| C2r3 | 16 | 1 | 0 |
| C2r3 | 24 | 4 | 0 |
| C2r3 | 32 | 7 | 0 |
| C2r3 | 48 | 11 | 0 |
| C4r2 | 8 | 0 | 0 |
| C4r2 | 16 | 3 | 0 |
| C4r2 | 24 | 2 | 0 |
| C4r2 | 32 | 7 | 3 |
| C4r2 | 48 | 11 | 6 |
| C4r3 | 8 | 0 | 0 |
| C4r3 | 16 | 1 | 0 |
| C4r3 | 24 | 3 | 0 |
| C4r3 | 32 | 6 | 5 |
| C4r3 | 48 | 14 | 9 |
| C3r2 | 8 | 0 | 0 |
| C3r2 | 16 | 1 | 0 |
| C3r2 | 24 | 3 | 0 |
| C3r2 | 32 | 7 | 0 |
| C3r2 | 48 | 15 | 0 |
| C3r3 | 8 | 0 | 0 |
| C3r3 | 16 | 0 | 0 |
| C3r3 | 24 | 2 | 0 |
| C3r3 | 32 | 5 | 0 |
| C3r3 | 48 | 15 | 0 |

## FP8 KV answer quality

Each fresh Qwen3-32B server answered all 1,319 GSM8K main test questions in dataset order on GPU 2, with up to 32 concurrent requests. Each question was one turn with thinking off, temperature zero and a 1,024-token limit. The grader compared the number on the final Answer: line with the reference after ####, ignoring commas and using the last number when the line was absent. C2 used stock BF16 KV. C3 used FP8 KV with default scales and the Hermes parser. [Pinned dataset](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866/main) · [Measurements](paper_values_quality.json)

| Run | Correct | Graded | Accuracy | Token limit hits |
|---|---:|---:|---:|---:|
| BF16-1 | 1227 | 1319 | 93.03% | 0 |
| BF16-2 | 1226 | 1319 | 92.95% | 1 |
| FP8-1 | 1220 | 1319 | 92.49% | 0 |
| FP8-2 | 1222 | 1319 | 92.65% | 0 |

Correctness changed on 3 questions between BF16 runs, 4 between FP8 runs and 27 between the first BF16 and first FP8 runs. FP8 run 1 answered seven fewer questions correctly than BF16 run 1, a gap of 0.53 percentage points. The two BF16 runs differed by one correct answer (0.08 percentage points).

## C2 step token budget at 16 sessions

In vLLM 0.21.0, `vllm/v1/core/sched/scheduler.py:102` resolves the maximum scheduled tokens per step, defaulting to the configured batch token limit. Line 329 initializes the step budget, line 479 subtracts tokens assigned to running requests, and line 529 admits waiting requests only while the remaining budget is positive. Line 783 deducts tokens assigned to each newly scheduled request.

| Run | Step budget | Peak waiting | Capacity | Deferred | Mean queue (ms) | Queue at or below 0.3 s | Later p95 TTFT (s) | Preemptions | GPU 2 KV tokens | GPU 3 KV tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Control | 8,192 | 1 | 1 | 0 | 1.257786 | 100% | 2.383 | 0 | 251,104 | 251,104 |
| Larger budget 1 | 32,768 | 0 | 0 | 0 | 0.005548 | 100% | 2.412 | 0 | 236,080 | 236,080 |
| Larger budget 2 | 32,768 | 0 | 0 | 0 | 0.007592 | 100% | 2.586 | 0 | 236,320 | 236,320 |

The larger budget reduced mean queue time in both runs and neither sampled a waiting request. This supports the step budget hypothesis. The samples give no per-request trace of budget exhaustion. Both larger-budget runs also had smaller KV pools and slightly higher later-turn p95 TTFT. [Measurements](paper_values_budget.json)

## Full-width Figure 4

The [full-width figure](figures/fig_ttft_sweeps_wide.pdf) shows the same 20 later-turn TTFT medians and ranges. Its [draw check](figures/fig_ttft_sweeps_wide_check.json) records the plotted values and text bounds on the 468 by 158.4 pt page.
