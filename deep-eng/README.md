# deep-eng-v1 agentic coding benchmark

This directory contains `deep-eng-v1`, an automated coding benchmark for local and hosted language models. Every task runs inside an isolated git repository with full file and shell tools (`read`, `grep`, `glob`, `edit`, `write`, and `bash`) through the `omp` harness or through an OpenAI-compatible HTTP endpoint.

After the model finishes editing files, a hidden test script grades the workspace out of 100 points across 49 executable checks. The grader uses no language model as a judge.

![deep-eng-v1 4-model scoreboard](../assets/deep-eng-v1-scoreboard.png)

## Reference results (December 2026)

We ran all four models with the same `omp --mode=json` harness and a 360-second limit per task.

| Model | Hardware and runtime | Score | Perfect tasks | Total time | Turns and tool calls | Output tokens | Failed checks |
|---|---|---:|---:|---:|---:|---:|---|
| Muse Glimmer 1.5 30B (`medium`) | Local RX 9070 XT 16 GB, Radiance v2.13.0, `i6r` 548K + vision | 100 / 100 | 7 / 7 | 418.4 s (7.0 m) | 81 / 119 | 46,805 | None |
| Gemini 4 Neon (`medium`) | Cloud API | 100 / 100 | 7 / 7 | 1,327.1 s (22.1 m) | 63 / 120 | 137,081 | None |
| NemoChonk-Nano 95B (`Breadchonk 37G`, `low`) | Local RX 9070 XT 16 GB, Radiance v2.13.0, `16/28` `down` `u3`/`u4` 320K text-only | 100 / 100 | 7 / 7 | 808.0 s (13.5 m) | 86 / 172 | 83,324 | None |
| NemoChonk-Nano 95B (stock `IQ2R-XL`, `low`) | Local RX 9070 XT 16 GB, Radiance v2.13.0, `IQ2R-XL` 320K + vision | 97 / 100 | 6 / 7 | 1,470.4 s (24.5 m) | 99 / 204 | 165,254 | `raft_lite_election` (`figure8_commit_rule`) |
| DeepSeek v4.1 Flash (`medium`) | Cloud API | 96 / 100 | 6 / 7 | 382.4 s (6.4 m) | 68 / 101 | 115,093 | `incremental_build_dag` (`dag_waves_and_determinism`, `stale_gc_and_artifact_cache`) |

## Limits of this benchmark

Two models reached 100 / 100 on `deep-eng-v1`, so this suite no longer separates Muse Glimmer 1.5 30B from Gemini 4 Neon. Use [deep-eng-v2](../deep-eng-v2/README.md) when you need harder 3D geometry, compiler, storage, and concurrency tasks that separate 30B models from larger models.

## Tasks in the suite

| Tier | Task ID | Points | Hidden checks | Scope |
|---|---|---:|---:|---|
| Tier 1 | `wal_crash_recovery` | 15 | 10 | Python write-ahead log: torn-write CRC truncation, atomic compaction, and replay order across 50 crash injections |
| Tier 1 | `go_race_broker` | 15 | 9 | Go pub/sub broker: lock-order deadlock, slow-subscriber goroutine leak, and cancel race under `go test -race` |
| Tier 1 | `mvcc_write_skew` | 15 | 10 | Python MVCC store: upgrading snapshot isolation to serializable snapshot isolation across 40 schedules |
| Tier 2 | `longctx_billing_drift` | 15 | 5 | Multi-file repository with logs and migrations: configuration override, rounding drift, and retry idempotency |
| Tier 2 | `longctx_cache_storm` | 15 | 5 | Multi-file repository with incident logs: singleflight stampede, negative cache TTL, tenant key separation, and invalidation order |
| Tier 3 | `raft_lite_election` | 15 | 5 | Deterministic 30-seed Raft simulator with network partitions, duplicate messages, and the section 5.4.2 Figure-8 commit rule |
| Tier 3 | `incremental_build_dag` | 10 | 5 | Content-hashed build DAG with cycle detection, deterministic waves, early cutoff, and stale artifact cleanup |

## How to run the suite

You need Python 3.10 or newer and Go 1.21 or newer. The runner uses only the Python standard library.

1. Run the self-test to make sure that the starter repositories fail (18 / 100) and the reference fixes pass (100 / 100).

```sh
python3 -B deep-eng/deep_eng_bench.py --self-test
```

2. If you want to test a model through the full `omp` tool harness, run this command.

```sh
python3 -B deep-eng/deep_eng_bench.py \
  --runner omp \
  --model <provider/model-id> \
  --arm my-model \
  --thinking medium \
  --timeout 360 \
  --out results.json
```

3. If you want to test an OpenAI-compatible HTTP server without `omp`, run this command.

```sh
python3 -B deep-eng/deep_eng_bench.py \
  --runner openai \
  --base-url http://127.0.0.1:8000 \
  --model my-model \
  --arm my-model-api \
  --timeout 360 \
  --out results.json
```

To run one task, add `--tasks wal_crash_recovery`. To list all tasks, run `--list`.
