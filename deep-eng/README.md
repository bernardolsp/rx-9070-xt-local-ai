# `deep-eng-v1` — Open-Source Agentic Systems Engineering Benchmark

A deterministic, executable, zero-judge-bias benchmark for evaluating local and cloud coding agents inside a **real coding harness** (`omp` with full `read`/`grep`/`glob`/`edit`/`write`/`bash` tools, or OpenAI-compatible API mode).

Every task materializes an isolated temporary git repository with a realistic multi-file codebase, `ISSUE.md`, and a visible smoke test. After the agent finishes editing and testing, a **hidden adversarial grader** (crash-injection fuzzers, `go test -race` + goroutine-leak checks, concurrent MVCC SSI schedules, multi-hop incident simulators, 30-seed Raft fault injection, and DAG mutation checks) scores the final workspace deterministically out of **`100` points (`49` hidden checks)**.

![deep-eng-v1 4-Model Full-omp Scoreboard](../assets/deep-eng-v1-scoreboard.png)

## Reference Scores (Full `omp` Harness, December 2026)

| Model (`omp --mode=json`) | Runtime / Hardware | Score | Perfect | Wall Time | Turns / Tools | Output Tokens | Only Miss |
|---|---|---:|---:|---:|---:|---:|---|
| **Muse Glimmer 1.5 30B** (`medium`) | **Local 16 GB RX 9070 XT** (`IQ4R-S-V4 i8head`, `548K i6r` + Vision) | **`100 / 100`** | **`7 / 7`** | **`418.4 s`** (`7.0m`) | `81 / 119` | **`46,805`** (`1.0×`) | *None* |
| **Gemini 4 Neon** (`medium`) | Cloud Frontier | **`100 / 100`** | **`7 / 7`** | `1,327.1 s` (`22.1m`) | `63 / 120` | `137,081` (`2.9×`) | *None* |
| **NemoChonk-Nano 95B** (`low`) | **Local 16 GB RX 9070 XT** (`IQ2R-XL` `INT8` trunk + `u2` exp, `320K FP8` + Vision) | **`97 / 100`** | **`6 / 7`** | `1,470.4 s` (`24.5m`) | `99 / 204` | `165,254` (`3.5×`) | `raft_lite_election` (`figure8_commit_rule`, `4/5`) |
| **DeepSeek v4.1 Flash** (`medium`) | Cloud Fast/Mid MoE | **`96 / 100`** | **`6 / 7`** | `382.4 s` (`6.4m`) | `68 / 101` | `115,093` (`2.5×`) | `incremental_build_dag` (`dag_waves` + `stale_gc`, `3/5`) |

## The 7 Tasks (`100` Points, `49` Hidden Checks)

| Tier | Task ID | Points | Hidden Checks | What It Tests |
|---|---|---:|---:|---|
| Tier 1 | `wal_crash_recovery` | `15` | `10` | Multi-file Python WAL store: torn-write CRC truncation, atomic compaction, fsync/replay ordering across 50 seeded crash injections |
| Tier 1 | `go_race_broker` | `15` | `9` | Multi-file Go pub/sub broker: lock-order deadlock, slow-subscriber goroutine leak, and `context.Cancel` race verified under `go test -race` |
| Tier 1 | `mvcc_write_skew` | `15` | `10` | Multi-file Python MVCC store: upgrading snapshot isolation to full Serializable Snapshot Isolation (`rw`-antidependency cycle detection) across 40 concurrent schedules |
| Tier 2 | `longctx_billing_drift` | `15` | `5` | Multi-file monorepo + logs + migrations: 3 interacting root causes (config override, serializer/rounding drift, retry idempotency) |
| Tier 2 | `longctx_cache_storm` | `15` | `5` | Multi-file monorepo + incident logs: singleflight cache stampede, negative-cache TTL, tenant/auth key separation, stale invalidation ordering |
| Tier 3 | `raft_lite_election` | `15` | `5` | Deterministic 30-seed Raft simulator under partitions, drops, and duplicates — including the §5.4.2 Figure-8 commit rule |
| Tier 3 | `incremental_build_dag` | `10` | `5` | Incremental content-hashed build DAG with cycle detection, deterministic topological waves, early-cutoff propagation, and stale artifact GC |

## Quickstart

Requires **Python 3.10+** (standard library only) and **Go 1.21+** (for `go test -race` in `go_race_broker`).

### 1. Verify benchmark integrity (`--self-test`)

Verifies that every starter repo fails its hidden suite (`18/100`) and every reference oracle passes **`100/100` (`49/49`)**:

```sh
python3 -B deep-eng/deep_eng_bench.py --self-test
```

### 2. Run against any model via full `omp` harness

```sh
python3 -B deep-eng/deep_eng_bench.py \
  --runner omp \
  --model <provider/model-id> \
  --arm my-model \
  --thinking medium \
  --timeout 360 \
  --out results.json
```

### 3. Run against any OpenAI-compatible HTTP endpoint (no `omp` required)

```sh
python3 -B deep-eng/deep_eng_bench.py \
  --runner openai \
  --base-url http://127.0.0.1:8000 \
  --model my-model \
  --arm my-model-api \
  --timeout 360 \
  --out results.json
```

Run a single task with `--tasks wal_crash_recovery` or list all tasks with `--list`.
