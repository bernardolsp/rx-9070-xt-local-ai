# deep-eng-v2 3D graphics and systems benchmark

This directory contains `deep-eng-v2`, a harder follow-up to [deep-eng-v1](../deep-eng/README.md). Each task creates an isolated git repository with 6 to 16 files, a problem statement in `ISSUE.md`, and a visible smoke test. The model edits and tests the repository with full file and shell tools (`read`, `grep`, `glob`, `edit`, `write`, and `bash`). After the run finishes, a hidden test suite (`go test -race` and Python integration checks) grades the repository out of 100 points across 55 deterministic checks.

![deep-eng-v2 4-model scoreboard](../assets/deep-eng-v2-scoreboard.png)

## Reference results (December 2026)

We ran all four models with the same `omp --mode=json` harness and a 600-second limit per task.

| Model | Hardware and runtime | Score | Perfect tasks | Hidden checks | Total time | Turns and tool calls | Output tokens | Failed checks |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Gemini 4 Neon (`medium`) | Cloud API | 100 / 100 | 6 / 6 | 55 / 55 | 1,545.3 s (25.8 m) | 62 / 134 | 171,170 | None |
| DeepSeek v4.1 Flash (`medium`) | Cloud API | 100 / 100 | 6 / 6 | 55 / 55 | 513.9 s (8.6 m) | 106 / 172 | 214,181 | None |
| NemoChonk-Nano 95B (`low`) | Local RX 9070 XT 16 GB, Radiance v2.13.0, `IQ2R-XL` 320K + vision | 100 / 100 | 6 / 6 | 55 / 55 | 2,170.0 s (36.2 m) | 119 / 250 | 227,747 | None |
| Muse Glimmer 1.5 30B (`Coder393 Calib`, `medium`) | Local RX 9070 XT 16 GB, Radiance v2.13.0 + `#1675`/`#1657`, `i6r` 512K + vision | 100 / 100 | 6 / 6 | 55 / 55 | 1,068.1 s (17.8 m) | 126 / 162 | 66,600 | None |
| Muse Glimmer 1.5 30B (old `dannybastos`, `medium`) | Local RX 9070 XT 16 GB, Radiance v2.13.0, `i6r` 548K + vision | 95 / 100 | 4 / 6 | 53 / 55 | 645.3 s (10.8 m) | 131 / 164 | 64,992 | `voxel_csg_raytracer` (`render_psnr`), `bytecode_vm_jit_gc` (`tco_mutual_recursion`) |

## Per-task breakdown

| Task ID (points) | Gemini 4 Neon | DeepSeek v4.1 Flash | NemoChonk 95B (local) | Glimmer 1.5 30B (local) |
|---|---|---|---|---|
| `voxel_csg_raytracer` (20) | 20/20 (261 s) | 20/20 (125 s) | 20/20 (442 s) | 20/20 (317 s, `Coder393 Calib`; old 18/20) |
| `pbr_shader_rasterizer` (15) | 15/15 (221 s) | 15/15 (51 s) | 15/15 (98 s) | 15/15 (72 s) |
| `bytecode_vm_jit_gc` (20) | 20/20 (356 s) | 20/20 (128 s) | 20/20 (600 s) | 20/20 (469 s, `Coder393 Calib`; old 17/20) |
| `lsm_btree_tx_engine` (20) | 20/20 (295 s) | 20/20 (105 s) | 20/20 (336 s) | 20/20 (82 s) |
| `async_crdt_collab_sync` (15) | 15/15 (219 s) | 15/15 (38 s) | 15/15 (290 s) | 15/15 (66 s) |
| `monorepo_200k_rootcause` (10) | 10/10 (179 s) | 10/10 (53 s) | 10/10 (389 s) | 10/10 (63 s) |

## What the tasks test

| Task ID | Points | Hidden checks | Scope |
|---|---:|---:|---|
| `voxel_csg_raytracer` | 20 | 10 | Go 3D raytracer: CSG interval booleans, inverse-transpose normals, SAH BVH under 15% node visits, Snell refraction and total internal reflection, watertight closed-manifold mesh export (Euler characteristic and volume), and pixel PSNR against a reference PPM |
| `pbr_shader_rasterizer` | 15 | 10 | Go 3D software rasterizer: right-handed camera and projection matrices, 3D homogeneous near-plane clipping, perspective-correct `1/w` UV interpolation, top-left fill rule, Cook-Torrance GGX PBR shading, ACES and sRGB output, and 3x3 PCF shadow maps |
| `bytecode_vm_jit_gc` | 20 | 9 | Go compiler and stack VM: shared mutable upvalues, 200,000-deep mutual-recursion tail-call optimization, `try`/`catch`/`finally` unwinding across `return` and `throw`, and mark-and-sweep garbage collection under `StressGC` |
| `lsm_btree_tx_engine` | 20 | 9 | Go leveled LSM-Tree: sequence-numbered snapshots held across compactions, tombstone retention to stop key resurrection, Bloom filters under 3% false positives, merging range iterators, CRC-checked SSTables, torn WAL recovery, and a 500-op randomized model checker |
| `async_crdt_collab_sync` | 15 | 7 | Go RGA text CRDT: deterministic tie-breaking, causal buffering for out-of-order and delete-before-insert operations, minimal vector-clock delta sync, and a 40-seed 5-replica chaos convergence simulator |
| `monorepo_200k_rootcause` | 10 | 10 | Polyglot Go and Python monorepo (16 files, 97 KB): Go HTTP response body drain and bounded jitter backoff, Python `Decimal` half-even rounding and DST UTC billing windows, tenant-scoped SQLite idempotency, and recursive configuration deep merge |

## Scope limits

These tasks test mathematical, graphics, compiler, storage, and concurrency correctness inside self-contained 6-to-16 file repositories with clear specifications. They do not measure navigation across large legacy codebases or open-ended multi-hour tasks. Pair these results with [Openbot](../openbot-eval/README.md) and standard public suites such as Terminal-Bench.

## How to run the suite

You need Python 3.10 or newer and Go 1.21 or newer. The runner uses only the Python standard library.

1. Run the self-test to make sure that the starter repositories score 2 / 100 and the reference fixes score 100 / 100.

```sh
python3 -B deep-eng-v2/deep_eng_v2_bench.py --self-test
```

2. If you want to test a model through the full `omp` harness, run this command.

```sh
python3 -B deep-eng-v2/deep_eng_v2_bench.py \
  --runner omp \
  --model <provider/model-id> \
  --arm my-model \
  --thinking medium \
  --timeout 600 \
  --out results.json
```

3. If you want to test an OpenAI-compatible HTTP endpoint without `omp`, run this command.

```sh
python3 -B deep-eng-v2/deep_eng_v2_bench.py \
  --runner openai \
  --base-url http://127.0.0.1:8000 \
  --model my-model \
  --arm my-model-api \
  --timeout 600 \
  --out results.json
```
