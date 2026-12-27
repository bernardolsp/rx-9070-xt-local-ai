# Radiance Wave 4 patch summary

This patch applies on top of Radiance `v2.13.0` with Wave 1 through Wave 3 (`01` through `07`, including PR `#1790`). It adds six upstream Codeberg PRs that fix client compatibility bugs, prevent RDNA4 dual-lane queue collisions, and speed up multi-turn agent workflows on one 16 GB Radeon RX 9070 XT (`gfx1201`) with 32 GB of RAM.

## Included upstream PRs

The file [`radiance-2.13.0-wave4-delta.patch`](radiance-2.13.0-wave4-delta.patch) combines six PRs from `StillDeadcode/radiance`:

| PR | Summary | Local RX 9070 XT verification |
|---|---|---|
| `#1804` | Replaces `#1745` with the updated long-conversation tool-call template fix | 12-turn tool-call trace with duplicate `call_id` returned HTTP `200` with `finish_reason: stop` |
| `#1821` | Maps `enable_thinking: false` and `reasoning_effort: none` or `minimal` on Muse Glimmer to `low` instead of `xhigh` | Output dropped from `220` tokens (`730` reasoning characters) on Wave 3 to `53` tokens (`107` reasoning characters, matching `low`) |
| `#1783` | Reports `finish_reason: stop` instead of `length` when end-of-sequence lands on the exact `max_tokens` boundary | Exact 29-token EOS probe changed from `length` on Wave 3 to `stop` on Wave 4 while 28 tokens still returned `length` |
| `#1823` | Adds `--reply-snapshot on` for sliding-window models (requires `prefix-cache-mib` over 0 and `prefix-resume: nearest`) | On `i6r` at 32K plus 7 follow-up turns with reasoning preserved, re-prefilled tokens dropped from `1,913` to `194` (`-89.9%`) and mean follow-up time to first token dropped from `0.2465 s` to `0.0884 s` (`2.79x` faster). On `i4r` at 34K plus 4 follow-ups, re-prefilled tokens dropped from `2,378` to `94` (`-96.0%`) and mean turn time dropped from `0.973 s` to `0.794 s` (`-18.4%`). Both runs recorded `0.0 MiB` swap growth and reduced KV capacity by `1.7%` (`448,864` on `i6r`, `665,568` on `i4r`). |
| `#1699` | Adds the `mistrallarge5` plugin option `drafter: auto`, `dflash2`, or `mtp` plus `RADIANCE_ML5_BOTH_DRAFTERS=1` | Compiles cleanly and allows switching between MTP and DFlash2 in one `.rad` container without reloading weights |
| `#1807` | Caps default queue reserve to usable `gfx1201` hardware queues and separates dual-lane CP pipes (`@rescbr`) | `fleet_config_test` and `fleet_guard_test` passed; 5 consecutive cold restarts on NemoChonk measured `68.55` to `69.07 tok/s` (`0.3%` variance, `+0.1 MiB` swap) with no dual-lane collisions |

## Local gfx1201 kernel and configuration improvements

In addition to the six upstream PRs above, `radiance-2.13.0-wave4-delta.patch` includes three small local additions in `libr4d/r4d_glimmer_quest.h` and `libr4d/r4d_attn_paged_gqa8.hip` (all off by default except the Quest L2-norm fix):

1. `RADIANCE_GLIMMER_NOPE_SCALE_ALPHA` (default `0`, `L0 = 131072`): multiplies attention scale on Glimmer's 13 global NoPE layers by `1 + alpha * ln(depth / L0)` past `L0` to counter long-context softmax dilution. At `500,754` tokens (`i4r`, 16 GB VRAM, `0.0 MiB` swap), `alpha = 0.0` scored `2/3` (`90.9 tok/s`), `alpha = 0.15` scored `3/3` (`100%` exact) at `109.0 tok/s` (`+19.9%`), `alpha = 0.30` scored `3/3` at `114.0 tok/s` (`+25.4%`), and Quest V2.1 (`TOPK = 49152`, `MIN_CTX = 393216`) plus `alpha = 0.15` scored `3/3` at `104.5 tok/s`.
2. `RADIANCE_GLIMMER_QUEST_MIN_CTX` (default `0`): keeps Glimmer on exact dense attention below the chosen token threshold (`393216` on `i4r` verified `3/3` exact at `350K` and `122.8 tok/s`) before switching to Quest V2.1 past 384K.
3. Quest V2.1 per-head L2 query normalization: implements the warp-reduce L2 normalization documented in `r4d_glimmer_quest.h` so high-norm sink heads do not drown retrieval heads during page selection.
4. `copyless-residents: true` on NemoChonk (`breadchonk-37g-radiance-512k-i6r.yaml`): turns eligible resident demotions into copyless host drops (`93.2 GiB` to `79.9 GiB` device-to-host traffic on `infra-code-v1`), raising code decode by `4.8%` (`80.6` to `84.4 tok/s`), prose by `6.9%` (`68.4` to `73.2 tok/s`), and cutting `infra-code-v1` wall time from `169.4 s` to `163.7 s` (`99.6 tok/s`, `0.0 MiB` swap).

## Merge note for `#1823`

PR `#1823` conflicts in five files with the Wave 3 `--checkpoint-inside` patch (`core/config.cpp`, `core/engine.h`, `core/sched/scheduler.h`, `tests/sched_fakes.h`, and `tests/sched_test.cpp`). The delta patch preserves both features. We verified `--checkpoint-inside` live on NemoChonk `Breadchonk v3.0 37G` (`65,406` to `65,424` token turn-2 resume hit `65,392` cached tokens in `0.701 s`).

## Tested and kept out of default production

1. Glimmer `i6r` with `max-num-seqs: 2` and `max-num-batched-tokens: 512`: on our calibrated `i8head` build with disk Vision, this configuration allocated `487,712` KV tokens. It still rejected a 500K request with HTTP `400`, cut parallel throughput from `394.6` to `331.8 tok/s`, and slowed 350K prefill by `15.6%` (`1,482.5` to `1,250.6 tok/s`, `3/3` recall on both). Keep `max-num-seqs: 3` and `max-num-batched-tokens: 1024` on `i6r`, and switch to `i4r` for requests past 448K.
2. `tlwu/NemoChonk-Nano-95B-A7B-DFlash2` readout-tap port: we ported `tap_mode=readout` support from `rkcth/radiance-omni` and tested it on `Breadchonk v3.0 37G` against adaptive MTP-3 with exact greedy parity (`RESULT=34113`) and `0.0 MiB` swap growth. At default depth `15` (16-row verify), PCIe expert traffic cut speed by about 40% (`62.0` code and `53.3` prose tok/s vs `102.2` and `89.1` tok/s on MTP-3). Setting `draft-short-from: 1` (4-row, 3-token short block) raised decode to `94.5` code and `94.6` prose tok/s (`+10.6%` over MTP-3 on the same prose prompt and tied on the code prompt), but 32K prefill stayed slower (`2,679` vs `3,777 tok/s`). We kept adaptive MTP-3 as the default for NemoChonk.
3. Qwen4 `prefix-resume: nearest`, `checkpoint-inside: auto`, and `reply-snapshot: on`: Qwen4 uses linear-state layers that do not export `rad_arch_ckpt_inside` and are not sliding-window layers. The default `exact` configuration stayed slightly faster (`7.27 s` vs `7.72` to `7.85 s` follow-ups and `0.777 s` vs `0.888 s` 64K resume).
4. RDNA4 `TH_LOAD_NT` (`TH = 1`) on primary IQR weight loads and `v_dual_and_b32` VOPD mask hoisting (`libr4d`): `__builtin_nontemporal_load` bypasses both near (L0/L1) and far (L2/MALL) caches on `gfx1201`, which slowed Glimmer decode by `7.6%` (`232.9` to `215.1 tok/s`) and NemoChonk by `3.3%` (`96.2` to `93.0 tok/s`). Isolating `7,878` `v_dual_and_b32` VOPD pairs alone measured `0.0%` delta on both models (`72.16 s` vs `71.98 s` on Glimmer; `169.48 s` vs `169.46 s` on NemoChonk), showing both hot loops are already memory-bandwidth or PCIe bound. Both changes were reverted.

## Matched real-corpus prefill comparison

Using a fixed Python, Markdown, and C++ corpus at client wall time to first token (`0.0 MiB` swap delta on both engines):

| Prompt depth | Radiance Wave 4 NemoChonk (`Breadchonk 37G`, 512K `i6r`, unthrottled batch) | ExLlamaV3 `rdna4-lab` + PR `#755` (`SC2.60bpw`, 256K `Q4`, `CHUNK=12288`) |
|---|---|---|
| 32K | `4,006 tok/s` (`8.18 s`) | `4,197 tok/s` (`7.81 s`) |
| 128K | `3,891 tok/s` (`33.68 s`) | `4,384 tok/s` (`29.90 s`) |
| 250K | `3,744 tok/s` (`68.20 s`) | `4,146 tok/s` (`61.60 s`) |
