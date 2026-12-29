# Radiance Wave 4 patch summary

This patch applies cleanly on top of Radiance `v2.13.0` (`fdf733d9`) with `glimmer-turbo`, `glimmer-rotkv`, and Wave 3 (`00a`, `00b`, `radiance-2.13.0-wave3-full.patch` or `01` through `06`, and `07-pr-1790-pixtral-resize.patch`). It adds six upstream Codeberg PRs that fix client compatibility bugs, prevent RDNA4 dual-lane queue collisions, and speed up multi-turn agent workflows on one 16 GB Radeon RX 9070 XT (`gfx1201`) with 32 GB of RAM.

## How to apply

From a clean `StillDeadcode/radiance` `v2.13.0` (`fdf733d9`) checkout:

```sh
git apply /path/to/patches/radiance-2.13.0-glimmer-turbo.patch
git apply /path/to/patches/radiance-2.13.0-glimmer-rotkv.patch
git apply /path/to/patches/radiance-wave3/00a-pr-1561-autochunk-checkpoint-inside.patch
git apply /path/to/patches/radiance-wave3/00b-pr-1685-dsa-score8-prefill.patch
git apply /path/to/patches/radiance-wave3/radiance-2.13.0-wave3-full.patch
git apply /path/to/patches/radiance-wave3/07-pr-1790-pixtral-resize.patch
git apply /path/to/patches/radiance-wave4/radiance-2.13.0-wave4-delta.patch
```

## Included upstream PRs

The file [`radiance-2.13.0-wave4-delta.patch`](radiance-2.13.0-wave4-delta.patch) combines six PRs from `StillDeadcode/radiance` (`Apache-2.0`):

| PR | Author | Summary | Local RX 9070 XT verification |
|---|---|---|---|
| `#1804` | `@ErikBAndersen` | Replaces `#1745` with the updated long-conversation tool-call template fix | 12-turn tool-call trace with duplicate `call_id` returned HTTP `200` with `finish_reason: stop` |
| `#1821` | `@ErikBAndersen` | Maps `enable_thinking: false` and `reasoning_effort: none` or `minimal` on Muse Glimmer to `low` instead of `xhigh` | Output dropped from `220` tokens (`730` reasoning characters) on Wave 3 to `53` tokens (`107` reasoning characters, matching `low`) |
| `#1783` | `@ErikBAndersen` | Reports `finish_reason: stop` instead of `length` when end-of-sequence lands on the exact `max_tokens` boundary | Exact 29-token EOS probe changed from `length` on Wave 3 to `stop` on Wave 4 while 28 tokens still returned `length` |
| `#1823` | `@ErikBAndersen` | Adds `--reply-snapshot on` for sliding-window models (requires `prefix-cache-mib` over 0 and `prefix-resume: nearest`) | On `i6r` at 32K plus 7 follow-up turns with reasoning preserved, re-prefilled tokens dropped from `1,913` to `194` (`-89.9%`) and mean follow-up time to first token dropped from `0.2465 s` to `0.0884 s` (`2.79x` faster). On `i4r` at 34K plus 4 follow-ups, re-prefilled tokens dropped from `2,378` to `94` (`-96.0%`) and mean turn time dropped from `0.973 s` to `0.794 s` (`-18.4%`). Both runs recorded `0.0 MiB` swap growth and reduced KV capacity by `1.7%` (`448,864` on `i6r`, `665,568` on `i4r`). |
| `#1699` | `@NeuralNotwerk` | Adds the `mistrallarge5` plugin option `drafter: auto`, `dflash2`, or `mtp` plus `RADIANCE_ML5_BOTH_DRAFTERS=1` | Compiles cleanly and allows switching between MTP and DFlash2 in one `.rad` container without reloading weights |
| `#1807` | `@rescbr` | Caps default queue reserve to usable `gfx1201` hardware queues and separates dual-lane CP pipes | `fleet_config_test` and `fleet_guard_test` passed; 5 consecutive cold restarts on NemoChonk measured `68.55` to `69.07 tok/s` (`0.3%` variance, `+0.1 MiB` swap) with no dual-lane collisions |

## Local gfx1201 kernel and configuration improvements

In addition to the six upstream PRs above, `radiance-2.13.0-wave4-delta.patch` includes two opt-in local additions in `libr4d/r4d_glimmer_quest.h` and `libr4d/r4d_attn_paged_gqa8.hip` (both off by default):

1. `RADIANCE_GLIMMER_NOPE_SCALE_ALPHA` (default `0`, `L0 = 131072`): multiplies attention scale on Glimmer's 13 global NoPE layers by `1 + alpha * ln(depth / L0)` past `L0` to counter long-context softmax dilution. At `500,754` tokens (`i4r`, 16 GB VRAM, `0.0 MiB` swap), `alpha = 0.0` scored `2/3` (`90.9 tok/s`), `alpha = 0.15` scored `3/3` (`100%` exact) at `109.0 tok/s` (`+19.9%`), `alpha = 0.30` scored `3/3` at `114.0 tok/s` (`+25.4%`), and Quest V2.1 (`TOPK = 49152`, `MIN_CTX = 393216`) plus `alpha = 0.15` scored `3/3` at `104.5 tok/s`. At `650,750` tokens, both dense and Quest (`PAGE_TILES=4`) dropped to `1/3` (`99.4` to `106.3 tok/s`), marking `500K` as the inference-only exact-recall ceiling.
2. `RADIANCE_GLIMMER_QUEST_MIN_CTX` (default `0`): keeps Glimmer on exact dense attention below the chosen token threshold (`393216` on `i4r` verified `3/3` exact at `350K` and `122.8 tok/s`) before switching to Quest V2.1 past 384K. Pair with `RADIANCE_GLIMMER_QUEST_PAGE_TILES=4` so Quest keeps 64-token pages past 512K and avoids 128-token page loops at 650K.
3. `copyless-residents: true` on NemoChonk (`breadchonk-37g-radiance-512k-i6r.yaml`): turns eligible resident demotions into copyless host drops (`93.2 GiB` to `79.9 GiB` device-to-host traffic on `infra-code-v1`), raising code decode by `4.8%` (`80.6` to `84.4 tok/s`), prose by `6.9%` (`68.4` to `73.2 tok/s`), and cutting `infra-code-v1` wall time from `169.4 s` to `163.7 s` (`99.6 tok/s`, `0.0 MiB` swap).

## Merge note for `#1823` and PR `#1561` (`--checkpoint-inside`)

PR `#1823` conflicts in five files with PR `#1561` (`--checkpoint-inside`, now bundled directly as [`../radiance-wave3/00a-pr-1561-autochunk-checkpoint-inside.patch`](../radiance-wave3/00a-pr-1561-autochunk-checkpoint-inside.patch)) in `core/config.cpp`, `core/engine.h`, `core/sched/scheduler.h`, `tests/sched_fakes.h`, and `tests/sched_test.cpp`. The delta patch preserves both features. Upstream closed PR `#1561` because Radiance `v2.14.0` moved to `--prefill-span` (with `@ErikBAndersen`'s follow-up PR `#1917` for `mistrallarge5`). On our `v2.13.0` stack we keep `00a` because our NemoChonk recipes rely on it for `4,006 tok/s` 32K prefill and `0.701 s` 65K turn-2 resume (`65,406` to `65,424` tokens hitting `65,392` cached tokens).

## Tested and kept out of default production

1. Glimmer `i6r` with `max-num-seqs: 2` and `max-num-batched-tokens: 512`: on our calibrated `i8head` build with disk Vision, this configuration allocated `487,712` KV tokens. It still rejected a 500K request with HTTP `400`, cut parallel throughput from `394.6` to `331.8 tok/s`, and slowed 350K prefill by `15.6%` (`1,482.5` to `1,250.6 tok/s`, `3/3` recall on both). Keep `max-num-seqs: 3` and `max-num-batched-tokens: 1024` on `i6r`, and switch to `i4r` for requests past 448K.
2. `tlwu/NemoChonk-Nano-95B-A7B-DFlash2` readout-tap port: we ported `tap_mode=readout` support from `rkcth/radiance-omni` and tested it on `Breadchonk v3.0 37G` against adaptive MTP-3 with exact greedy parity (`RESULT=34113`) and `0.0 MiB` swap growth. At default depth `15` (16-row verify), PCIe expert traffic cut speed by about 40% (`62.0` code and `53.3` prose tok/s vs `102.2` and `89.1` tok/s on MTP-3). Setting `draft-short-from: 1` (4-row, 3-token short block) raised decode to `94.5` code and `94.6` prose tok/s (`+10.6%` over MTP-3 on the same prose prompt and tied on the code prompt), but 32K prefill stayed slower (`2,679` vs `3,777 tok/s`). We kept adaptive MTP-3 as the default for NemoChonk.
3. Qwen4 `prefix-resume: nearest`, `checkpoint-inside: auto`, and `reply-snapshot: on`: Qwen4 uses linear-state layers that do not export `rad_arch_ckpt_inside` and are not sliding-window layers. The default `exact` configuration stayed slightly faster (`7.27 s` vs `7.72` to `7.85 s` follow-ups and `0.777 s` vs `0.888 s` 64K resume).
4. Quest V2.1 per-head L2 query normalization (reverted): re-implementing L2 normalization in `quest_score_body` dropped 650K recall to `0/3` (`ct=2048`). Unnormalized Quest V2.1 scoring is required in rotated space.
5. NemoChonk `xprefetch` deeper queue (`kXpSlots = 4`, `kXpBehind = 6`, rejected): wider lookahead dropped prefetch accuracy from `58.5%` to `52.1%` and reduced resident experts (`241` to `229`), leaving `infra-code-v1` slightly slower (`146.28` vs `145.45 s`, `97.2` vs `97.7 tok/s`).
6. RDNA4 ISA cache-hint and VOPD ablations (`libr4d`, reverted): `TH_LOAD_NT` (`TH = 1`) on primary IQR weight loads slowed Glimmer decode by `7.6%` (`232.9` to `215.1 tok/s`) and NemoChonk by `3.3%` (`96.2` to `93.0 tok/s`) by bypassing L0/L1 near caches. Switching to `TH_LOAD_RT_NT` (`TH = 5`, near temporal and far non-temporal) recovered the L0/L1 loss (`244.4` vs `246.2 tok/s` Glimmer; `98.4` vs `97.7 tok/s` NemoChonk) but stayed within `+/-0.7%` noise. Isolating `7,878` `v_dual_and_b32` VOPD pairs measured `0.0%` delta on both models (`72.16 s` vs `71.98 s` Glimmer; `169.48 s` vs `169.46 s` NemoChonk), confirming both hot loops are bandwidth-bound.

## Matched real-corpus prefill comparison

Using a fixed Python, Markdown, and C++ corpus at client wall time to first token (`0.0 MiB` swap delta on both engines):

| Prompt depth | Radiance Wave 4 NemoChonk (`Breadchonk 37G`, 512K `i6r`, unthrottled batch) | ExLlamaV3 `rdna4-lab` + PR `#755` (`SC2.60bpw`, 256K `Q4`, `CHUNK=12288`) |
|---|---|---|
| 32K | `4,006 tok/s` (`8.18 s`) | `4,197 tok/s` (`7.81 s`) |
| 128K | `3,891 tok/s` (`33.68 s`) | `4,384 tok/s` (`29.90 s`) |
| 250K | `3,744 tok/s` (`68.20 s`) | `4,146 tok/s` (`61.60 s`) |

## License

`radiance-2.13.0-wave4-delta.patch` combines six upstream `StillDeadcode/radiance` pull requests (`Apache-2.0`) with our local additions (`RADIANCE_GLIMMER_NOPE_SCALE_ALPHA`, `RADIANCE_GLIMMER_QUEST_MIN_CTX`, and `#1823`/`#1561` merge glue, dual-licensed under `MIT-0 OR Apache-2.0`). The combined patch and binaries built from it can be distributed under `Apache-2.0`. See [`../../LICENSE`](../../LICENSE), [`../../LICENSE-APACHE`](../../LICENSE-APACHE), and [`../README.md`](../README.md).
