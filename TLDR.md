# Quick reference for one 16 GB Radeon RX 9070 XT

Hardware: AMD Radeon RX 9070 XT 16 GB (`gfx1201`), Ryzen 5 7600X (6C/12T), 32 GB DDR5-6000 RAM, Ubuntu 26.04.1 (Linux HIP). One model runs at a time behind `llama-swap v286` with zero swap growth.

## Active model lineup (unified Radiance v2.13.0 Wave 3)

| Role | Model and quant | Context (disk vision) | Slots | Decode (code / prose) | Prefill | Scores (`infra` / `chat` / `v1` / `v2`) |
|---|---|---|---:|---|---|---|
| Daily coding | Muse Glimmer 1.5 30B (`Coder393 Calib` `i8` head, `i6r` KV) | 524K (disk Vision) | 3 | 229.7 avg / 393.9 peak (`67.0 s` `infra`, `263` 3-slot) | 2,125 t/s (120K) | 100 / 120 / 100 / 100 |
| Long sessions | Muse Glimmer 1.5 30B (`Coder393 Calib`, `i4r` KV + Quest V2.1) | 786K (disk Vision, `MALL=1`) | 3 | 218.0 avg / 352.3 peak (`132.1 t/s` at 730K) | 1,975 t/s (120K) | 91 / 116 / 100 / 100 |
| Heavy 95B coding | NemoChonk-Nano 95B (`Breadchonk v3.0 37G`, `i6r` KV) | 512K native VRAM + disk Pixtral Vision | 1 | 115.2 avg / 132.3 peak (`66.9 t/s` at 500K) | 4,026 to 4,964 t/s | 99 / 120 / 100 / 100 |
| Fast cold prefill | Qwen4-35B-A3B (`StillDeadcode 1215`, `INT8` KV) | 307K | 3 | 272 to 283 / 172 to 207 t/s | 8,435 t/s | 87 (`T=1.0`) / not run / not run |
| 95B fallback | NemoChonk-Nano 95B (`SC2.60bpw` on ExLlamaV3 RDNA4) | 256K | 2 (128K) | 107 to 128 / 106.6 t/s | 2,321 t/s | 100 / Feature eval 76.5 |

## Verified reasoning settings

- Muse Glimmer 1.5 30B (`Coder393 Calib`): use `reasoning_effort: medium` (100/100 on `infra-code-v1` in 86 s with 18.4% fewer tokens, 100/100 on `deep-eng-v1`, 100/100 on `deep-eng-v2`). Avoid unbounded `high`, because it takes 3 times longer for the same score.
- NemoChonk-Nano 95B (`Breadchonk v4.0 37G` on Radiance Wave 4): use `kv-cache-dtype: i6r` at `max-model-len: 524288` (`512K` native VRAM, lower KLD than `FP8` and `0` sure flips on coding and agent domains), `vision-tower-placement: disk`, `mm-max-patches: 4096`, `host-pool-mib: 21504` (`+0.0 MiB` swap), `reasoning-effort: high`, `reasoning-effort-map: medium=high,minimal=low,xhigh=max`, `max_tokens: 32768`, and no `thinking-token-budget` cap (dropping the legacy `6144` cap lifted local Terminal-Bench 2.0 from `10 / 15` to `11 / 15` with fewer output tokens).
- Qwen4-35B-A3B: `low`, `medium`, and `high` all work cleanly on Radiance `v2.13.0` (`#1573` fixed the `high` loop).

## Key limits to know before you deploy

1. Glimmer exact multi-needle recall holds at 100% up to 350K tokens and drops past 400K to 500K tokens on repetitive text because its 13 global layers use no positional encoding (`NoPE`).
2. Keep `RADIANCE_CPU_TAIL=0` on 6-core CPUs when running 2-bit NemoChonk experts, because GPU PCIe streaming ran 14% faster in local tests.
3. Set `ROCR_VISIBLE_DEVICES=0` so ROCm ignores the Ryzen integrated GPU, and build Radiance with `-DRAD_WITH_FFMPEG=ON` if you want RAM-resident vision (`vision-tower-placement: ram`).

## True-teacher KLD and Terminal-Bench 2.0 validation

- Against untouched BF16 and native MXFP4 teachers recorded on a patched `gfx942` MI300X (`7` out-of-distribution domains, `27,422` to `27,775` positions), our calibrated Glimmer build cut mean KLD by `34.3%` (`0.05828` to `0.03832`) and median KLD by `56.5%` vs `dannybastos` at the same `16.7 GiB` size, with `0` sure-position flips on real agent and coding domains. Our `Breadchonk 37G` build cut mean KLD by `15.5%` (`0.05242` to `0.04428`) and p99 tail error by `21.8%` vs `danielcherubini` `IQ2R-XL` with `0 MiB` swap. Repacking `chleba/breadchonk-nano-95b` `v4.0` locally in `190` seconds (`rad-convert --reuse --changed`, `88` Shard-1 tensors) cut out-of-distribution perplexity further from `2.7076` to `2.6667`.
- On the full `n=88` OpenEvals Terminal-Bench 2.1 suite (`harborframework/terminal-bench-2.1@3e235df`, `Pi`, `xhigh`, `2.5x` time limits, `0` infra errors), our `16.66 GiB` calibrated Glimmer build passed `68 / 88` (`77.3%`, `7` timeouts) on pass 1 and **`71 / 88` (`80.7%*`, `95%` Wilson CI `71.2%` to `87.6%`, `2` timeouts, `93.7%` cache hits)** after a disclosed 2nd pass on only those `7` timeouts locally on our RX 9070 XT (`-n 1`, `--override-cpus 8`). That ties OpenEvals `Q8_0` (`~32 GB`, `80.7%`) and `Ora 2.5bpw` (`80.7%`) and ties for third among all model families on OpenEvals behind only 95B+ datacenter and cloud models (see [TERMINAL-BENCH-20.md](TERMINAL-BENCH-20.md)).
- On the local RX 9070 XT `n=15` Terminal-Bench 2.0 knob ablation (`Pi`, `0 MiB` swap), uncapped `Breadchonk v4.0` (`high`, `32K` max output, no `6144` thinking cap) passed `11 / 15` (`73.3%`, `95%` Wilson CI `48.0%` to `89.1%`, `11 / 14 = 78.6%` non-timeout, `93.4%` cache hits) and solved both `compile-compcert` and `configure-git-webserver`.

Prebuilt custom `.rad` downloads: [`eumesmobernas/Muse-Glimmer-1.5-30B-Coder393-IQ4R-S-V4-Calib-Radiance`](https://huggingface.co/eumesmobernas/Muse-Glimmer-1.5-30B-Coder393-IQ4R-S-V4-Calib-Radiance) (`16.66 GiB`), [`eumesmobernas/Breadchonk-Nano-95B-v4-DownBoost-37G-Radiance`](https://huggingface.co/eumesmobernas/Breadchonk-Nano-95B-v4-DownBoost-37G-Radiance) (`37.04 GiB`), and [`eumesmobernas/Breadchonk-Nano-95B-v3-DownBoost-37G-Radiance`](https://huggingface.co/eumesmobernas/Breadchonk-Nano-95B-v3-DownBoost-37G-Radiance) (`37.04 GiB`). See [KLD-AND-KV-ANALYSIS.md](KLD-AND-KV-ANALYSIS.md) for the true-teacher KLD and PR `#1743` study, [TERMINAL-BENCH-20.md](TERMINAL-BENCH-20.md) for the 15-task Harbor `Pi` and `terminus-2` results, [patches/radiance-wave3/README.md](patches/radiance-wave3/README.md) for patches and credits, [patches/custom-quants/README.md](patches/custom-quants/README.md) to reproduce the `.rad` builds, and [README.md](README.md) for full benchmark tables and rejected experiments.
