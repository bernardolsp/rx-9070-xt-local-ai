# Quick reference for one 16 GB Radeon RX 9070 XT

Hardware: AMD Radeon RX 9070 XT 16 GB (`gfx1201`), Ryzen 5 7600X (6C/12T), 32 GB DDR5-6000 RAM, Ubuntu 26.04.1 (Linux HIP). One model runs at a time behind `llama-swap v286` with zero swap growth.

## Active model lineup (unified Radiance v2.13.0)

| Role | Model and quant | Context (vision / text-only) | Slots | Decode (code / prose) | Prefill | Scores (`infra` / `v1` / `v2`) |
|---|---|---|---:|---|---|---|
| Daily coding | Muse Glimmer 1.5 30B (`Coder393 Calib` `i8` head, `i6r` KV) | 512K / 590K | 3 | 185 to 221 / 98.4 t/s (379 peak; 263 3-slot) | 969 t/s | 100 / 100 / 100 |
| Long sessions | Muse Glimmer 1.5 30B (`Coder393 Calib`, `i4r` KV) | 768K / 890K | 3 | 168 to 271 / 92.2 t/s (286 3-slot) | 969 t/s | 100 / 100 / 100 |
| Heavy 95B coding | NemoChonk-Nano 95B (`Breadchonk v3.0 37G`, `FP8` KV) | text-only 320K (`IQ2R-XL` 320K w/ vision) | 1 | 115 to 131 / 98.3 t/s | 4,964 t/s | 100 / 100 / 100 |
| Fast cold prefill | Qwen4-35B-A3B (`StillDeadcode 1215`, `INT8` KV) | 307K | 3 | 272 to 283 / 172 to 207 t/s | 8,435 t/s | 87 (`T=1.0`) / not run / not run |
| 95B fallback | NemoChonk-Nano 95B (`SC2.60bpw` on ExLlamaV3 RDNA4) | 256K | 2 (128K) | 107 to 128 / 106.6 t/s | 2,321 t/s | 100 / Feature eval 76.5 |

## Verified reasoning settings

- Muse Glimmer 1.5 30B (`Coder393 Calib`): use `reasoning_effort: medium` (100/100 on `infra-code-v1` in 86 s with 18.4% fewer tokens, 100/100 on `deep-eng-v1`, 100/100 on `deep-eng-v2`). Avoid unbounded `high`, because it takes 3 times longer for the same score.
- NemoChonk-Nano 95B (`Breadchonk 37G` on Radiance): use `reasoning_effort: low` with `thinking-token-budget: 6144`, `mm-max-patches: 0` (text-only on 32 GB RAM), and `reasoning-effort-map: medium=low,minimal=low,xhigh=max`. Do not remove `thinking-token-budget: 6144`, because unbounded thinking caused a loop on a unified-diff task.
- Qwen4-35B-A3B: `low`, `medium`, and `high` all work cleanly on Radiance `v2.13.0` (`#1573` fixed the `high` loop).

## Key limits to know before you deploy

1. Glimmer exact multi-needle recall holds at 100% up to 350K tokens and drops past 400K to 500K tokens on repetitive text because its 13 global layers use no positional encoding (`NoPE`).
2. Keep `RADIANCE_CPU_TAIL=0` on 6-core CPUs when running 2-bit NemoChonk experts, because GPU PCIe streaming ran 14% faster in local tests.
3. Set `ROCR_VISIBLE_DEVICES=0` so ROCm ignores the Ryzen integrated GPU, and build Radiance with `-DRAD_WITH_FFMPEG=ON` if you want RAM-resident vision (`vision-tower-placement: ram`).

Prebuilt custom `.rad` downloads: [`eumesmobernas/Muse-Glimmer-1.5-30B-Coder393-IQ4R-S-V4-Calib-Radiance`](https://huggingface.co/eumesmobernas/Muse-Glimmer-1.5-30B-Coder393-IQ4R-S-V4-Calib-Radiance) (`16.66 GiB`) and [`eumesmobernas/Breadchonk-Nano-95B-v3-DownBoost-37G-Radiance`](https://huggingface.co/eumesmobernas/Breadchonk-Nano-95B-v3-DownBoost-37G-Radiance) (`37.04 GiB`). See [patches/README.md](patches/README.md) for kernel patches, [patches/custom-quants/README.md](patches/custom-quants/README.md) to reproduce both builds, and [README.md](README.md) for full benchmark tables and rejected experiments.
