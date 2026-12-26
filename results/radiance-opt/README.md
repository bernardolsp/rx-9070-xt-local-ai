# Radiance v2.13.0 Wave 3 and Phase 3 measurement receipts

This directory contains all 22 privacy-scrubbed JSON and JSONL measurement receipts referenced by [KLD-AND-KV-ANALYSIS.md](../../KLD-AND-KV-ANALYSIS.md) and [patches/radiance-wave3/README.md](../../patches/radiance-wave3/README.md).

## KLD and PR #1743 sure-position overturn receipts (vs `bf16` KV)

- [`kld-glimmer-i8-vs-bf16.json`](kld-glimmer-i8-vs-bf16.json)
- [`kld-glimmer-i6r-f16-vs-bf16.json`](kld-glimmer-i6r-f16-vs-bf16.json)
- [`kld-glimmer-i6r-fp8-vs-bf16.json`](kld-glimmer-i6r-fp8-vs-bf16.json)
- [`kld-glimmer-i4r-f16-vs-bf16.json`](kld-glimmer-i4r-f16-vs-bf16.json)
- [`kld-glimmer-i4r-fp8-vs-bf16.json`](kld-glimmer-i4r-fp8-vs-bf16.json)
- [`kld-nemo-fp8-vs-bf16.json`](kld-nemo-fp8-vs-bf16.json)
- [`kld-nemo-i6r-vs-bf16.json`](kld-nemo-i6r-vs-bf16.json)
- [`kld-nemo-i4r-vs-bf16.json`](kld-nemo-i4r-vs-bf16.json)

## General chat, coding, prefill, and Fieldpost receipts

- [`chat-glimmer-i6r.json`](chat-glimmer-i6r.json) (`120/120`, `41.5%` DFlash-2 acceptance)
- [`chat-glimmer-i4r.json`](chat-glimmer-i4r.json) (`116/120`, `41.0%` DFlash-2 acceptance)
- [`chat-nemo-fp8.json`](chat-nemo-fp8.json) (`120/120`, `58.0%` MTP-3 acceptance)
- [`chat-nemo-i6r.json`](chat-nemo-i6r.json) (`120/120`, `59.3%` MTP-3 acceptance)
- [`glimmer_w3_i6r_infracode.json`](glimmer_w3_i6r_infracode.json) (`100/100`, `67.0 s`, `229.7` avg / `393.9` peak t/s)
- [`infra-glimmer-i4r-16k.json`](infra-glimmer-i4r-16k.json) (`91/100`, `80.6 s`, `218.0` avg / `352.3` peak t/s)
- [`infra-nemo-i6r-16k.json`](infra-nemo-i6r-16k.json) (`99/100`, `50/50` code, `115.2` avg / `132.3` peak t/s)
- [`glimmer_w3_mall0.json`](glimmer_w3_mall0.json) (`2,125.4 t/s` 120K cold prefill)
- [`glimmer_w3_full.json`](glimmer_w3_full.json) (`1,974.5 t/s` 120K cold prefill with `MALL=1`, `+220 MiB` VRAM freed)
- [`fieldpost-glimmer-i6r-350k.agent.jsonl`](fieldpost-glimmer-i6r-350k.agent.jsonl) (`3/3` PASS at `350K`, `1,474.5 t/s` prefill)
- [`glimmer_w3_quest21_fieldpost.agent.jsonl`](glimmer_w3_quest21_fieldpost.agent.jsonl) (Quest V2.1 GTT `350K` / `500K` / `730K`, `132.1 t/s` at `730K`)
- [`fieldpost-nemo-i6r-512k.agent.jsonl`](fieldpost-nemo-i6r-512k.agent.jsonl) (`3/3` PASS at `350K` and `500K`, `4,025.9` / `3,585.4 t/s` prefill, `69.9` / `66.9 t/s` decode)
- [`nemo_w3_xp0.json`](nemo_w3_xp0.json) and [`nemo_w3_xp1.json`](nemo_w3_xp1.json) (rejected `p2-nemo-xp` A/B proving `-33%` slowdown despite bit-exact parity)
