# NemoChonk Nano 95B: Maya-S IQ2_M (staged HIP)

- An 8 MiB pinned staging buffer brought model readiness down to about 21 s after two unpatched starts stalled past 150 s.
- At 65,536 tokens, all 14,336 expert slots fit in VRAM and RAM with at least 4,966 MiB RAM free.
- Short repo repairs (`maya-stage65-r2`, high effort, drafting off): 2/2 passed in 120.66 s (51.7 decode tokens/s, 46.1 agent tokens/s, 5.84 Wh).
- Short screens (`openbot-eval/SPEED.md`): 5/5 passed at 8K plain (57.49 decode tokens/s), 8K MTP (54.65 decode tokens/s), and 65K plain (51.93 decode tokens/s).
