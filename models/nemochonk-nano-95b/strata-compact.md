# NemoChonk Nano 95B: Strata Compact HIP

- Openbot (`nemo-long`, 307K, 20 GiB expert RAM): stopped at 13.6 wall tokens/s with no score. Reading prompts alone took 247.6 s for 5,828 outputs, capping even instant decoding at 23.5 tokens/s.
- Short repo repairs (20 GiB expert RAM, Mistral sampling, 2/2 passed):
  - `nemo-low-1` (65K, low effort): 134.28 s, 45.0 decode tokens/s, 6.30 Wh.
  - `nemo-high-2` (65K, high effort): 183.16 s, 46.7 decode tokens/s, 9.69 Wh.
  - `nemo-long-high-1` (307K, high effort): 420.17 s, 33.4 decode tokens/s, 15.69 Wh.
- Fixed 8K benchmark (`ncx-compact`): 456.3 PP4096 / 48.95 TG128, 80.4% GPU expert hit rate. Greedy DMTP-5 (`ncx-mtp`) lifted decode from 39.6 to 60.2 tokens/s (greedy-only).
- Strata v0.2.36 trial (20 Dec): 8K prefill rose (`513 → 1,248 t/s`), but 307K decode fell (`37.4 → 23.4 t/s`) and both default and `NCX_CPU_EXPERTS=6` (`66.9 t/s` at 307K) regressed on 65K repository repairs (no tool calls under CPU6). Keep v0.2.35 active.
- Short runs ended with a HIP `SharedSignalPool` warning. See [STRATA-NEMO.md](../../STRATA-NEMO.md).
