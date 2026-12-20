# NemoChonk Nano 95B: Strata Compact HIP

- Openbot (`nemo-long`, 307K, 20 GiB expert RAM): stopped at 13.6 wall tokens/s with no score. Reading prompts alone took 247.6 s for 5,828 outputs, capping even instant decoding at 23.5 tokens/s.
- Short repo repairs (20 GiB expert RAM, Mistral sampling, 2/2 passed):
  - `nemo-low-1` (65K, low effort): 134.28 s, 45.0 decode tokens/s, 6.30 Wh.
  - `nemo-high-2` (65K, high effort): 183.16 s, 46.7 decode tokens/s, 9.69 Wh.
  - `nemo-long-high-1` (307K, high effort): 420.17 s, 33.4 decode tokens/s, 15.69 Wh.
- Fixed 8K benchmark (`ncx-compact`): 456.3 PP4096 / 48.95 TG128, 80.4% GPU expert hit rate. Greedy DMTP-5 (`ncx-mtp`) lifted decode from 39.6 to 60.2 tokens/s (greedy-only).
- Short runs ended with a HIP `SharedSignalPool` warning. See [STRATA-NEMO.md](../../STRATA-NEMO.md).
