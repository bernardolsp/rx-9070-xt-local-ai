# Coding + Infra/SRE Benchmark (`infra-code-v1`, 21 December 2026)

A deterministic, objectively graded 10-task (100-check) benchmark covering both software engineering and DevOps/SRE infrastructure, executed head-to-head across our three flagship local setups on one **16 GB Radeon RX 9070 XT (`gfx1201`) + Ryzen 5 7600X + 32 GB DDR5-6000** (`temperature=0`):

- **Coding (50 checks, executed live in isolated Python / in-memory SQLite):**
  1. `py_ratelimiter` — fractional monotonic token-bucket rate limiter with backward-clock skew safety and non-consuming `retry_after` (10 checks)
  2. `py_dag_waves` — critical-path-first topological DAG wave scheduler with cycle & unknown-node validation (10 checks)
  3. `py_unified_patch` — strict multi-hunk unified diff applicator with line-offset shifts and `\ No newline at end of file` handling (10 checks)
  4. `py_sre_triage` — mixed JSON + `key=value` out-of-order log parser with nearest-rank p95 latency and inclusive sliding-window 5xx alert detection (10 checks)
  5. `sql_billing_audit` — 3 SQLite CTE/window queries executed live against an in-memory schema (snapshot MRR date boundaries, monthly churn, idempotency-key deduplication with tie-breaking; 10 checks)
- **Infra / DevOps / SRE (50 checks, parsed with PyYAML / INI parser and structurally verified):**
  6. `k8s_hardening` — 5-document Kubernetes YAML (`Deployment`, `Service`, `PDB`, `HPA`, `NetworkPolicy`) fixing selector/port mismatches, container `securityContext`, `/tmp` `emptyDir`, HPA resource requests/limits, drain-safe PDB, and CoreDNS UDP+TCP 53 egress (10 checks)
  7. `terraform_audit` — OpenTofu/Terraform AWS VPC + Prod RDS + IAM + SG audit & fixed HCL (`sensitive`, `for_each`, private SSH CIDR + `create_before_destroy`, RDS deletion protection/encryption/final snapshot, least-privilege S3 ARN; 10 checks)
  8. `systemd_gpu_unit` — Linux `systemd` GPU daemon unit (`After=network-online.target`, absolute `ExecStart`, non-root user with `render`/`video` groups, `Restart=on-failure` + `StartLimit*`, `TimeoutStopSec>=30`, `LimitMEMLOCK=infinity`, `ProtectSystem=strict` + `ReadWritePaths`, `NoNewPrivileges`, `PrivateTmp`, `IPAddressAllow`; 10 checks)
  9. `promql_alerting` — 4 production PromQL queries (5xx zero-guard error ratio, `histogram_quantile` p99, `predict_linear` 4h disk exhaustion excluding `tmpfs|overlay`, dual-window `5m` + `1h` 99.9% SLO burn-rate alert) + Alertmanager YAML `inhibit_rules` (10 checks)
  10. `docker_nginx_sse` — multi-stage pinned non-root `Dockerfile` with cache-friendly dependency ordering + `HEALTHCHECK`, and unbuffered SSE streaming `nginx.conf` with `limit_req_zone`, HTTP/1.1 keepalive, `proxy_read_timeout >= 300s`, `X-Forwarded-For`, and `client_max_body_size` (10 checks)

The reference oracle passes **100/100** checks offline and all 10 graders reject invalid outputs.

## Full 9-arm comparison (reasoning effort × output cap)

| Arm | Model & Engine | Effort / Cap | Total | Coding | Infra | Perfect | Wall s | Tokens | Wall t/s | Decode t/s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`nemochonk-low-16k`** | [NemoChonk 95B EXL3 `SC2.60bpw`](nemochonk-nano-95b/exllamav3-rdna4.md) (ExLlamaV3 `fast`) | `low` / `16K` | **100/100** | **50/50** | **50/50** | **10/10** | 241.7 | 28,532 | 118.0 | **127.9** |
| **`glimmer-high`** | [Glimmer 1.5 30B IQ4R Turbo](muse-glimmer-1.5-30b/radiance-iq4r.md) (Radiance) | `high` / `16K` | **100/100** | **50/50** | **50/50** | **10/10** | 250.6 | 44,524 | 177.7 | 181.3 |
| **`glimmer-uncensored-low`** | [Glimmer 1.5 30B Uncensored IQ4R Turbo](muse-glimmer-1.5-30b/radiance-iq4r.md) | `low` / `4K` | **99/100** | **50/50** | 49/50 | 9/10 | **43.6** | **8,867** | 203.2 | **229.7** |
| **`glimmer-low`** | [Glimmer 1.5 30B IQ4R Turbo](muse-glimmer-1.5-30b/radiance-iq4r.md) (Radiance) | `low` / `4K` | **99/100** | **50/50** | 49/50 | 9/10 | **49.0** | 9,466 | 193.2 | 215.8 |
| **`qwen4-low-16k`** | [Qwen4-35B-A3B IQ4R-V4](qwen4-35b-a3b/radiance-iq4r-v4.md) (Radiance) | `low` / `16K` | **99/100** | **50/50** | 49/50 | 9/10 | 96.3 | 22,581 | 234.5 | **254.3** |
| `nemochonk-high` | NemoChonk 95B EXL3 `SC2.60bpw` (ExLlamaV3 `fast`) | `high` / `16K` | 90/100 | 40/50 | **50/50** | 9/10 | 388.9 | 48,669 | 125.1 | 127.8 |
| `qwen4-low` | Qwen4-35B-A3B IQ4R-V4 (Radiance) | `low` / `4K` | 89/100 | 40/50 | 49/50 | 8/10 | 61.7 | 15,228 | 246.8 | 253.7 |
| `nemochonk-low` | NemoChonk 95B EXL3 `SC2.60bpw` (ExLlamaV3 `fast`) | `low` / `4K` | 80/100 | 30/50 | **50/50** | 8/10 | 174.1 | 18,951 | 108.9 | 122.1 |
| `qwen4-high` | Qwen4-35B-A3B IQ4R-V4 (Radiance) | `high` / `16K` | 78/100 | 30/50 | 48/50 | 6/10 | 155.4 | 37,899 | 243.9 | 246.2 |

## Findings

1. **Fastest interactive workhorse (`low`, 4K cap):** **Glimmer 1.5 IQ4R Turbo** (stock `99/100` in `49.0 s`; Uncensored `99/100` in **`43.6 s`** at `229.7 decode t/s`, peaking at `404 t/s` on Kubernetes YAML) finished **2.0–2.2× faster** than unclipped Qwen4 (`96.3 s`) while generating **2.4–2.5× fewer tokens** (`8.9K–9.5K` vs `22.6K`). Both `low` arms missed only one check (`iam_least_privilege` in `terraform_audit`), which `glimmer-high` solved for `100/100`.
2. **Infra / SRE leader (`100/100`):** **NemoChonk-Nano-95B EXL3 (`low` + `16K` cap)** reached **`100/100` (`10/10` perfect) in `241.7 s` at `127.9 decode t/s`** — faster than `glimmer-high` (`250.6 s`, `100/100`) — and scored **`50/50` Infra across all three arms** (`low/4K`, `low/16K`, `high/16K`), the only model to ace all five infrastructure tasks at `low` effort.
3. **Output cap vs reasoning effort cliff (critical configuration rule):**
   - Increasing only `max_tokens` (`4096 → 16384`) while keeping `effort="low"` lifted Qwen4 from `89 → 99/100` and NemoChonk from `80 → 100/100`, eliminating every `finish=length` truncation on `py_unified_patch` and `py_sre_triage`.
   - Raising `effort` to `"high"` **regressed both Qwen4 (`99 → 78`) and NemoChonk (`100 → 90`)** by overthinking past `16,384` tokens on `py_unified_patch` (Qwen4 also introduced a runtime error in `py_sre_triage` and mentioned `0.0.0.0/0` in a comment in `terraform_audit`). Only Glimmer 1.5 scaled cleanly from `low` (`99/100`) to `high` (`100/100`).

## Native thinking-budget & provider-sampling follow-up (16K cap)

We tested native engine thinking budgets (Radiance `thinking_token_budget` with PR `#1532` on Glimmer Turbo; TabbyAPI `reasoning_budget_tokens` + `reasoning_budget_message` on NemoChonk EXL3), Glimmer's `medium` effort (`strength=32`), and official provider sampling (`T=1.0`) vs greedy controls:

| Arm | Model | Sampling | Effort / Budget | Total | Coding | Infra | Wall s | Tokens | Decode t/s |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| **`glimmer-medium-t0`** | **Glimmer 1.5 Turbo** | `T=0` | **`medium` (`32`), none** | **100/100** | **50/50** | **50/50** | **83.9** | **16,293** | **206.6** |
| **`glimmer-medium-provider`** | **Glimmer 1.5 Turbo** | Meta `T=1.0, p=.95, k=64` | `medium` (`32`), none | **99/100** | **50/50** | 49/50 | 102.8 | 17,494 | 179.0 |
| **`glimmer-high-b2560`** | **Glimmer 1.5 Turbo** | `T=0` | `high` (`256`), `budget=2560` | **100/100** | **50/50** | **50/50** | 142.9 | 28,749 | 208.5 |
| **`nemochonk-high-b6k`** | **NemoChonk 95B EXL3** | `T=0` | `high`, `budget=6144` + wrap-up | **100/100** | **50/50** | **50/50** | 309.2 | 36,848 | **126.9** |
| **`nemochonk-high-provider-b8k`** | **NemoChonk 95B EXL3** | Mistral `T=1.0, p=1, min_p=.005` | `high`, `budget=8192` + wrap-up | **99/100** | **50/50** | 49/50 | 379.1 | 44,757 | 118.9 |
| **`nemochonk-low-provider`** | **NemoChonk 95B EXL3** | Mistral `T=1.0, p=1, min_p=.005` | `low`, none | **99/100** | **50/50** | 49/50 | 246.6 | 28,995 | 121.5 |
| `qwen4-high-b4k` | Qwen4-35B-A3B Radiance | `T=0` | `high`, `budget=4096` | 78/100 | 30/50 | 48/50 | 112.9 | 26,889 | 254.6 |
| `qwen4-high-b10k` | Qwen4-35B-A3B Radiance | `T=0` | `high`, `budget=10240` | 78/100 | 30/50 | 48/50 | 131.9 | 33,438 | 256.3 |
| `qwen4-high-provider-b10k` | Qwen4-35B-A3B Radiance | Qwen `T=1.0, p=.95, k=20` | `high`, `budget=10240` | 68/100 | 20/50 | 48/50 | 156.2 | 34,718 | 224.4 |

### Takeaways
1. **Choosing the right effort beats hard-capping:** Glimmer `medium` (`strength=32`, no hard cap) hit **`100/100` in `83.9 s`** — `3.0×` faster than unbounded `high` (`250.6 s`) and `1.7×` faster than PR `#1532` budget-capped `high` (`142.9 s`, `100/100`).
2. **Soft wrap-up + hard close rescues `nemochonk-high`:** TabbyAPI's `reasoning_budget_tokens=6144` + `reasoning_budget_message` lifted `nemochonk-high` from `90/100` (`388.9 s`) to **`100/100` (`309.2 s`, `-20.5%` wall time)**, and `99/100` under official Mistral sampling (`budget=8192`). Uncapped `low` + `16K` cap (`241.7–246.6 s`, `99–100/100`) stays fastest overall.
3. **Abrupt hard caps do not fix Qwen4 `high` on Radiance 2.11.0:** native `thinking_token_budget` trimmed tokens (`-27%` at 4K) without recovering accuracy (`78/100`, `68/100` sampled); use `low` + `16K` (`99/100` in `96.3 s`) or apply PR `#1578` (`RADIANCE_QSA_PAIR=0`).
