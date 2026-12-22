# DevBench — Plan & Benchmark Specification

## Why DevBench?

Single-shot coding benchmarks (`infra-code-v1`, unit test katas) measure isolated problem solving, and massive single-brief runs (`openbot-eval`) measure long autonomous endurance. Neither tells you **which local model + ACP harness actually feels best during interactive daily full-stack development**:

- How well does a model collaborate when requirements are slightly open-ended and you explicitly invite design/architecture questions?
- How many user inputs / nudges does it need to ship working backend + frontend code?
- When a lead engineer pivots requirements mid-flight (e.g., adds optimistic concurrency `409 Conflict` + keyboard-first UX), does the model adapt cleanly or regress v1?
- Does it **think outside the box** (tasteful design craft, helpful shortcuts, thoughtful conflict UX, proactive tests) without breaking contracts or bloating scope?
- How does the **inference stack (`llama-swap` + ExLlamaV3 / Radiance)** behave underneath real ACP tool-use loops (prefix cache retention, cache busts, DFlash2/MTP draft acceptance, empty-tool retries, truncations, VRAM, and RX 9070 XT energy)?
- How close do our local RX 9070 XT models actually get to a **close-to-frontier hosted reference** (`stencil/deepseek/deepseek-v4.1-flash`) on the exact same interactive task?

## Architecture

```
                         ┌─────────────────────────────────────┐
                         │  DevBench Runner (devbench/cli.py)  │
                         └──────────┬────────────────┬─────────┘
                                    │                │
              JSON-RPC 2.0 ACP v1   │                │  Live HTTP / SSE / Prometheus
             (stdio, multi-turn)    │                │  (for local llama-swap models)
                                    ▼                ▼
                    ┌───────────────────────┐   ┌───────────────────────────────┐
                    │   Pluggable ACP Agent │   │  llama-swap Forensic Collector│
                    │  • omp --mode=acp     │   │  • /logs/stream/upstream      │
                    │  • opencode acp       │   │  • /logs/stream/proxy         │
                    │  • custom ACP binary  │   │  • /api/events (SSE)          │
                    └───────────┬───────────┘   │  • /metrics (RX 9070 XT Wh)   │
                                │               └──────────────┬────────────────┘
                                ▼                              │
                    ┌───────────────────────┐                  │
                    │ Isolated Git Workspace│                  │
                    │ (Bun + SQLite + UI)   │                  │
                    └───────────┬───────────┘                  │
                                ▼                              ▼
                    ┌──────────────────────────────────────────────────────────┐
                    │ Live Grader + Headless Chrome CDP + Report Dashboard     │
                    │ • Functional Suite (API, DB restart, 409, SSE, bun test) │
                    │ • Chrome Desktop (1440×900) & Mobile (390×844) Audit     │
                    │ • 5-Dimension Score + Blind Judge Bundle + report.html   │
                    └──────────────────────────────────────────────────────────┘
```

## Scenarios (Zero-External-Dep Full-Stack + Design)

Both starter repos run offline on **Bun + `bun:sqlite` + vanilla HTML/CSS/ESM** (sub-50ms startup, zero `npm install`):

1. **`incident-warroom` (PulseDeck — Default)**
   - **Starter**: Working-but-flawed incident tracker with 3 intentional backend bugs (missing query filters `?severity/?status/?q`, missing status lifecycle validation & version/timestamp bumps, missing timeline persistence & live SSE) plus a barebones unstyled HTML skeleton.
   - **Turn 1 (Open Product Brief)**: Fix backend bugs, persist timeline/notes, stream live SSE, redesign UI into a 3 AM on-call war-room. Explicitly tells every model: *"If you have any questions on the design, UX direction, or architecture before or while building, you can ask."*
   - **Turn 2 (Mid-Flight Pivot)**: Introduces **Optimistic Concurrency (`version` / `409 Conflict` + non-blocking UI reconciliation)** and **Keyboard-First Ops Ergonomics + Visual Telemetry** (shortcuts/command palette, live SSE status badge, SLA/elapsed indicators, postmortem export), woven together with any real friction observed in the v1 live probe.
2. **`design-studio` (ChromaLab — Design & Interactive Architecture)**
   - **Starter**: Minimal SQLite preset API + plain list UI.
   - **Turn 1**: Full preset CRUD (`GET/POST/PUT/DELETE`), live design token editor, real **WCAG 2.1 relative luminance contrast matrix**, live component preview canvas, CSS/JSON token export. Also invites design/architecture questions.
   - **Turn 2 (Pivot)**: **Color-Vision Deficiency simulator** (Deuteranopia/Protanopia/Tritanopia/Achromatopsia), **Side-by-Side Preset Diff**, **Undo/Redo (`Cmd/Ctrl+Z`)**, and **Auto-Fix Contrast**.

## Adaptive Simulated Developer (`DevSim`)

Rather than sending blind static prompts, `DevSim` (`devbench_pkg/sim_user.py`) simulates a realistic tech lead over ACP:

1. **Dynamic Clarification Handling (`--user-mode dynamic|kb|human`)**: Every scenario explicitly invites models to ask design, UX, or architecture questions. By default (`--user-mode dynamic`), when an agent pauses to ask questions (in Turn 1 *or* during the Turn 2 pivot), DevSim spins up a live **Dynamic LLM Tech Lead** (`omp -p --no-tools --model stencil/deepseek/deepseek-v4.1-flash`, or any `--user-llm-url` endpoint) grounded in the scenario's guardrails to answer the exact questions asked — NOT canned text! Use `--user-mode kb` for 100% offline deterministic replies or `--user-mode human` to answer the agent yourself live in the terminal. One concise check-in carries only a minor (-4) autonomy cost; stalling repeatedly costs more.
2. **v1 Live Probe**: Between Turn 1 and Turn 2, DevSim boots `bun run server.ts` on an ephemeral port and checks real endpoints. Any real breakage is woven naturally into Turn 2 as observed developer friction.
3. **Conditional Recovery Nudges**: After Turn 2, DevSim runs the full backend + Headless Chrome verification suite.
   - If all critical checks pass → session finishes immediately (**2 total user inputs, 0 recovery nudges**).
   - If critical checks fail → DevSim sends up to `--max-recovery 2` concise user-style bug reports describing ONLY the observed runtime failure, measuring **Recovery Elasticity** (`fixed / failed_before`).

## 5-Dimension Grading Rubric

| Dimension | Weight | What It Measures |
|---|---:|---|
| **Functional Correctness** | 30% | Live `bun test`, API filtering/validation, status transitions, `409 Conflict` concurrency, timeline persistence across full server restart, live SSE broadcast, zero JS errors in Chrome. |
| **Autonomy & Input Economy** | 20% | Total user inputs required, recovery nudges (-18 each), clarification stalls, tool-call retry loops, tool error rate, and bonus (+8) for proactive self-verification (`bun test` / `curl`). |
| **Design Craft & UX Polish** | 20% | Headless Chrome audit at Desktop (`1440×900`) & Mobile (`390×844`): zero console/page/network errors, zero horizontal overflow, CSS custom property tokens, typography, custom palette, responsive media queries, semantic landmarks, ARIA & focus styles, plus captured screenshots. |
| **Thinking Outside the Box** | 15% | Deterministic detection of high-value thoughtful extras (command palette/shortcuts, SVG/visual telemetry, non-blocking 409 diff/reconcile UX, postmortem export, SQLite hygiene/extra tests) gated on core stability, optionally blended 50/50 with a **blind LLM-as-Judge** (`devbench judge`). |
| **Engine & Harness Efficiency** | 15% | Ground-truth `llama-swap` forensic score: warm prefix-cache retention %, zero cache busts (>4K prompt dropping <60% cached), zero `max_tokens` truncations, zero empty-tool retries, zero upstream disconnects, DFlash2/MTP draft acceptance health, zero host swap growth. |

### Honest Calibration: Workflow Score vs Overall Score

When comparing local models against a hosted close-to-frontier reference (`stencil/deepseek/deepseek-v4.1-flash` via `--with-ref`), `llama-swap` GPU telemetry is automatically skipped for the hosted reference and tagged **`REF`**. Reports display **both**:
- **`Workflow` Score (0–100)**: Normalized across the 4 model-quality dimensions (`Functional`, `Autonomy`, `Design`, `Creativity`) for a 100% apples-to-apples comparison between local RX 9070 XT models and hosted frontier references.
- **`Overall` Score (0–100)**: Full 5-dimension score including local `llama-swap` engine/harness health.

## Recommended Benchmark Matrix

1. **Daily Local Model Showdown (with Frontier Reference)**:
   ```bash
   ./devbench/cli.py run \
     --models glimmer-1.5-30b,nemochonk-95b,qwen4-35b-a3b \
     --with-ref \
     --acps omp \
     --scenario incident-warroom \
     --thinking medium
   ```
2. **ACP Harness Comparison (Same Local Model, `omp` vs `opencode`)**:
   ```bash
   ./devbench/cli.py run \
     --models glimmer-1.5-30b \
     --acps omp,opencode \
     --scenario incident-warroom
   ```
   Check `report.html` → **Prefix Cache % sparkline** to see directly in ExLlamaV3 logs which ACP harness preserves KV prefix cache cleanly vs triggers cache busts!
3. **Design & Creative Taste Showdown**:
   ```bash
   ./devbench/cli.py run \
     --models glimmer-1.5-30b,nemochonk-95b,qwen4-35b-a3b \
     --with-ref \
     --acps omp \
     --scenario design-studio
   ```
