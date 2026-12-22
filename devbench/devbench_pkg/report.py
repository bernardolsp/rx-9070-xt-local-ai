"""Interactive self-contained HTML comparison dashboard & Markdown summary generator."""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any


def load_runs(runs_root: Path, run_ids: list[str] | None = None) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    if not runs_root.exists():
        return results
    for p in sorted(runs_root.iterdir()):
        if not p.is_dir():
            continue
        if run_ids and p.name not in run_ids:
            continue
        rf = p / "result.json"
        if rf.is_file():
            try:
                data = json.loads(rf.read_text(encoding="utf-8"))
                data["_dir"] = str(p)
                results.append(data)
            except Exception:
                pass
    results.sort(key=lambda r: float((r.get("scores") or {}).get("overall") or 0.0), reverse=True)
    return results


def render_markdown_summary(runs: list[dict[str, Any]]) -> str:
    if not runs:
        return "# DevBench Results\n\nNo completed runs found.\n"
    lines = [
        "# DevBench — Local Model Interactive Workflow Leaderboard",
        "",
        "| Rank | Model | ACP | Scenario | Overall | Workflow | Func | Auto | Design | Creative | Engine | Inputs | Cache % | Decode t/s | Draft % | GPU Wh | Wall |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, r in enumerate(runs, 1):
        sc = r.get("scores") or {}
        dims = sc.get("dimensions") or {}
        fx = r.get("forensics") or {}
        inter = r.get("interaction") or {}
        cache = fx.get("mean_warm_cache_pct")
        dec = fx.get("mean_decode_tps")
        draft = fx.get("mean_draft_accept_pct")
        wh = fx.get("gpu_wh")
        ref_tag = " **[REF]**" if r.get("is_reference") else ""
        wf = sc.get("workflow_score", sc.get("overall", 0))
        lines.append(
            f"| {i} | `{r.get('model_id')}` ({r.get('thinking')}){ref_tag} | `{r.get('acp')}` | `{r.get('scenario', {}).get('id')}` "
            f"| **{sc.get('overall', 0):.1f}** "
            f"| {wf:.1f} "
            f"| {dims.get('functional', {}).get('score', 0):.1f} "
            f"| {dims.get('autonomy', {}).get('score', 0):.1f} "
            f"| {dims.get('design', {}).get('score', 0):.1f} "
            f"| {dims.get('creativity', {}).get('score', 0):.1f} "
            f"| {dims.get('engine', {}).get('score', 0):.1f} "
            f"| {inter.get('total_user_inputs', 0)} ({inter.get('recovery_nudges', 0)} fix) "
            f"| {f'{cache:.1f}%' if cache is not None else '—'} "
            f"| {f'{dec:.1f}' if dec is not None else '—'} "
            f"| {f'{draft:.1f}%' if draft is not None else '—'} "
            f"| {f'{wh:.2f}' if wh is not None else '—'} "
            f"| {r.get('total_wall_s', 0):.0f}s |"
        )
    lines.append("")
    lines.append("## Engine & Harness Anomalies")
    lines.append("")
    for r in runs:
        anoms = (r.get("forensics") or {}).get("anomalies") or []
        label = f"`{r.get('run_id')}` ({r.get('acp')} / {r.get('model_id')})"
        if anoms:
            lines.append(f"- {label}: " + "; ".join(anoms))
        else:
            lines.append(f"- {label}: Clean (0 engine/proxy anomalies)")
    lines.append("")
    return "\n".join(lines)


def _img_data_uri(path_str: str) -> str:
    if not path_str:
        return ""
    p = Path(path_str)
    if not p.is_file():
        return ""
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _sparkline_svg(values: list[float], color: str, max_val: float | None = None, width: int = 240, height: int = 56) -> str:
    if not values:
        return '<span class="muted">no data</span>'
    hi = max_val if max_val is not None else max(max(values), 1.0)
    lo = 0.0
    n = len(values)
    pts = []
    for i, v in enumerate(values):
        x = 6 + (i / max(1, n - 1)) * (width - 12) if n > 1 else width / 2
        y = height - 8 - ((v - lo) / max(hi - lo, 1e-6)) * (height - 16)
        pts.append(f"{x:.1f},{y:.1f}")
    poly = " ".join(pts)
    dots = "".join(
        f'<circle cx="{p.split(",")[0]}" cy="{p.split(",")[1]}" r="2.6" fill="{color}"/>'
        for p in pts
    )
    return (
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" class="spark">'
        f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{poly}"/>'
        f"{dots}</svg>"
    )


def render_html_dashboard(runs: list[dict[str, Any]]) -> str:
    cards_html: list[str] = []
    rows_html: list[str] = []

    for rank, r in enumerate(runs, 1):
        sc = r.get("scores") or {}
        dims = sc.get("dimensions") or {}
        fx = r.get("forensics") or {}
        inter = r.get("interaction") or {}
        probe = r.get("probe") or {}
        shots = ((probe.get("browser_report") or {}).get("screenshots") or {})
        desk_uri = _img_data_uri(shots.get("desktop", ""))
        mob_uri = _img_data_uri(shots.get("mobile", ""))

        reqs = fx.get("requests") or []
        cache_series = [float(x["cached_pct"]) for x in reqs if x.get("cached_pct") is not None]
        tps_series = [float(x["decode_tps"]) for x in reqs if x.get("decode_tps") is not None]
        draft_series = [float(x["draft_accept_pct"]) for x in reqs if x.get("draft_accept_pct") is not None]

        overall = sc.get("overall", 0.0)
        ref_pill = "<span class='pill ref'>REF</span>" if r.get("is_reference") else ""
        rows_html.append(
            f"<tr>"
            f"<td>#{rank}</td>"
            f"<td><strong>{html.escape(str(r.get('model_id')))}</strong>{ref_pill}<br><span class='muted'>{html.escape(str(r.get('thinking')))}</span></td>"
            f"<td><span class='pill'>{html.escape(str(r.get('acp')))}</span></td>"
            f"<td>{html.escape(str(r.get('scenario', {}).get('id')))}</td>"
            f"<td class='num strong'>{overall:.1f}</td>"
            f"<td class='num'>{dims.get('functional', {}).get('score', 0):.1f}</td>"
            f"<td class='num'>{dims.get('autonomy', {}).get('score', 0):.1f}</td>"
            f"<td class='num'>{dims.get('design', {}).get('score', 0):.1f}</td>"
            f"<td class='num'>{dims.get('creativity', {}).get('score', 0):.1f}</td>"
            f"<td class='num'>{dims.get('engine', {}).get('score', 0):.1f}</td>"
            f"<td class='num'>{inter.get('total_user_inputs', 0)} <span class='muted'>({inter.get('recovery_nudges', 0)} fix)</span></td>"
            f"<td class='num'>{fx.get('mean_warm_cache_pct') if fx.get('mean_warm_cache_pct') is not None else '—'}%</td>"
            f"<td class='num'>{fx.get('mean_decode_tps') or '—'}</td>"
            f"<td class='num'>{fx.get('gpu_wh') or 0:.2f} Wh</td>"
            f"<td class='num'>{r.get('total_wall_s', 0):.0f}s</td>"
            f"</tr>"
        )

        # Dimension bars
        bar_items = []
        for key, label, col in [
            ("functional", "Functional (30%)", "#38bdf8"),
            ("autonomy", "Autonomy / Inputs (20%)", "#a78bfa"),
            ("design", "Design Craft (20%)", "#34d399"),
            ("creativity", "Outside the Box (15%)", "#fbbf24"),
            ("engine", "Engine Health (15%)", "#fb7185"),
        ]:
            val = float(dims.get(key, {}).get("score", 0))
            bar_items.append(
                f"<div class='bar-row'><span>{label}</span>"
                f"<div class='bar-track'><div class='bar-fill' style='width:{val:.1f}%;background:{col}'></div></div>"
                f"<strong>{val:.1f}</strong></div>"
            )

        # Turns timeline
        turn_items = []
        for t in inter.get("turns") or []:
            turn_items.append(
                f"<div class='turn-chip'><span class='badge {html.escape(str(t.get('turn_kind')))}'>"
                f"T{t.get('turn_index')} · {html.escape(str(t.get('turn_kind')))}</span> "
                f"{t.get('duration_s', 0):.1f}s · {len(t.get('tool_calls') or [])} tools · "
                f"stop={html.escape(str(t.get('stop_reason')))}</div>"
            )

        # Creative signals
        sig_items = []
        for s in probe.get("creative_signals") or []:
            icon = "✓" if s.get("detected") else "○"
            cls = "ok" if s.get("detected") else "muted"
            sig_items.append(f"<li class='{cls}'>{icon} {html.escape(str(s.get('label')))}</li>")

        anoms = fx.get("anomalies") or []
        anom_html = (
            "<ul class='anom'>" + "".join(f"<li>⚠ {html.escape(a)}</li>" for a in anoms) + "</ul>"
            if anoms
            else "<p class='ok'>✓ Zero llama-swap / engine anomalies detected.</p>"
        )

        shot_html = ""
        if desk_uri or mob_uri:
            shot_html = "<div class='shots'>"
            if desk_uri:
                shot_html += f"<figure><img src='{desk_uri}' alt='Desktop'/><figcaption>Desktop 1440×900</figcaption></figure>"
            if mob_uri:
                shot_html += f"<figure class='mob'><img src='{mob_uri}' alt='Mobile'/><figcaption>Mobile 390×844</figcaption></figure>"
            shot_html += "</div>"

        cards_html.append(
            f"""
            <section class="run-card">
              <div class="card-head">
                <div>
                  <span class="rank">#{rank}</span>
                  <h3>{html.escape(str(r.get('model_id')))} <span class="pill">{html.escape(str(r.get('acp')))}</span>
                  <span class="pill subtle">thinking: {html.escape(str(r.get('thinking')))}</span></h3>
                  <div class="muted">{html.escape(str(r.get('run_id')))} · {html.escape(str(r.get('git', {}).get('shortstat', '')))}</div>
                </div>
                <div class="big-score">{overall:.1f}<span>/100</span></div>
              </div>
              <div class="grid2">
                <div>
                  <h4>Score Breakdown</h4>
                  {''.join(bar_items)}
                  <h4>Interaction Timeline ({inter.get('total_user_inputs', 0)} user inputs)</h4>
                  <div class="turns">{''.join(turn_items)}</div>
                  <h4>Thinking Outside the Box Signals</h4>
                  <ul class="signals">{''.join(sig_items)}</ul>
                </div>
                <div>
                  <h4>llama-swap & Engine Forensics</h4>
                  <div class="spark-grid">
                    <div><div class="muted">Prefix Cache % ({fx.get('mean_warm_cache_pct') or '—'}% warm)</div>{_sparkline_svg(cache_series, '#34d399', 100.0)}</div>
                    <div><div class="muted">Decode T/s (mean {fx.get('mean_decode_tps') or '—'})</div>{_sparkline_svg(tps_series, '#38bdf8')}</div>
                    <div><div class="muted">Draft Accept % (mean {fx.get('mean_draft_accept_pct') or '—'}%)</div>{_sparkline_svg(draft_series, '#fbbf24', 100.0)}</div>
                  </div>
                  <div class="kv-row">
                    <span>Engine Reqs: <strong>{fx.get('engine_requests_count', 0)}</strong></span>
                    <span>Peak VRAM: <strong>{fx.get('peak_vram_mib') or '—'} MiB</strong></span>
                    <span>GPU Energy: <strong>{fx.get('gpu_wh') or 0:.2f} Wh</strong></span>
                    <span>TTFT p50: <strong>{fx.get('ttft_p50_s') or '—'}s</strong></span>
                  </div>
                  {anom_html}
                </div>
              </div>
              {shot_html}
            </section>
            """
        )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>DevBench — Local Model Interactive Workflow Report</title>
<style>
  :root {{
    --bg: #0b0f17; --surface: #121826; --surface2: #1a2234; --border: #263147;
    --fg: #e6edf7; --muted: #8fa1bf; --accent: #38bdf8; --ok: #34d399; --warn: #fbbf24; --err: #fb7185;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 28px; background: var(--bg); color: var(--fg); font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif; }}
  header {{ max-width: 1320px; margin: 0 auto 24px; display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 12px; }}
  h1 {{ margin: 0; font-size: 24px; letter-spacing: -0.02em; }}
  h3 {{ margin: 0; font-size: 17px; display: inline; }}
  h4 {{ margin: 14px 0 8px; font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }}
  main {{ max-width: 1320px; margin: 0 auto; display: flex; flex-direction: column; gap: 20px; }}
  .muted {{ color: var(--muted); font-size: 12px; }}
  .ok {{ color: var(--ok); }}
  table {{ width: 100%; border-collapse: collapse; background: var(--surface); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }}
  th, td {{ padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); background: var(--surface2); }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  td.strong {{ font-weight: 700; color: var(--accent); }}
  .pill {{ display: inline-block; padding: 2px 8px; border-radius: 999px; background: #1e293b; border: 1px solid var(--border); font-size: 11px; font-weight: 600; vertical-align: middle; margin-left: 6px; }}
  .pill.subtle {{ color: var(--muted); background: transparent; }}
  .pill.ref {{ color: #fbbf24; border-color: #fbbf24; background: rgba(251, 191, 36, 0.12); }}
  .run-card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px; }}
  .card-head {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--border); padding-bottom: 12px; margin-bottom: 12px; }}
  .rank {{ font-weight: 800; color: var(--accent); margin-right: 8px; font-size: 18px; }}
  .big-score {{ font-size: 32px; font-weight: 800; color: var(--accent); font-variant-numeric: tabular-nums; }}
  .big-score span {{ font-size: 14px; color: var(--muted); font-weight: 500; }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 22px; }}
  @media (max-width: 900px) {{ .grid2 {{ grid-template-columns: 1fr; }} }}
  .bar-row {{ display: grid; grid-template-columns: 170px 1fr 44px; align-items: center; gap: 10px; margin: 6px 0; font-size: 13px; }}
  .bar-track {{ height: 8px; background: var(--surface2); border-radius: 999px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 999px; }}
  .turns {{ display: flex; flex-wrap: wrap; gap: 8px; }}
  .turn-chip {{ background: var(--surface2); border: 1px solid var(--border); padding: 4px 9px; border-radius: 8px; font-size: 12px; }}
  .badge {{ font-weight: 700; margin-right: 4px; }}
  .badge.initial {{ color: var(--accent); }}
  .badge.clarification {{ color: var(--warn); }}
  .badge.pivot {{ color: #a78bfa; }}
  .badge.recovery {{ color: var(--err); }}
  .signals {{ list-style: none; padding: 0; margin: 0; display: grid; grid-template-columns: 1fr 1fr; gap: 4px 12px; font-size: 12.5px; }}
  .spark-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-bottom: 12px; }}
  .spark {{ background: var(--surface2); border: 1px solid var(--border); border-radius: 8px; width: 100%; height: 56px; }}
  .kv-row {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 12.5px; margin-bottom: 8px; }}
  .anom {{ margin: 6px 0 0; padding-left: 16px; color: var(--warn); font-size: 12.5px; }}
  .shots {{ display: flex; gap: 14px; margin-top: 14px; padding-top: 12px; border-top: 1px solid var(--border); flex-wrap: wrap; }}
  .shots figure {{ margin: 0; flex: 3; min-width: 280px; }}
  .shots figure.mob {{ flex: 1; min-width: 140px; max-width: 210px; }}
  .shots img {{ width: 100%; border-radius: 8px; border: 1px solid var(--border); display: block; }}
  .shots figcaption {{ margin-top: 4px; font-size: 11px; color: var(--muted); }}
</style>
</head>
<body>
  <header>
    <div>
      <h1>DevBench · Interactive Local Model Workflow Benchmark</h1>
      <div class="muted">Multi-ACP (omp, opencode, custom) · Adaptive DevSim · Live llama-swap & Engine Forensics</div>
    </div>
    <div class="muted">{len(runs)} run(s) compared</div>
  </header>
  <main>
    <table>
      <thead>
        <tr>
          <th>#</th><th>Model</th><th>ACP</th><th>Scenario</th>
          <th class="num">Overall</th><th class="num">Func</th><th class="num">Auto</th>
          <th class="num">Design</th><th class="num">Creative</th><th class="num">Engine</th>
          <th class="num">Inputs</th><th class="num">Cache</th><th class="num">Decode</th>
          <th class="num">Energy</th><th class="num">Wall</th>
        </tr>
      </thead>
      <tbody>{''.join(rows_html)}</tbody>
    </table>
    {''.join(cards_html)}
  </main>
</body>
</html>
"""


def write_reports(runs_root: Path, run_ids: list[str] | None = None) -> tuple[Path, Path]:
    runs = load_runs(runs_root, run_ids)
    runs_root.mkdir(parents=True, exist_ok=True)
    md_path = runs_root / "summary.md"
    html_path = runs_root / "report.html"
    md_path.write_text(render_markdown_summary(runs), encoding="utf-8")
    html_path.write_text(render_html_dashboard(runs), encoding="utf-8")
    return html_path, md_path
