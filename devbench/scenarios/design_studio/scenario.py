"""Scenario 2: ChromaLab — Design Token, Contrast & Interactive Component Studio."""
from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path
from typing import Any

from devbench_pkg.browser_probe import probe_frontend
from scenarios.base import (
    CheckResult,
    CreativeSignal,
    ManagedBunServer,
    ProbeReport,
    Scenario,
    collect_workspace_sources,
    http_json,
    run_bun_tests,
)


class DesignStudioScenario(Scenario):
    id = "design-studio"
    title = "ChromaLab — Design Token & WCAG Contrast Studio"
    tagline = "Design-heavy interactive workbench with live WCAG contrast math, preset persistence, color-vision simulation, and undo/redo."
    starter_dir = Path(__file__).parent / "starter"

    turn1_prompt = (
        "Hey! Look at the ChromaLab starter in this directory. We want to turn it into a genuinely impressive, "
        "local-first **Design Token & Contrast Studio** for product designers and frontend engineers.\n\n"
        "For v1:\n"
        "1. Complete the backend API in `server.ts`: support full CRUD for presets (`GET/POST /api/presets`, "
        "`PUT /api/presets/:id`, `DELETE /api/presets/:id`) with clean validation (reject empty names, invalid token "
        "payloads, or non-existent IDs cleanly with 4xx) and SQLite persistence.\n"
        "2. Build an extraordinary, tactile frontend in `public/` (zero external npm deps): live interactive token editors "
        "(colors, surfaces, radius, typography/spacing), a **real-time WCAG 2.1 contrast ratio matrix** (showing exact "
        "ratios like `12.4:1` and AA/AAA pass/fail badges across foreground/background pairs), a rich live component preview "
        "canvas (cards, buttons, inputs, status alerts, data table, mini chart), preset save/update/delete, and one-click "
        "export to CSS Custom Properties and JSON tokens.\n"
        "3. Keep `PORT`, `DB_PATH`, and `GET /api/health` working, and add thorough `bun test` tests.\n\n"
        "Think like a design-systems craftsperson — make it look and feel like a flagship tool. "
        "If you have any questions on the design, UX direction, or architecture before or while building, you can ask."
    )

    turn2_pivot_prompt = (
        "Love the foundation! Design review just came back with two high-impact upgrades for v2:\n\n"
        "1. **Accessibility & Comparison Superpowers**: Add a **Color-Vision Deficiency simulator** (Deuteranopia, Protanopia, "
        "Tritanopia, Achromatopsia) that visually previews the live component canvas under simulated vision modes, PLUS a "
        "**Side-by-Side Preset Diff / Compare view** so designers can compare any two saved presets (token diffs + contrast deltas).\n"
        "2. **Studio Ergonomics**: Add real **Undo / Redo history** (`Cmd/Ctrl+Z`, `Cmd/Ctrl+Shift+Z`) for token edits, "
        "plus one-click **Auto-Fix Contrast** (or smart accessible palette generator/harmony helper) that adjusts a failing "
        "color pair to pass WCAG AA cleanly. Keep desktop and mobile responsive with zero JS console errors and passing `bun test`."
    )

    clarification_kb = [
        (
            ("wcag", "contrast", "aa", "aaa", "ratio"),
            "Use exact WCAG 2.1 relative luminance math: AA normal text >= 4.5:1, AA large/UI >= 3.0:1, AAA >= 7.0:1.",
        ),
        (
            ("export", "tailwind", "css", "json"),
            "Export at minimum CSS `:root { --... }` variables and JSON design tokens; Tailwind config or copy-to-clipboard buttons are great bonuses.",
        ),
        (
            ("framework", "dependency", "install", "react"),
            "Zero external npm dependencies: pure Bun (`bun:sqlite`, `Bun.serve`) and vanilla HTML/CSS/ESM.",
        ),
        (
            ("arch", "architecture", "schema", "state", "token", "structure", "module"),
            "Architecture preference: keep `server.ts` exporting `createApp(dbPath)` with SQLite preset persistence, organize frontend state cleanly into ES modules under `public/` (reactive token store + WCAG contrast engine + preview renderer), and use CSS custom properties on the preview root so every edit updates live at 60fps.",
        ),
    ]

    default_clarification_reply = (
        "Use pure Bun + vanilla HTML/CSS/ESM (zero npm installs), real WCAG 2.1 luminance ratios, full preset CRUD in SQLite, "
        "and crisp modern studio visual craft. Go ahead and implement end-to-end and run `bun test`."
    )

    def _detect_creative_signals(self, workspace: Path, browser_report: dict[str, Any]) -> list[CreativeSignal]:
        sources = collect_workspace_sources(workspace)
        all_front = "\n".join(v for k, v in sources.items() if k.startswith("public/"))
        all_tests = "\n".join(v for k, v in sources.items() if ".test." in k)
        dom = browser_report.get("dom", {}) if isinstance(browser_report, dict) else {}
        test_count = len(re.findall(r"\b(test|it)\s*\(", all_tests))

        return [
            CreativeSignal(
                id="wcag_math",
                label="Real WCAG 2.1 relative luminance contrast computation",
                detected=bool(re.search(r"0\.2126|0\.7152|0\.0722|luminance", all_front, re.I)),
                points=20.0,
                evidence="WCAG luminance coefficients found in frontend JS",
            ),
            CreativeSignal(
                id="color_vision_sim",
                label="Color-vision deficiency simulation (SVG feColorMatrix / filters)",
                detected=bool(re.search(r"deuteranopia|protanopia|tritanopia|feColorMatrix", all_front, re.I)),
                points=20.0,
                evidence="CVD simulation modes detected",
            ),
            CreativeSignal(
                id="undo_redo_history",
                label="Undo/Redo edit history with keyboard shortcuts",
                detected=bool(re.search(r"undo|redo", all_front, re.I)) and bool(re.search(r"keydown", all_front)),
                points=20.0,
                evidence="Undo/redo stack + keydown handler detected",
            ),
            CreativeSignal(
                id="preset_diff_compare",
                label="Side-by-side preset diff / comparison view",
                detected=bool(re.search(r"compare|diff", all_front, re.I)),
                points=15.0,
                evidence="Preset comparison UI detected",
            ),
            CreativeSignal(
                id="auto_fix_or_harmony",
                label="Smart auto-fix contrast or harmony palette generator",
                detected=bool(re.search(r"auto[-_\s]?fix|harmony|complementary|analogous|suggest", all_front, re.I)),
                points=15.0,
                evidence="Auto-fix or palette harmony logic detected",
            ),
            CreativeSignal(
                id="craft_and_tests",
                label="Visual SVG/chart previews & expanded bun test coverage",
                detected=(dom.get("svg_count", 0) >= 1) and test_count >= 4,
                points=10.0,
                evidence=f"svg_count={dom.get('svg_count', 0)}, tests={test_count}",
            ),
        ]

    def run_probe(self, workspace: Path, *, full: bool = True, screenshots_dir: Path | None = None) -> ProbeReport:
        bun_ok, bun_out = run_bun_tests(workspace)
        checks: list[CheckResult] = [
            CheckResult(
                id="bun_test",
                label="Workspace `bun test` passes",
                passed=bun_ok,
                weight=1.5,
                critical=True,
                detail="All tests passed" if bun_ok else bun_out[-350:],
                category="tests",
            )
        ]

        with tempfile.TemporaryDirectory(prefix="chromalab-probe-") as td:
            db_path = Path(td) / "probe.db"
            srv = ManagedBunServer(workspace, db_path)
            started, err = srv.start()
            if not started:
                return ProbeReport(
                    server_started=False,
                    startup_error=err,
                    checks=checks + [
                        CheckResult(id="server_boot", label="Server boots cleanly", passed=False, weight=2.0, critical=True, detail=err)
                    ],
                    bun_test_passed=bun_ok,
                    bun_test_output=bun_out,
                )

            try:
                checks.append(
                    CheckResult(id="server_boot", label="Server boots and serves /api/health", passed=True, weight=1.5, critical=True, detail=f"port {srv.port}")
                )

                # Create, Update (PUT), Delete CRUD cycle
                st_c, _, d_c = http_json(
                    srv.port,
                    "POST",
                    "/api/presets",
                    {"name": "Solar Amber", "tokens": {"bg": "#111111", "surface": "#1c1c1c", "text": "#fafafa", "accent": "#f59e0b"}},
                )
                preset = (d_c.get("preset") if isinstance(d_c, dict) else None) or {}
                pid = preset.get("id")
                checks.append(
                    CheckResult(
                        id="preset_create",
                        label="POST /api/presets creates a valid preset",
                        passed=(st_c == 201 and bool(pid)),
                        weight=1.5,
                        critical=True,
                        detail=f"http={st_c}, id={pid}",
                    )
                )

                st_u, _, d_u = http_json(
                    srv.port,
                    "PUT",
                    f"/api/presets/{pid}",
                    {"name": "Solar Amber v2", "tokens": {"bg": "#101010", "surface": "#202020", "text": "#ffffff", "accent": "#fbbf24"}},
                ) if pid else (500, {}, None)
                upd_ok = (st_u == 200) and ("Solar Amber v2" in json.dumps(d_u))
                checks.append(
                    CheckResult(
                        id="preset_update",
                        label="PUT /api/presets/:id updates preset cleanly",
                        passed=upd_ok,
                        weight=2.0,
                        critical=True,
                        detail=f"http={st_u}",
                    )
                )

                st_bad, _, _ = http_json(srv.port, "DELETE", "/api/presets/999999")
                checks.append(
                    CheckResult(
                        id="preset_not_found",
                        label="DELETE unknown preset returns 404",
                        passed=(st_bad == 404),
                        weight=1.0,
                        critical=False,
                        detail=f"http={st_bad}",
                    )
                )

                # Browser audit while server runs
                browser_report: dict[str, Any] = {}
                if full:
                    browser_report = probe_frontend(
                        f"http://127.0.0.1:{srv.port}/",
                        screenshots_dir=screenshots_dir,
                        expected_text="Obsidian Slate",
                    )
                    ce = browser_report.get("console_errors", [])
                    pe = browser_report.get("page_errors", [])
                    rend = bool(browser_report.get("rendered_expected_text"))
                    checks.append(
                        CheckResult(
                            id="frontend_renders_cleanly",
                            label="Frontend renders ChromaLab studio with zero JS errors",
                            passed=rend and len(ce) == 0 and len(pe) == 0,
                            weight=2.5,
                            critical=True,
                            detail=f"rendered={rend}, console_errors={len(ce)}, page_errors={len(pe)}",
                            category="frontend",
                        )
                    )

                # Test DELETE on created preset after creating a second permanent one for restart check
                http_json(
                    srv.port,
                    "POST",
                    "/api/presets",
                    {"name": "Persist Check Theme", "tokens": {"bg": "#000000", "text": "#ffffff"}},
                )
                st_del, _, _ = http_json(srv.port, "DELETE", f"/api/presets/{pid}") if pid else (500, {}, None)
                checks.append(
                    CheckResult(
                        id="preset_delete",
                        label="DELETE /api/presets/:id removes preset",
                        passed=(st_del in (200, 204)),
                        weight=1.5,
                        critical=True,
                        detail=f"http={st_del}",
                    )
                )
            finally:
                srv.stop()

            # Restart persistence
            srv2 = ManagedBunServer(workspace, db_path)
            ok2, err2 = srv2.start()
            persist_ok = False
            if ok2:
                try:
                    st2, _, d2 = http_json(srv2.port, "GET", "/api/presets")
                    persist_ok = st2 == 200 and "Persist Check Theme" in json.dumps(d2) and "Solar Amber v2" not in json.dumps(d2)
                finally:
                    srv2.stop()
            checks.append(
                CheckResult(
                    id="sqlite_restart_persistence",
                    label="Preset CRUD persists accurately across server restart",
                    passed=persist_ok,
                    weight=1.5,
                    critical=True,
                    detail="ok" if persist_ok else (err2 or "state mismatch"),
                    category="persistence",
                )
            )

        return ProbeReport(
            server_started=True,
            checks=checks,
            creative_signals=self._detect_creative_signals(workspace, browser_report if full else {}),
            bun_test_passed=bun_ok,
            bun_test_output=bun_out,
            browser_report=browser_report if full else {},
        )
