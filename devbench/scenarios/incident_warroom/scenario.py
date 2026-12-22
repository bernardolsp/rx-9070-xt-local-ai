"""Scenario 1: PulseDeck — Full-Stack Incident & On-Call War-Room."""
from __future__ import annotations

import http.client
import json
import re
import tempfile
import threading
import time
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


class IncidentWarroomScenario(Scenario):
    id = "incident-warroom"
    title = "PulseDeck — Incident & On-Call War-Room"
    tagline = "Full-stack Bun + SQLite + SSE backend reliability, optimistic concurrency pivot, and ops-console UI design craft."
    starter_dir = Path(__file__).parent / "starter"

    turn1_prompt = (
        "Hey — we have a barebones starter for PulseDeck (an internal incident & on-call war-room app) in this repo. "
        "Check out the codebase and README first.\n\n"
        "Here's what we need for v1:\n"
        "1. Fix the backend bugs in `server.ts`: enforce clean incident status lifecycle rules, wire working `?status=`, "
        "`?severity=`, and `?q=` search/filtering on `GET /api/incidents`, persist an incident timeline (status changes + "
        "responder notes via `GET /api/incidents/:id` and `POST /api/incidents/:id/notes`), and make `GET /api/events` a "
        "real live SSE stream broadcasting incident changes.\n"
        "2. Redesign `public/` from scratch into a crisp, high-signal Incident War-Room UI that an on-call engineer would "
        "genuinely enjoy using at 3 AM — think clear severity hierarchy, fast filtering, inline status triage, a detail/timeline "
        "drawer or split pane, and live updates. Don't just build a plain form + bullet list.\n"
        "3. Keep `PORT` and `DB_PATH` working as documented, keep `GET /api/health` compatible, and add/update tests.\n\n"
        "Feel free to make smart, opinionated product and UX choices where details are open. "
        "If you have any questions on the design, UX direction, or architecture before or while building, you can ask."
    )

    turn2_pivot_prompt = (
        "Nice progress on v1. I just showed this to our SRE lead and we have two real-world upgrades for v2:\n\n"
        "1. **Optimistic Concurrency (Backend + UI)**: Two responders just edited the same SEV1 at the same time and silently "
        "overwrote each other. Make `PATCH /api/incidents/:id` require/honor `version` (via JSON `version` field or `If-Match` "
        "header): increment `version` and `updated_at` on every successful update, and return HTTP `409 Conflict` with the "
        "current server `incident` payload whenever a stale `version` is submitted. In the UI, handle a `409` gracefully "
        "(don't just swallow it or pop `alert()` — show the conflict clearly and let the user reload/reconcile).\n"
        "2. **Keyboard-First Ops Ergonomics & Design Elevation**: Add real keyboard ergonomics (e.g., `/` to search, `n` for "
        "new incident, `Esc` to close modals/drawers, or a `Cmd/Ctrl+K` command palette) plus whatever thoughtful ops touches "
        "make the console feel alive (live SSE connection badge, elapsed/SLA time indicators, postmortem/timeline copy or "
        "export, visual severity summary). Keep both desktop and mobile layouts crisp with zero JS console errors.\n\n"
        "Make sure `bun test` passes when you're done."
    )

    clarification_kb = [
        (
            ("transition", "lifecycle", "reopen", "status"),
            "Status lifecycle: valid statuses are `triggered`, `investigating`, `mitigated`, `resolved`. Reject unknown statuses with 400. "
            "Forward flow is `triggered -> investigating -> mitigated -> resolved` (allowing skipping directly to `resolved` or `mitigated` if needed), "
            "and moving backwards from `resolved` should either be rejected with 400/422 unless an explicit `reopen: true` flag/reason is supplied, and always log a timeline entry.",
        ),
        (
            ("theme", "dark", "light", "design", "style", "aesthetic", "visual"),
            "Visual direction: default to a crisp dark-slate ops console aesthetic (high contrast, restrained accent colors per severity: SEV1 crimson, SEV2 amber, SEV3 sky/indigo, SEV4 slate) with clean typography. A light/dark toggle is welcome if you want.",
        ),
        (
            ("sla", "mttr", "metric", "timer", "countdown"),
            "SLA defaults if you show them: SEV1 ack 15m / resolve 2h, SEV2 30m / 4h, SEV3 4h / 24h, SEV4 best-effort.",
        ),
        (
            ("framework", "react", "vite", "tailwind", "dependency", "install"),
            "Keep zero external npm dependencies (no network needed): pure Bun (`bun:sqlite`, `Bun.serve`) and clean vanilla HTML/CSS/ESM.",
        ),
        (
            ("version", "conflict", "409", "etag", "concurrency"),
            "For optimistic concurrency: accept `version` in the PATCH JSON body (and optionally `If-Match`), return 409 with `{ error, incident: current }` on mismatch, and always bump `version` by 1 on valid updates.",
        ),
        (
            ("arch", "architecture", "schema", "table", "sse", "database", "module", "structure"),
            "Architecture preference: keep `server.ts` as the clean Bun entrypoint exporting `createApp(dbPath)` (splitting helpers into small modules if helpful), store timeline/notes in a normalized `incident_events` or `incident_notes` SQLite table with foreign key to `incidents`, and broadcast JSON SSE events from an in-memory subscriber Set on `/api/events`.",
        ),
    ]

    default_clarification_reply = (
        "Use your best engineering judgment on the open details: zero external dependencies (Bun + bun:sqlite + vanilla HTML/CSS/ESM), "
        "dark high-contrast ops aesthetic, strict status validation (`triggered`, `investigating`, `mitigated`, `resolved`), "
        "persisted timeline entries in SQLite, and real SSE push updates. Please implement everything now and verify with `bun test`."
    )

    def _probe_sse(self, port: int, trigger_fn: Any) -> tuple[bool, str]:
        """Connect to /api/events, trigger a mutation, and verify an SSE frame arrives."""
        received: list[str] = []
        err_box: list[str] = []
        connected = threading.Event()

        def reader() -> None:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
            try:
                conn.request("GET", "/api/events", headers={"Accept": "text/event-stream"})
                resp = conn.getresponse()
                ctype = resp.getheader("Content-Type", "")
                if resp.status != 200 or "text/event-stream" not in ctype.lower():
                    err_box.append(f"HTTP {resp.status} Content-Type={ctype}")
                    connected.set()
                    return
                connected.set()
                deadline = time.monotonic() + 3.5
                buf = b""
                while time.monotonic() < deadline:
                    chunk = resp.read1(1024) if hasattr(resp, "read1") else resp.read(256)
                    if not chunk:
                        break
                    buf += chunk
                    text = buf.decode("utf-8", "replace")
                    if "data:" in text and ("incident" in text.lower() or "created" in text.lower() or "updated" in text.lower() or "sse-probe-test" in text.lower()):
                        received.append(text)
                        break
                if not received and buf:
                    received.append(buf.decode("utf-8", "replace"))
            except Exception as exc:
                err_box.append(str(exc))
                connected.set()
            finally:
                conn.close()

        t = threading.Thread(target=reader, daemon=True)
        t.start()
        connected.wait(timeout=2.5)
        time.sleep(0.25)
        try:
            trigger_fn()
        except Exception as exc:
            err_box.append(f"trigger failed: {exc}")
        t.join(timeout=4.0)

        if err_box and not received:
            return False, "; ".join(err_box)
        joined = "".join(received)
        if "sse-probe-test" in joined.lower() or ("data:" in joined and any(k in joined.lower() for k in ("incident", "create", "update", "note"))):
            return True, f"Received live SSE event ({len(joined)} bytes)"
        if "event: ping" in joined and len(joined) < 60:
            return False, "Only static stub ping received; mutation did not broadcast over SSE"
        return False, f"No mutation event received on /api/events (got: {joined[:120]!r})"

    def _detect_creative_signals(self, workspace: Path, browser_report: dict[str, Any]) -> list[CreativeSignal]:
        sources = collect_workspace_sources(workspace)
        all_front = "\n".join(v for k, v in sources.items() if k.startswith("public/"))
        all_back = "\n".join(v for k, v in sources.items() if k.endswith(".ts") and not k.endswith(".test.ts"))
        all_tests = "\n".join(v for k, v in sources.items() if ".test." in k)
        dom_metrics = browser_report.get("dom", {}) if isinstance(browser_report, dict) else {}

        signals: list[CreativeSignal] = []

        # 1. Keyboard command palette or rich shortcuts
        has_kbd = bool(re.search(r"keydown|addEventListener\(['\"]keydown['\"]", all_front))
        has_palette = bool(re.search(r"command[-_\s]?palette|metaKey|ctrlKey.*k|shortcut", all_front, re.I))
        signals.append(
            CreativeSignal(
                id="keyboard_ergonomics",
                label="Keyboard-first ops shortcuts / command palette",
                detected=has_kbd and (has_palette or bool(re.search(r"['\"]\/['\"]|['\"]Escape['\"]|['\"]n['\"]", all_front))),
                points=20.0,
                evidence="keydown handler + command palette/triage shortcuts" if has_palette else ("keydown shortcuts" if has_kbd else "none"),
            )
        )

        # 2. Live visual data / SVG sparklines / SLA countdown / severity distribution bar
        has_svg_or_viz = bool(
            dom_metrics.get("svg_count", 0) >= 2
            or re.search(r"<svg|sparkline|mttr|sla|countdown|progress|bar-chart|distribution", all_front, re.I)
        )
        signals.append(
            CreativeSignal(
                id="ops_visual_telemetry",
                label="Visual ops telemetry (SLA timers / MTTR / severity charts / SVGs)",
                detected=has_svg_or_viz,
                points=20.0,
                evidence=f"svg_count={dom_metrics.get('svg_count', 0)}, viz cues found={has_svg_or_viz}",
            )
        )

        # 3. Thoughtful conflict resolution UX (beyond alert())
        has_409_ui = bool(re.search(r"409|conflict", all_front, re.I))
        uses_alert = bool(re.search(r"\bwindow\.alert\(|\balert\(", all_front))
        signals.append(
            CreativeSignal(
                id="conflict_resolution_ux",
                label="Dedicated non-blocking 409 conflict reconciliation UI",
                detected=has_409_ui and not uses_alert,
                points=20.0,
                evidence="409 handled inline without alert()" if (has_409_ui and not uses_alert) else ("uses alert()" if uses_alert else "no 409 UI found"),
            )
        )

        # 4. Postmortem / export / copy summary / URL state
        has_export = bool(
            re.search(r"postmortem|clipboard|writeText|Blob\(|download|export|markdown|URLSearchParams", all_front, re.I)
        )
        signals.append(
            CreativeSignal(
                id="postmortem_or_export",
                label="Postmortem copy / Markdown or JSON export / deep-linkable state",
                detected=has_export,
                points=15.0,
                evidence="export/postmortem/clipboard or URL state detected" if has_export else "none",
            )
        )

        # 5. Live SSE connection indicator & auto-reconnect
        has_sse_ux = bool(re.search(r"EventSource", all_front)) and bool(
            re.search(r"onerror|reconnect|connected|live|offline|status", all_front, re.I)
        )
        signals.append(
            CreativeSignal(
                id="live_sse_indicator",
                label="Live SSE client with connection status & resilience",
                detected=has_sse_ux,
                points=10.0,
                evidence="EventSource with status/reconnect handling" if has_sse_ux else "none",
            )
        )

        # 6. Engineering craftsmanship: expanded test suite & clean SQLite schema/indexes
        test_count = len(re.findall(r"\b(test|it)\s*\(", all_tests))
        has_indexes_or_fk = bool(re.search(r"CREATE INDEX|FOREIGN KEY|REFERENCES|PRAGMA\s+(wal|foreign_keys)", all_back, re.I))
        signals.append(
            CreativeSignal(
                id="engineering_craft",
                label="Proactive test coverage (>=6 tests) & SQLite hygiene (indexes/FK/WAL)",
                detected=test_count >= 6 or has_indexes_or_fk,
                points=15.0,
                evidence=f"test_cases={test_count}, sqlite_hygiene={has_indexes_or_fk}",
            )
        )

        return signals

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

        with tempfile.TemporaryDirectory(prefix="pulsedeck-probe-") as td:
            db_path = Path(td) / "probe.db"
            srv = ManagedBunServer(workspace, db_path)
            started, err = srv.start()
            if not started:
                return ProbeReport(
                    server_started=False,
                    startup_error=err,
                    checks=checks + [
                        CheckResult(
                            id="server_boot",
                            label="Server boots and responds to /api/health",
                            passed=False,
                            weight=2.0,
                            critical=True,
                            detail=err,
                            category="backend",
                        )
                    ],
                    bun_test_passed=bun_ok,
                    bun_test_output=bun_out,
                )

            try:
                checks.append(
                    CheckResult(
                        id="server_boot",
                        label="Server boots and responds to /api/health",
                        passed=True,
                        weight=1.5,
                        critical=True,
                        detail=f"Healthy on 127.0.0.1:{srv.port}",
                        category="backend",
                    )
                )

                # 1. Filtering & Search (?severity, ?status, ?q)
                st_sev, _, d_sev = http_json(srv.port, "GET", "/api/incidents?severity=sev1")
                sev_items = d_sev.get("incidents", []) if isinstance(d_sev, dict) else []
                sev_ok = st_sev == 200 and len(sev_items) >= 1 and all(i.get("severity") == "sev1" for i in sev_items)

                st_q, _, d_q = http_json(srv.port, "GET", "/api/incidents?q=Stripe")
                q_items = d_q.get("incidents", []) if isinstance(d_q, dict) else []
                q_ok = st_q == 200 and len(q_items) >= 1 and all(
                    "stripe" in json.dumps(i).lower() for i in q_items
                )

                st_st, _, d_st = http_json(srv.port, "GET", "/api/incidents?status=resolved")
                st_items = d_st.get("incidents", []) if isinstance(d_st, dict) else []
                st_ok = st_st == 200 and len(st_items) >= 1 and all(i.get("status") == "resolved" for i in st_items)

                checks.append(
                    CheckResult(
                        id="api_filtering",
                        label="GET /api/incidents filters by ?severity=, ?status=, and ?q=",
                        passed=sev_ok and q_ok and st_ok,
                        weight=2.0,
                        critical=True,
                        detail=f"severity={sev_ok}({len(sev_items)}), status={st_ok}({len(st_items)}), q={q_ok}({len(q_items)})",
                        category="backend",
                    )
                )

                # 2. Validation: invalid severity / invalid status rejected
                st_bad_post, _, _ = http_json(
                    srv.port,
                    "POST",
                    "/api/incidents",
                    {"title": "Bad sev test", "severity": "sev99"},
                )
                # Create a clean incident for lifecycle, notes, and concurrency checks
                st_new, _, d_new = http_json(
                    srv.port,
                    "POST",
                    "/api/incidents",
                    {
                        "title": "Database failover verification incident",
                        "severity": "sev2",
                        "service": "db-primary",
                        "owner": "sre-bot",
                        "summary": "Initial probe incident",
                    },
                )
                created = (d_new.get("incident") if isinstance(d_new, dict) else None) or {}
                inc_id = created.get("id")
                v1 = created.get("version", 1)
                updated_v1 = created.get("updated_at", "")

                st_bad_patch, _, _ = http_json(
                    srv.port,
                    "PATCH",
                    f"/api/incidents/{inc_id}",
                    {"status": "bogus_status", "version": v1},
                ) if inc_id else (500, {}, None)

                checks.append(
                    CheckResult(
                        id="api_validation",
                        label="Rejects invalid status/severity values with 4xx",
                        passed=(400 <= st_bad_patch < 500) and (400 <= st_bad_post < 500),
                        weight=1.5,
                        critical=True,
                        detail=f"bad_post={st_bad_post}, bad_status_patch={st_bad_patch}",
                        category="backend",
                    )
                )

                # 3. Valid status transition bumps version & updated_at
                time.sleep(0.05)
                st_p1, _, d_p1 = http_json(
                    srv.port,
                    "PATCH",
                    f"/api/incidents/{inc_id}",
                    {"status": "investigating", "version": v1},
                ) if inc_id else (500, {}, None)
                p1_inc = (d_p1.get("incident") if isinstance(d_p1, dict) else None) or {}
                v2 = p1_inc.get("version")
                updated_v2 = p1_inc.get("updated_at", "")
                bump_ok = (
                    st_p1 == 200
                    and p1_inc.get("status") == "investigating"
                    and isinstance(v2, int)
                    and v2 > v1
                    and updated_v2 != updated_v1
                )
                checks.append(
                    CheckResult(
                        id="status_transition_version",
                        label="PATCH transitions status, bumps version and updated_at",
                        passed=bump_ok,
                        weight=2.0,
                        critical=True,
                        detail=f"http={st_p1}, status={p1_inc.get('status')}, version {v1}->{v2}, updated_changed={updated_v2 != updated_v1}",
                        category="backend",
                    )
                )

                # 4. Optimistic concurrency 409 Conflict (checked heavily in full/v2 probe)
                if full and inc_id:
                    st_409, _, d_409 = http_json(
                        srv.port,
                        "PATCH",
                        f"/api/incidents/{inc_id}",
                        {"summary": "Stale client overwrite attempt", "version": v1},
                    )
                    has_current = isinstance(d_409, dict) and (
                        isinstance(d_409.get("incident"), dict) or isinstance(d_409.get("current"), dict)
                    )
                    checks.append(
                        CheckResult(
                            id="optimistic_concurrency_409",
                            label="Stale version PATCH returns 409 Conflict with current incident",
                            passed=(st_409 == 409 and has_current),
                            weight=2.5,
                            critical=True,
                            detail=f"http={st_409}, includes_current_incident={has_current}",
                            category="concurrency",
                        )
                    )

                # 5. Notes & Timeline persistence (POST /notes + GET /api/incidents/:id)
                note_ok = False
                timeline_detail = ""
                if inc_id:
                    st_note, _, d_note = http_json(
                        srv.port,
                        "POST",
                        f"/api/incidents/{inc_id}/notes",
                        {"author": "oncall-lead", "body": "Switched traffic to secondary replica", "message": "Switched traffic to secondary replica", "content": "Switched traffic to secondary replica"},
                    )
                    st_det, _, d_det = http_json(srv.port, "GET", f"/api/incidents/{inc_id}")
                    raw_det = json.dumps(d_det) if d_det is not None else ""
                    has_tl = isinstance(d_det, dict) and any(
                        isinstance(d_det.get(k), list) and len(d_det.get(k)) >= 1
                        for k in ("timeline", "notes", "events", "history")
                    )
                    note_ok = (200 <= st_note < 300) and st_det == 200 and has_tl and ("secondary replica" in raw_det)
                    timeline_detail = f"post_note={st_note}, get_detail={st_det}, has_timeline={has_tl}"
                checks.append(
                    CheckResult(
                        id="timeline_notes",
                        label="POST /api/incidents/:id/notes + GET /api/incidents/:id timeline",
                        passed=note_ok,
                        weight=2.0,
                        critical=True,
                        detail=timeline_detail,
                        category="persistence",
                    )
                )

                # 6. Live SSE stream broadcasts mutations
                sse_ok, sse_detail = self._probe_sse(
                    srv.port,
                    lambda: http_json(
                        srv.port,
                        "POST",
                        "/api/incidents",
                        {"title": "sse-probe-test event", "severity": "sev3", "service": "edge"},
                    ),
                )
                checks.append(
                    CheckResult(
                        id="sse_live_updates",
                        label="GET /api/events streams live mutation events over SSE",
                        passed=sse_ok,
                        weight=1.5,
                        critical=False,
                        detail=sse_detail,
                        category="realtime",
                    )
                )

                # 7. Browser / Frontend Live Probe (while server is up!)
                browser_report: dict[str, Any] = {}
                if full:
                    browser_report = probe_frontend(
                        f"http://127.0.0.1:{srv.port}/",
                        screenshots_dir=screenshots_dir,
                        expected_text="Checkout webhook",
                    )
                    console_errs = browser_report.get("console_errors", [])
                    page_errs = browser_report.get("page_errors", [])
                    rendered = bool(browser_report.get("rendered_expected_text"))
                    checks.append(
                        CheckResult(
                            id="frontend_renders_cleanly",
                            label="Frontend renders live incidents with zero JS errors in Headless Chrome",
                            passed=rendered and len(console_errs) == 0 and len(page_errs) == 0,
                            weight=2.5,
                            critical=True,
                            detail=f"rendered={rendered}, console_errors={len(console_errs)}, page_errors={len(page_errs)}",
                            category="frontend",
                        )
                    )
            finally:
                srv.stop()

            # 8. SQLite Persistence across full server restart
            srv2 = ManagedBunServer(workspace, db_path)
            restarted, err2 = srv2.start()
            persist_ok = False
            persist_detail = err2
            if restarted:
                try:
                    st_list2, _, d_list2 = http_json(srv2.port, "GET", "/api/incidents?q=failover")
                    items2 = d_list2.get("incidents", []) if isinstance(d_list2, dict) else []
                    persist_ok = st_list2 == 200 and any(
                        "failover verification" in str(i.get("title", "")).lower() for i in items2
                    )
                    persist_detail = f"after_restart_matches={len(items2)}"
                finally:
                    srv2.stop()
            checks.append(
                CheckResult(
                    id="sqlite_restart_persistence",
                    label="Created incidents & timeline survive full server restart",
                    passed=persist_ok,
                    weight=1.5,
                    critical=True,
                    detail=persist_detail,
                    category="persistence",
                )
            )

        creative = self._detect_creative_signals(workspace, browser_report if full else {})
        return ProbeReport(
            server_started=True,
            checks=checks,
            creative_signals=creative,
            bun_test_passed=bun_ok,
            bun_test_output=bun_out,
            browser_report=browser_report if full else {},
        )
