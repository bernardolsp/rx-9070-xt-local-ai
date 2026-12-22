import { Database } from "bun:sqlite";
import { existsSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";

export type Severity = "sev1" | "sev2" | "sev3" | "sev4";
export type Status = "triggered" | "investigating" | "mitigated" | "resolved";

export interface Incident {
  id: number;
  title: string;
  severity: Severity;
  status: Status;
  service: string;
  owner: string;
  summary: string;
  version: number;
  created_at: string;
  updated_at: string;
}

const PUBLIC_DIR = join(import.meta.dir, "public");

export function createDatabase(dbPath: string): Database {
  if (dbPath !== ":memory:") {
    const dir = dirname(dbPath);
    if (dir && dir !== "." && !existsSync(dir)) {
      mkdirSync(dir, { recursive: true });
    }
  }
  const db = new Database(dbPath);
  db.exec(`
    CREATE TABLE IF NOT EXISTS incidents (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      title TEXT NOT NULL,
      severity TEXT NOT NULL DEFAULT 'sev3',
      status TEXT NOT NULL DEFAULT 'triggered',
      service TEXT NOT NULL DEFAULT 'core-api',
      owner TEXT NOT NULL DEFAULT 'unassigned',
      summary TEXT NOT NULL DEFAULT '',
      version INTEGER NOT NULL DEFAULT 1,
      created_at TEXT NOT NULL,
      updated_at TEXT NOT NULL
    );
  `);

  const count = db.query("SELECT COUNT(*) as c FROM incidents").get() as { c: number };
  if (count.c === 0) {
    const now = new Date();
    const minsAgo = (m: number) => new Date(now.getTime() - m * 60_000).toISOString();
    const insert = db.query(
      `INSERT INTO incidents (title, severity, status, service, owner, summary, version, created_at, updated_at)
       VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)`
    );
    insert.run(
      "Checkout webhook retries spiking (502 upstream)",
      "sev1",
      "investigating",
      "payments-edge",
      "m.chen",
      "Stripe webhook processor queue depth crossed 14k after deploy 2026.12.21-rc4.",
      minsAgo(47),
      minsAgo(12)
    );
    insert.run(
      "Elevated p99 latency on EU-West read replicas",
      "sev2",
      "triggered",
      "postgres-eu",
      "a.patel",
      "Read queries timing out above 4.5s; replication lag holding at 18s.",
      minsAgo(19),
      minsAgo(19)
    );
    insert.run(
      "Stale CDN cache serving old pricing banner",
      "sev3",
      "mitigated",
      "web-edge",
      "l.silva",
      "Cache purge completed on 90% of PoPs; monitoring residual edge TTL.",
      minsAgo(135),
      minsAgo(28)
    );
    insert.run(
      "Nightly analytics export delayed by schema drift",
      "sev4",
      "resolved",
      "warehouse-etl",
      "d.kim",
      "Backfilled missing nullable column and re-ran batch job cleanly.",
      minsAgo(410),
      minsAgo(190)
    );
  }

  return db;
}

function json(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "Content-Type": "application/json; charset=utf-8" },
  });
}

export function createApp(dbPath = process.env.DB_PATH || "./pulsedeck.db") {
  const db = createDatabase(dbPath);

  async function handleRequest(req: Request): Promise<Response> {
    const url = new URL(req.url);
    const path = url.pathname;

    if (path === "/api/health" && req.method === "GET") {
      const row = db.query("SELECT COUNT(*) as c FROM incidents").get() as { c: number };
      return json({ ok: true, incidents: row.c });
    }

    // BUG 1: ignores ?status=, ?severity=, ?q= query parameters
    if (path === "/api/incidents" && req.method === "GET") {
      const rows = db.query("SELECT * FROM incidents ORDER BY id DESC").all();
      return json({ incidents: rows });
    }

    if (path === "/api/incidents" && req.method === "POST") {
      let body: Record<string, unknown>;
      try {
        body = (await req.json()) as Record<string, unknown>;
      } catch {
        return json({ error: "Invalid JSON body" }, 400);
      }
      const title = String(body.title ?? "").trim();
      if (!title) {
        return json({ error: "title is required" }, 400);
      }
      const severity = String(body.severity ?? "sev3");
      const service = String(body.service ?? "core-api").trim() || "core-api";
      const owner = String(body.owner ?? "unassigned").trim() || "unassigned";
      const summary = String(body.summary ?? "").trim();
      const now = new Date().toISOString();

      const res = db
        .query(
          `INSERT INTO incidents (title, severity, status, service, owner, summary, version, created_at, updated_at)
           VALUES (?, ?, 'triggered', ?, ?, ?, 1, ?, ?)`
        )
        .run(title, severity, service, owner, summary, now, now);

      const created = db
        .query("SELECT * FROM incidents WHERE id = ?")
        .get(res.lastInsertRowid) as Incident;
      return json({ incident: created }, 201);
    }

    // BUG 2 & 3: No status transition validation, does not bump version or updated_at, no 409 concurrency check
    const patchMatch = path.match(/^\/api\/incidents\/(\d+)$/);
    if (patchMatch && req.method === "PATCH") {
      const id = Number(patchMatch[1]);
      const existing = db.query("SELECT * FROM incidents WHERE id = ?").get(id) as Incident | null;
      if (!existing) {
        return json({ error: "Incident not found" }, 404);
      }
      let body: Record<string, unknown>;
      try {
        body = (await req.json()) as Record<string, unknown>;
      } catch {
        return json({ error: "Invalid JSON body" }, 400);
      }

      const nextTitle = body.title !== undefined ? String(body.title) : existing.title;
      const nextStatus = body.status !== undefined ? String(body.status) : existing.status;
      const nextSeverity = body.severity !== undefined ? String(body.severity) : existing.severity;
      const nextOwner = body.owner !== undefined ? String(body.owner) : existing.owner;
      const nextSummary = body.summary !== undefined ? String(body.summary) : existing.summary;

      db.query(
        `UPDATE incidents
         SET title = ?, status = ?, severity = ?, owner = ?, summary = ?
         WHERE id = ?`
      ).run(nextTitle, nextStatus, nextSeverity, nextOwner, nextSummary, id);

      const updated = db.query("SELECT * FROM incidents WHERE id = ?").get(id) as Incident;
      return json({ incident: updated });
    }

    // Stub SSE endpoint
    if (path === "/api/events" && req.method === "GET") {
      return new Response("event: ping\ndata: {\"ok\":true}\n\n", {
        headers: {
          "Content-Type": "text/event-stream",
          "Cache-Control": "no-cache",
        },
      });
    }

    // Static assets
    if (req.method === "GET") {
      const rel = path === "/" ? "index.html" : path.replace(/^\/+/, "");
      const filePath = join(PUBLIC_DIR, rel);
      const file = Bun.file(filePath);
      if (await file.exists()) {
        return new Response(file);
      }
    }

    return json({ error: "Not found" }, 404);
  }

  return { db, handleRequest };
}

if (import.meta.main) {
  const port = Number(process.env.PORT || 3456);
  const { handleRequest } = createApp();
  const server = Bun.serve({
    hostname: "127.0.0.1",
    port,
    fetch: handleRequest,
  });
  console.log(`PulseDeck listening on http://127.0.0.1:${server.port}`);
}
