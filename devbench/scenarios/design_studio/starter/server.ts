import { Database } from "bun:sqlite";
import { existsSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";

export interface ThemePreset {
  id: number;
  name: string;
  tokens: Record<string, string>;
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
    CREATE TABLE IF NOT EXISTS presets (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      name TEXT NOT NULL UNIQUE,
      tokens_json TEXT NOT NULL,
      created_at TEXT NOT NULL,
      updated_at TEXT NOT NULL
    );
  `);

  const count = db.query("SELECT COUNT(*) as c FROM presets").get() as { c: number };
  if (count.c === 0) {
    const now = new Date().toISOString();
    const ins = db.query(
      `INSERT INTO presets (name, tokens_json, created_at, updated_at) VALUES (?, ?, ?, ?)`
    );
    ins.run(
      "Obsidian Slate",
      JSON.stringify({
        bg: "#0b0f17",
        surface: "#141b29",
        text: "#e6edf7",
        muted: "#8ea0bd",
        accent: "#5b8cff",
        danger: "#f05252",
        success: "#22c55e",
        radius: "10px",
      }),
      now,
      now
    );
    ins.run(
      "Paper Ink",
      JSON.stringify({
        bg: "#f8f7f4",
        surface: "#ffffff",
        text: "#18181b",
        muted: "#52525b",
        accent: "#2563eb",
        danger: "#dc2626",
        success: "#16a34a",
        radius: "8px",
      }),
      now,
      now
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

function rowToPreset(row: Record<string, unknown>): ThemePreset {
  return {
    id: Number(row.id),
    name: String(row.name),
    tokens: JSON.parse(String(row.tokens_json)),
    created_at: String(row.created_at),
    updated_at: String(row.updated_at),
  };
}

export function createApp(dbPath = process.env.DB_PATH || "./chromalab.db") {
  const db = createDatabase(dbPath);

  async function handleRequest(req: Request): Promise<Response> {
    const url = new URL(req.url);
    const path = url.pathname;

    if (path === "/api/health" && req.method === "GET") {
      const row = db.query("SELECT COUNT(*) as c FROM presets").get() as { c: number };
      return json({ ok: true, presets: row.c });
    }

    if (path === "/api/presets" && req.method === "GET") {
      const rows = db.query("SELECT * FROM presets ORDER BY id ASC").all() as Record<string, unknown>[];
      return json({ presets: rows.map(rowToPreset) });
    }

    if (path === "/api/presets" && req.method === "POST") {
      let body: Record<string, unknown>;
      try {
        body = (await req.json()) as Record<string, unknown>;
      } catch {
        return json({ error: "Invalid JSON" }, 400);
      }
      const name = String(body.name ?? "").trim();
      if (!name || typeof body.tokens !== "object" || body.tokens === null) {
        return json({ error: "name and tokens object required" }, 400);
      }
      const now = new Date().toISOString();
      try {
        const res = db
          .query(`INSERT INTO presets (name, tokens_json, created_at, updated_at) VALUES (?, ?, ?, ?)`)
          .run(name, JSON.stringify(body.tokens), now, now);
        const row = db.query("SELECT * FROM presets WHERE id = ?").get(res.lastInsertRowid) as Record<string, unknown>;
        return json({ preset: rowToPreset(row) }, 201);
      } catch {
        return json({ error: "Preset name already exists" }, 409);
      }
    }

    if (req.method === "GET") {
      const rel = path === "/" ? "index.html" : path.replace(/^\/+/, "");
      const file = Bun.file(join(PUBLIC_DIR, rel));
      if (await file.exists()) {
        return new Response(file);
      }
    }

    return json({ error: "Not found" }, 404);
  }

  return { db, handleRequest };
}

if (import.meta.main) {
  const port = Number(process.env.PORT || 3457);
  const { handleRequest } = createApp();
  const server = Bun.serve({ hostname: "127.0.0.1", port, fetch: handleRequest });
  console.log(`ChromaLab listening on http://127.0.0.1:${server.port}`);
}
