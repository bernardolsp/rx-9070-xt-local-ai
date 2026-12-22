import { describe, expect, test } from "bun:test";
import { createApp } from "./server";

describe("ChromaLab starter", () => {
  test("health and seeded presets", async () => {
    const { db, handleRequest } = createApp(":memory:");
    try {
      const h = await handleRequest(new Request("http://localhost/api/health"));
      expect(h.status).toBe(200);
      const data = (await h.json()) as { ok: boolean; presets: number };
      expect(data.ok).toBe(true);
      expect(data.presets).toBeGreaterThanOrEqual(2);
    } finally {
      db.close();
    }
  });
});
