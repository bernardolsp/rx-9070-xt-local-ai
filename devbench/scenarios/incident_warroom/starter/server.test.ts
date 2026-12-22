import { describe, expect, test } from "bun:test";
import { createApp } from "./server";

describe("PulseDeck starter smoke", () => {
  test("health and seeded incidents work", async () => {
    const { db, handleRequest } = createApp(":memory:");
    try {
      const hRes = await handleRequest(new Request("http://localhost/api/health"));
      expect(hRes.status).toBe(200);
      const health = (await hRes.json()) as { ok: boolean; incidents: number };
      expect(health.ok).toBe(true);
      expect(health.incidents).toBeGreaterThanOrEqual(4);

      const listRes = await handleRequest(new Request("http://localhost/api/incidents"));
      expect(listRes.status).toBe(200);
      const data = (await listRes.json()) as { incidents: Array<{ title: string }> };
      expect(data.incidents.length).toBeGreaterThanOrEqual(4);
    } finally {
      db.close();
    }
  });

  test("can create an incident", async () => {
    const { db, handleRequest } = createApp(":memory:");
    try {
      const res = await handleRequest(
        new Request("http://localhost/api/incidents", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            title: "Redis connection pool exhausted",
            severity: "sev2",
            service: "session-cache",
            owner: "j.doe",
          }),
        })
      );
      expect(res.status).toBe(201);
      const body = (await res.json()) as { incident: { id: number; title: string } };
      expect(body.incident.title).toBe("Redis connection pool exhausted");
    } finally {
      db.close();
    }
  });
});
