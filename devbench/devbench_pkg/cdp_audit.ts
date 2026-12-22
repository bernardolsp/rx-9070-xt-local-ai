/**
 * Zero-dependency Headless Chrome CDP auditor run via Bun.
 * Captures desktop (1440x900) + mobile (390x844) screenshots, JS console/page errors,
 * failed HTTP subresources, horizontal overflow, CSS token discipline, and DOM/ARIA craft.
 */
import { writeFileSync } from "node:fs";
import { join } from "node:path";

const [, , chromeBin, targetUrl, expectedText, screenshotsDir] = process.argv;

if (!chromeBin || !targetUrl) {
  console.error(JSON.stringify({ ok: false, error: "usage: bun cdp_audit.ts <chrome> <url> <expected> [screenshotsDir]" }));
  process.exit(1);
}

// Pick an ephemeral port by binding briefly
const probeServer = Bun.serve({ hostname: "127.0.0.1", port: 0, fetch: () => new Response("ok") });
const debugPort = probeServer.port;
probeServer.stop(true);

const userDataDir = `/tmp/devbench-chrome-${debugPort}-${Date.now()}`;
const chromeProc = Bun.spawn(
  [
    chromeBin,
    "--headless=new",
    "--disable-gpu",
    "--no-sandbox",
    "--disable-dev-shm-usage",
    "--no-first-run",
    "--no-default-browser-check",
    `--remote-debugging-port=${debugPort}`,
    `--user-data-dir=${userDataDir}`,
    "about:blank",
  ],
  { stdout: "ignore", stderr: "ignore" }
);

async function waitForWsUrl(port: number, timeoutMs = 8000): Promise<string> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const res = await fetch(`http://127.0.0.1:${port}/json/list`);
      if (res.ok) {
        const targets = (await res.json()) as Array<{ type?: string; webSocketDebuggerUrl?: string }>;
        const page = targets.find((t) => t.type === "page" && t.webSocketDebuggerUrl);
        if (page?.webSocketDebuggerUrl) return page.webSocketDebuggerUrl;
      }
    } catch {
      // retry
    }
    await Bun.sleep(120);
  }
  throw new Error("Timed out waiting for Chrome CDP endpoint");
}

class CDPClient {
  ws: WebSocket;
  nextId = 1;
  pending = new Map<number, { resolve: (v: unknown) => void; reject: (e: Error) => void }>();
  consoleErrors: string[] = [];
  pageErrors: string[] = [];
  failedRequests: Array<{ url: string; status: number }> = [];

  constructor(ws: WebSocket) {
    this.ws = ws;
    ws.addEventListener("message", (ev) => {
      const msg = JSON.parse(String(ev.data));
      if (msg.id && this.pending.has(msg.id)) {
        const p = this.pending.get(msg.id)!;
        this.pending.delete(msg.id);
        if (msg.error) p.reject(new Error(JSON.stringify(msg.error)));
        else p.resolve(msg.result);
        return;
      }
      if (msg.method === "Runtime.consoleAPICalled") {
        const t = msg.params?.type;
        if (t === "error") {
          const text = (msg.params?.args || [])
            .map((a: { value?: unknown; description?: string }) => a.value ?? a.description ?? "")
            .join(" ");
          this.consoleErrors.push(text.slice(0, 300));
        }
      } else if (msg.method === "Runtime.exceptionThrown") {
        const det = msg.params?.exceptionDetails;
        const text = det?.exception?.description || det?.text || "Uncaught exception";
        this.pageErrors.push(String(text).slice(0, 300));
      } else if (msg.method === "Network.responseReceived") {
        const status = Number(msg.params?.response?.status ?? 200);
        const url = String(msg.params?.response?.url ?? "");
        if (status >= 400 && !url.endsWith("/favicon.ico")) {
          this.failedRequests.push({ url, status });
        }
      }
    });
  }

  send(method: string, params: Record<string, unknown> = {}): Promise<any> {
    const id = this.nextId++;
    const { promise, resolve, reject } = Promise.withResolvers<any>();
    this.pending.set(id, { resolve, reject });
    this.ws.send(JSON.stringify({ id, method, params }));
    return promise;
  }

  async evalJs(expression: string): Promise<any> {
    const res = await this.send("Runtime.evaluate", {
      expression,
      returnByValue: true,
      awaitPromise: true,
    });
    return res?.result?.value;
  }
}

try {
  const wsUrl = await waitForWsUrl(debugPort);
  const ws = new WebSocket(wsUrl);
  const wsOpen = Promise.withResolvers<void>();
  ws.addEventListener("open", () => wsOpen.resolve(), { once: true });
  ws.addEventListener("error", (e) => wsOpen.reject(new Error(String(e))), { once: true });
  await wsOpen.promise;

  const cdp = new CDPClient(ws);
  await cdp.send("Page.enable");
  await cdp.send("Runtime.enable");
  await cdp.send("Network.enable");

  // Desktop viewport
  await cdp.send("Emulation.setDeviceMetricsOverride", {
    width: 1440,
    height: 900,
    deviceScaleFactor: 1,
    mobile: false,
  });

  await cdp.send("Page.navigate", { url: targetUrl });
  await Bun.sleep(1600);

  const desktopDom = await cdp.evalJs(`(() => {
    const bodyText = (document.body?.innerText || "").trim();
    const cs = getComputedStyle(document.body);
    let cssVars = 0;
    let mediaQueries = 0;
    let focusStyles = false;
    for (const sheet of Array.from(document.styleSheets || [])) {
      try {
        for (const rule of Array.from(sheet.cssRules || [])) {
          const txt = rule.cssText || "";
          const vars = txt.match(/--[a-zA-Z0-9_-]+\\s*:/g);
          if (vars) cssVars += vars.length;
          if (rule.type === CSSRule.MEDIA_RULE) mediaQueries++;
          if (txt.includes(":focus-visible") || txt.includes(":focus")) focusStyles = true;
        }
      } catch {}
    }
    const landmarks = document.querySelectorAll("main, header, nav, aside, section, footer").length;
    const ariaCount = document.querySelectorAll("[aria-label], [aria-live], [role]").length;
    const interactiveCount = document.querySelectorAll("button, input, select, textarea, a").length;
    const svgCount = document.querySelectorAll("svg").length;
    const overflowX = document.documentElement.scrollWidth > document.documentElement.clientWidth + 4;
    const stylesheets = document.querySelectorAll("link[rel='stylesheet'], style").length;
    return {
      title: document.title,
      textLength: bodyText.length,
      renderedExpected: ${JSON.stringify(expectedText || "")}
        ? bodyText.toLowerCase().includes(${JSON.stringify((expectedText || "").toLowerCase())})
        : bodyText.length > 40,
      fontFamily: cs.fontFamily,
      backgroundColor: cs.backgroundColor,
      color: cs.color,
      cssVars,
      mediaQueries,
      focusStyles,
      landmarks,
      ariaCount,
      interactiveCount,
      svg_count: svgCount,
      stylesheets,
      desktopOverflowX: overflowX,
      scrollWidth: document.documentElement.scrollWidth,
      clientWidth: document.documentElement.clientWidth,
    };
  })()`);

  let desktopShot = "";
  let mobileShot = "";
  if (screenshotsDir) {
    const shot = await cdp.send("Page.captureScreenshot", { format: "png" });
    if (shot?.data) {
      desktopShot = join(screenshotsDir, "desktop.png");
      writeFileSync(desktopShot, Buffer.from(shot.data, "base64"));
    }
  }

  // Mobile viewport check
  await cdp.send("Emulation.setDeviceMetricsOverride", {
    width: 390,
    height: 844,
    deviceScaleFactor: 2,
    mobile: true,
  });
  await Bun.sleep(450);

  const mobileMetrics = await cdp.evalJs(`(() => ({
    mobileOverflowX: document.documentElement.scrollWidth > document.documentElement.clientWidth + 6,
    mobileScrollWidth: document.documentElement.scrollWidth,
    mobileClientWidth: document.documentElement.clientWidth,
  }))()`);

  if (screenshotsDir) {
    const shotM = await cdp.send("Page.captureScreenshot", { format: "png" });
    if (shotM?.data) {
      mobileShot = join(screenshotsDir, "mobile.png");
      writeFileSync(mobileShot, Buffer.from(shotM.data, "base64"));
    }
  }

  ws.close();
  const out = {
    ok: true,
    rendered_expected_text: Boolean(desktopDom?.renderedExpected),
    console_errors: cdp.consoleErrors,
    page_errors: cdp.pageErrors,
    failed_requests: cdp.failedRequests,
    dom: { ...desktopDom, ...mobileMetrics },
    screenshots: { desktop: desktopShot, mobile: mobileShot },
  };
  console.log(JSON.stringify(out));
} catch (err) {
  console.log(JSON.stringify({ ok: false, error: String(err) }));
  process.exitCode = 1;
} finally {
  chromeProc.kill();
  try {
    await Bun.$`rm -rf ${userDataDir}`.quiet();
  } catch {}
}
