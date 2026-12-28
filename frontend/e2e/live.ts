import type { Page } from "@playwright/test";

// The live-camera transport of the build under test: run with NEXT_PUBLIC_LIVE_TRANSPORT=websocket
// against a build made with the same setting (the cloud build); unset for the default HTTP build.
export const socketTransport = process.env.NEXT_PUBLIC_LIVE_TRANSPORT === "websocket";

export type CameraMode = "detect" | "match" | "trained";
export type CameraResult = {
  detections: { label: string; score: number; track?: number | null }[];
  inference_ms: number;
  count?: number;
  embedding?: number[];
};

/**
 * Call `onResult` with every live-camera result of `mode` and its request-to-reply time: from the
 * per-frame HTTP responses, or from the WebSocket session's frames, whichever the build uses.
 * `onStart` receives the threshold the camera started with (the HTTP query or the start message).
 */
export async function watchCamera(
  page: Page, mode: CameraMode,
  onResult: (result: CameraResult, elapsedMs: number) => void,
  onStart: (threshold: number) => void = () => {},
) {
  if (!socketTransport) {
    let started = false;
    page.on("response", async response => {
      const url = new URL(response.url());
      if (url.pathname !== "/api/v1/live" || response.request().method() !== "POST" || !response.ok())
        return;
      if ((url.searchParams.get("mode") ?? "detect") !== mode) return;
      if (!started) {
        started = true;
        onStart(Number(url.searchParams.get("threshold")));
      }
      const result = await response.json();
      onResult(result, (await response.request().timing()).responseEnd);
    });
    return;
  }
  // The round trip is timed inside the page (Chromium does not reliably report binary frames sent
  // as a Blob to Playwright): WebSocket.send is wrapped before the camera opens its session, and
  // each result of a session of this mode is reported with the time since its frame was sent.
  // The client keeps one frame in flight, so the last binary frame sent is the one answered.
  const binding = "__viqCamera_" + mode;
  await page.exposeFunction(binding, (kind: string, payload: string, elapsed: number) => {
    const message = JSON.parse(payload);
    if (kind === "start") {
      onStart(message.confidence);
      return;
    }
    onResult({
      detections: message.detections.map((d: { track_id: number | null }) => ({ ...d, track: d.track_id })),
      inference_ms: message.timings.inference_ms,
      count: message.detections.length,
      embedding: message.embedding,
    }, elapsed);
  });
  await page.evaluate(([name, wanted]) => {
    type Tagged = WebSocket & { viqOurs?: boolean; viqSent?: number };
    const report = (window as unknown as Record<string, (k: string, p: string, e: number) => void>)[name];
    const send = WebSocket.prototype.send;
    WebSocket.prototype.send = function (this: Tagged, data) {
      if (typeof data === "string") {
        const message = JSON.parse(data);
        if (message.type === "start" && !message.track && (message.mode ?? "detect") === wanted) {
          this.viqOurs = true;
          report("start", data, 0);
          this.addEventListener("message", event => {
            if (typeof event.data !== "string") return;
            if (JSON.parse(event.data).type !== "result") return;
            const elapsed = this.viqSent === undefined ? 0 : performance.now() - this.viqSent;
            this.viqSent = undefined;
            report("result", event.data, elapsed);
          });
        }
      } else if (this.viqOurs) {
        this.viqSent = performance.now();
      }
      return send.call(this, data);
    };
  }, [binding, mode]);
}

/** Counts what reaches the server for live frames: HTTP frame requests and WebSocket sessions. */
export function countLiveTraffic(page: Page) {
  const traffic = { frames: 0, sockets: 0 };
  page.on("request", r => {
    if (r.method() === "POST" && new URL(r.url()).pathname === "/api/v1/live") traffic.frames++;
  });
  page.on("websocket", () => traffic.sockets++);
  return traffic;
}
