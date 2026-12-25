import { API, csrf } from "./api";
import type { Detection } from "./types";

type Result = {
  type: "result";
  seq: number;
  timings: { inference_ms: number };
  detections: (Detection & { track_id: number | null })[];
  unique: Record<string, number>;
};
type Packet = Result | { type: "ready" | "loading" | "stopped" } |
  { type: "error"; message?: string; code: string };

export async function openTracking(signal: AbortSignal, initial: number) {
  const url = new URL(API + "/live/ws");
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  const socket = new WebSocket(url);
  let pending: { resolve: (p: Packet) => void; reject: (e: Error) => void } | undefined;
  let confidence = initial;
  const fail = () => pending?.reject(new Error("Tracking session closed"));
  signal.addEventListener("abort", () => {
    if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type: "stop" }));
    socket.close();
    fail();
  }, { once: true });
  socket.onclose = socket.onerror = fail;
  socket.onopen = () => socket.send(JSON.stringify({
    type: "start", track: true, model_key: "fasterrcnn-resnet50-fpn-v2",
    target_fps: 6, confidence, csrf: csrf(),
  }));
  socket.onmessage = event => {
    const packet: Packet = JSON.parse(event.data);
    if (packet.type === "loading") return;
    if (packet.type === "error") pending?.reject(new Error(packet.message || packet.code));
    else if (packet.type === "ready" || packet.type === "result") pending?.resolve(packet);
    else fail();
  };
  function receive() {
    return new Promise<Packet>((resolve, reject) => {
      if (signal.aborted || socket.readyState >= WebSocket.CLOSING)
        return reject(new Error("Tracking interrupted"));
      const timer = window.setTimeout(() => reject(new Error("Tracking timed out")), 45000);
      pending = {
        resolve: p => { clearTimeout(timer); resolve(p); },
        reject: e => { clearTimeout(timer); reject(e); },
      };
    });
  }
  if ((await receive()).type !== "ready") throw new Error("Tracking could not start");
  return async (frame: Blob, seq: number, threshold: number) => {
    if (threshold !== confidence) {
      confidence = threshold;
      socket.send(JSON.stringify({ type: "config", confidence }));
    }
    const header = new ArrayBuffer(4);
    new DataView(header).setUint32(0, seq);
    socket.send(new Blob([header, frame]));
    const packet = await receive();
    if (packet.type !== "result" || packet.seq !== seq) throw new Error("Unexpected tracking response");
    return {
      detections: packet.detections.map(d => ({ ...d, track: d.track_id ?? undefined })),
      inference_ms: packet.timings.inference_ms,
      unique: packet.unique,
    };
  };
}
