import { api, csrf, socketBase } from "./api";
import type { ClassVote } from "./liveMatch";
import type { Detection } from "./types";

/** How live camera frames reach the server: one HTTP request per frame (the default, as in local
 * Docker Compose), or one WebSocket session for every mode (a cloud build sets
 * NEXT_PUBLIC_LIVE_TRANSPORT=websocket). Tracking always uses the WebSocket. */
export const LIVE_TRANSPORT: "http" | "websocket" =
  process.env.NEXT_PUBLIC_LIVE_TRANSPORT === "websocket" ? "websocket" : "http";

export const LIVE_DETECTOR = "fasterrcnn-resnet50-fpn-v2";
export type CameraMode = "detect" | "match" | "trained";
export type LiveOptions = { track: true } | { track: false; mode: CameraMode };
export type LiveResult = {
  detections: Detection[];
  inference_ms: number;
  unique?: Record<string, number> | null;
  embedding?: number[];
  prediction?: ClassVote;
  unconfirmed?: number;
  /** Counts the sessions behind this sender: track numbers restart in a new session. */
  epoch: number;
};

type Result = {
  type: "result";
  seq: number;
  timings: { inference_ms: number };
  detections: (Detection & { track_id: number | null })[];
  unique: Record<string, number> | null;
  embedding?: number[];
  prediction?: ClassVote;
  unconfirmed?: number;
};
type Packet = Result | { type: "ready" | "stopped" } | { type: "loading"; stage?: string } |
  { type: "error"; message?: string; code: string; fatal?: boolean; seq?: number | null };
type Ticket = { ticket: string; subprotocol: string };

/** A live-session failure. `transient` ones (the connection or the worker went away) are retried
 * with a new session; the others (a time or usage limit, a missing model) are shown as they are. */
export class LiveError extends Error {
  constructor(message: string, readonly code: string, readonly transient: boolean) {
    super(message);
  }
}

const TRANSIENT = new Set(["worker_lost", "worker_timeout", "status_unavailable", "idle"]);
const RECONNECTS = 3;
const lost = () => new LiveError("The connection to the live service was lost.", "connection_lost", true);

type Connection = {
  send(frame: Blob, seq: number, threshold: number): Promise<Result>;
  close(): void;
};

async function connect(
  signal: AbortSignal, initial: number, progress: (message: string) => void, options: LiveOptions,
): Promise<Connection> {
  // A single-use ticket proves the session without cookies on the handshake (the socket may go
  // to the API's own address); it travels in the protocol list, never in the URL.
  const { ticket, subprotocol } = await api<Ticket>("/live/ws-ticket", { method: "POST", signal });
  const socket = new WebSocket(socketBase() + "/live/ws", [subprotocol, "ticket." + ticket]);
  let pending: {
    seq: number | null;
    resolve: (p: Packet) => void; reject: (e: Error) => void; extend: () => void;
  } | undefined;
  let failure: LiveError | undefined;
  let confidence = initial;
  // The first failure wins: a server error is followed by the socket closing.
  const settle = (error: LiveError) => {
    failure ??= error;
    pending?.reject(failure);
    pending = undefined;
  };
  const abort = () => {
    if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type: "stop" }));
    socket.close();
    settle(new LiveError("Live session stopped.", "stopped", false));
  };
  signal.addEventListener("abort", abort, { once: true });
  socket.onclose = socket.onerror = () => settle(lost());
  socket.onopen = () => socket.send(JSON.stringify({
    type: "start", model_key: LIVE_DETECTOR, target_fps: 6, confidence, csrf: csrf(),
    ...(options.track ? { track: true } : { track: false, mode: options.mode }),
  }));
  socket.onmessage = event => {
    const packet: Packet = JSON.parse(event.data);
    if (packet.type === "loading") {
      // The server is loading the model or starting an on-demand runtime: keep waiting.
      if ("stage" in packet && packet.stage === "starting")
        progress("Starting the inference service… this can take up to three minutes.");
      pending?.extend();
      return;
    }
    if (packet.type === "error") {
      const error = new LiveError(packet.message || packet.code, packet.code, TRANSIENT.has(packet.code));
      if (packet.fatal !== false) settle(error);
      // A rejected frame fails only that frame; notices about other messages are not errors.
      else if (pending && packet.seq != null && packet.seq === pending.seq) pending.reject(error);
      return;
    }
    if (packet.type === "ready" || packet.type === "result") pending?.resolve(packet);
    else settle(lost());
  };
  function receive(seq: number | null) {
    return new Promise<Packet>((resolve, reject) => {
      if (failure) return reject(failure);
      if (signal.aborted || socket.readyState >= WebSocket.CLOSING) return reject(lost());
      const expire = () => window.setTimeout(
        () => settle(new LiveError("The live service did not answer in time.", "timeout", true)), 45000);
      let timer = expire();
      pending = {
        seq,
        resolve: p => { clearTimeout(timer); pending = undefined; resolve(p); },
        reject: e => { clearTimeout(timer); pending = undefined; reject(e); },
        extend: () => { clearTimeout(timer); timer = expire(); },
      };
    });
  }
  const close = () => {
    signal.removeEventListener("abort", abort);
    socket.onclose = socket.onerror = socket.onmessage = null;
    if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type: "stop" }));
    if (socket.readyState <= WebSocket.OPEN) socket.close();
  };
  try {
    if ((await receive(null)).type !== "ready") throw lost();
  } catch (error) {
    close();
    throw error;
  }
  return {
    close,
    async send(frame, seq, threshold) {
      if (failure) throw failure;
      if (threshold !== confidence) {
        confidence = threshold;
        socket.send(JSON.stringify({ type: "config", confidence }));
      }
      const header = new ArrayBuffer(4);
      new DataView(header).setUint32(0, seq);
      const reply = receive(seq);
      socket.send(new Blob([header, frame]));
      const packet = await reply;
      if (packet.type !== "result" || packet.seq !== seq) throw lost();
      return packet;
    },
  };
}

function pause(ms: number, signal: AbortSignal) {
  return new Promise<void>((resolve, reject) => {
    const timer = window.setTimeout(resolve, ms);
    signal.addEventListener("abort", () => {
      window.clearTimeout(timer);
      reject(new DOMException("Aborted", "AbortError"));
    }, { once: true });
  });
}

/**
 * Open a live session and return a function that sends one frame and resolves with its result.
 * One frame is in flight at a time (the caller awaits each), so results arrive in order. If the
 * connection or the worker goes away, the frame is retried on a new session (a fresh single-use
 * ticket) up to three times with a growing pause; limits and missing models are not retried.
 */
export async function openLive(
  signal: AbortSignal, initial: number, progress: (message: string) => void, options: LiveOptions,
) {
  let connection: Connection | null = await connect(signal, initial, progress, options);
  let epoch = 0;
  return async (frame: Blob, seq: number, threshold: number): Promise<LiveResult> => {
    for (let attempt = 0; ; attempt++) {
      try {
        connection ??= await connect(signal, threshold, progress, options);
        const packet = await connection.send(frame, seq, threshold);
        return {
          detections: packet.detections.map(({ track_id, ...d }) => ({ ...d, track: track_id ?? undefined })),
          inference_ms: packet.timings.inference_ms,
          unique: packet.unique,
          embedding: packet.embedding,
          prediction: packet.prediction,
          unconfirmed: packet.unconfirmed,
          epoch,
        };
      } catch (error) {
        connection?.close();
        connection = null;
        if (signal.aborted || !(error instanceof LiveError) || !error.transient || attempt >= RECONNECTS)
          throw error;
        epoch++;
        progress("Connection interrupted · reconnecting (" + (attempt + 1) + " of " + RECONNECTS + ")…");
        await pause(1000 * 2 ** attempt, signal);
      }
    }
  };
}
