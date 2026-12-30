"use client";
import Link from "next/link";
import { CameraOff, ScanLine, Video, Square, Focus, Cuboid, SlidersHorizontal } from "lucide-react";
import ItemMatcher, {type Crop} from "@/components/ItemMatcher";
import {stableBoxes} from "@/lib/liveMatch";
import { LIVE_DETECTOR, LIVE_TRANSPORT, openLive, type LiveResult } from "@/lib/channel";
import { ensureRuntime } from "@/lib/runtime";
import Shell from "@/components/Shell";
import { boxes } from "@/components/Results";
import { api } from "@/lib/api";
import { useEffect, useRef, useState } from "react";
import type { Detection, Model } from "@/lib/types";
type Workers = {
  status_available: boolean;
  workers: {role: string; models: {key: string; weights: string; error: string | null}[]}[];
};

// Over the WebSocket every mode is served by the live worker, which reports the detector.
const socketRole = (tracking: boolean) => tracking || LIVE_TRANSPORT === "websocket";

async function checkLive(matching: boolean, tracking: boolean, trained: boolean, signal: AbortSignal) {
  const key = matching ? "resnet50" : LIVE_DETECTOR;
  const name = matching ? "ResNet-50" : "Faster R-CNN";
  const [models, report] = await Promise.all([
    api<Model[]>("/models", {signal, cache: "no-store"}),
    api<Workers>("/system/workers", {signal, cache: "no-store"})
  ]);
  if (!models.some(m => m.id === key && m.weights_cached))
    throw Error(name + " is missing or failed verification. Restore the approved checkpoint and retry.");
  if (trained && !models.some(m => m.id === key && m.trained_labels?.length))
    throw Error("The generated training data is unavailable. Try Detect common objects.");
  const role = socketRole(tracking) ? "live" : "frame";
  const workerKey = role === "live" ? LIVE_DETECTOR : key;
  const workerReady = report.status_available && report.workers.some(w =>
    w.role === role && w.models.some(m => m.key === workerKey && m.weights === "verified" && !m.error)
  );
  if (!workerReady)
    throw Error((tracking ? "Tracking" : "Live inference") + " is unavailable. Check the worker in Model Lab and retry.");
}

function Viewfinder({output, pending}: {output?: boolean; pending: boolean}) {
  const Icon = output ? ScanLine : pending ? Video : CameraOff;
  return <div className="viewfinder" data-pending={pending}>
    <span className="focus-ring" aria-hidden="true"><Icon size={28} /></span>
    <span>{output ? (pending ? "Waiting for first result…" : "Waiting for frames") :
      (pending ? "Preparing camera…" : "Camera is off")}</span>
  </div>;
}

function SupportedLabels({trained}: {trained: boolean}) {
  const [labels, setLabels] = useState<string[]>([]);
  const [failed, fail] = useState(false);
  useEffect(() => {
    if (trained) {
      api<Model[]>("/models").then(data => {
        const labels = data.find(model => model.trained_labels)?.trained_labels;
        if (labels?.length) setLabels(labels);
        else fail(true);
      }).catch(() => fail(true));
      return;
    }
    api<{class_names: string[]}>("/models/fasterrcnn-resnet50-fpn-v2")
      .then(data => setLabels(data.class_names.filter(Boolean))).catch(() => fail(true));
  }, [trained]);
  return <details>
    <summary>Supported labels{labels.length ? " (" + labels.length + ")" : ""}</summary>
    <p>{failed ? (trained ? "Trained labels unavailable." : "Could not load the model catalogue.") : labels.join(", ")}</p>
  </details>;
}

function Camera() {
  const video = useRef<HTMLVideoElement>(null),
    canvas = useRef<HTMLCanvasElement>(null),
    control = useRef<AbortController | null>(null),
    threshold = useRef(.75);
  const [mode, setMode] = useState<"detect" | "match" | "trained">("detect");
  const matching = mode === "match";
  const trained = mode === "trained";
  function choose(next: typeof mode) {
    stop("Stopped");
    setServiceIssue(false);
    track(false);
    setMode(next);
  }
  const [crop, setCrop] = useState<Crop>();
  const [closeUp, setCloseUp] = useState(false);
  const [steady, stabilize] = useState(true);
  const [tracking, track] = useState(false);
  const [unique, totals] = useState<Record<string, number>>({});
  const [value, set] = useState(.75),
    [status, notify] = useState("Stopped"),
    [active, start] = useState(false),
    [cameras, list] = useState<MediaDeviceInfo[]>([]),
    [device, select] = useState(""),
    [detections, show] = useState<Detection[]>([]);
  const [preview, setPreview] = useState(false);
  const [unconfirmed, setUnconfirmed] = useState(false);
  const [processed, setProcessed] = useState(false);
  const [serviceIssue, setServiceIssue] = useState(false);

  function stop(text: string) {
    control.current?.abort();
    control.current = null;
    notify(text);
    start(false);
    setPreview(false);
    setProcessed(false);
    setUnconfirmed(false);
    setCrop(undefined);
    show([]);
    totals({});
    const target = canvas.current;
    if (target) target.getContext("2d")?.clearRect(0, 0, target.width, target.height);
  }

  useEffect(() => {
    const close = () => stop("Stopped");
    window.addEventListener("pagehide", close);
    return () => {
      window.removeEventListener("pagehide", close);
      control.current?.abort();
    };
  }, []);

  async function connect() {
    if (control.current) return;
    const c = new AbortController();
    control.current = c;
    const { signal } = c;
    setServiceIssue(false);
    start(true);
    notify("Checking model and worker…");
    let openingDevice = false;
    try {
      // A cloud deployment may have scaled inference to zero: start it and say so.
      await ensureRuntime(socketRole(tracking) ? "live" : "frame", signal, notify);
      await checkLive(matching, tracking, trained, signal);
      if (signal.aborted) return;
      openingDevice = true;
      notify("Requesting camera…");
      if (!navigator.mediaDevices)
        throw Error("Camera access requires HTTPS or localhost.");
      const stream = await navigator.mediaDevices.getUserMedia({ video: device ? { deviceId: { exact: device } } : true });
      const close = () => stream.getTracks().forEach(t => t.stop());
      if (signal.aborted) {
        close();
        return;
      }
      signal.addEventListener("abort", close);
      stream.getVideoTracks()[0].onended = () => {
        if (!signal.aborted)
          stop("Camera disconnected. Reconnect to resume.");
      };
      const v = video.current!;
      v.srcObject = stream;
      await v.play();
      const devices = await navigator.mediaDevices.enumerateDevices();
      if (signal.aborted) return;
      openingDevice = false;
      setPreview(true);
      list(devices.filter(d => d.kind === "videoinput"));
      select(stream.getVideoTracks()[0].getSettings().deviceId || "");
      notify("Connected · waiting for inference");
      const frame = document.createElement("canvas");
      const scale = Math.min(1, 480 / v.videoWidth, 360 / v.videoHeight);
      const side = Math.floor(Math.min(v.videoWidth, v.videoHeight) * (closeUp ? .75 : 1));
      frame.width = matching ? Math.min(side, 320) : Math.floor(v.videoWidth * scale);
      frame.height = matching ? frame.width : Math.floor(v.videoHeight * scale);
      let previous: Detection[] = [];
      let priorThreshold = threshold.current;
      // Track numbers restart when a dropped connection is replaced: count them per session.
      const seen = new Map<string, Set<string>>();
      const send = tracking ? await openLive(signal, threshold.current, notify, {track: true}) :
        LIVE_TRANSPORT === "websocket" ?
          await openLive(signal, trained ? 0 : threshold.current, notify, {track: false, mode}) : null;
      let count = 0;
      const begin = performance.now();
      while (!signal.aborted) {
        const tick = performance.now();
        const source = frame.getContext("2d")!;
        if (matching) {
          source.drawImage(v, (v.videoWidth-side)/2, (v.videoHeight-side)/2, side, side,
            0, 0, frame.width, frame.height);
        } else source.drawImage(v, 0, 0, frame.width, frame.height);
        const data = new FormData();
        const blob = await new Promise<Blob | null>(resolve => frame.toBlob(resolve, "image/jpeg", .82));
        if (signal.aborted) return;
        if (!blob)
          throw Error("Frame encoding failed");
        data.append("file", blob, "frame.jpg");
        const cutoff = trained ? 0 : threshold.current;
        const result: Partial<LiveResult> & {inference_ms: number} =
          send ? await send(blob, count, cutoff) :
            await api("/live?threshold=" + cutoff + (mode === "detect" ? "" : "&mode=" + mode),
              {method: "POST", body: data, signal});
        if (signal.aborted)
          return;
        const target = canvas.current!;
        target.width = frame.width;
        target.height = frame.height;
        const ctx = target.getContext("2d")!;
        ctx.drawImage(frame, 0, 0);
        if (matching) {
          const vector = result.embedding;
          if (!vector || vector.length !== 2048 || !vector.every(Number.isFinite))
            throw Error("No usable item descriptor.");
          setCrop(last => ({vector, previous: last?.vector,
            prediction: result.prediction, priorPrediction: last?.prediction}));
        } else {
          const current = (result.detections ?? []).filter(d => trained || d.score >= threshold.current);
          if (priorThreshold !== cutoff) previous = [];
          const visible = steady ? stableBoxes(previous, current) : current;
          priorThreshold = cutoff;
          previous = current;
          boxes(visible, ctx, !trained);
          show(visible);
          setUnconfirmed(Boolean(result.unconfirmed));
          if (tracking) {
            for (const d of visible) {
              if (d.track == null) continue;
              const ids = seen.get(d.label) ?? new Set<string>();
              ids.add((result.epoch ?? 0) + ":" + d.track);
              seen.set(d.label, ids);
            }
            totals(Object.fromEntries(Array.from(seen, ([name, ids]) => [name, ids.size])));
          }
        }
        if (!count) setProcessed(true);
        notify("Connected · " + (++count * 1000 / (performance.now() - begin)).toFixed(2) + " FPS · " + result.inference_ms.toFixed(1) + " ms inference · " + (performance.now()-tick).toFixed(0) + " ms end to end");
        await new Promise(resolve => setTimeout(resolve, Math.max(0, 130 - (performance.now() - tick))));
      }
    }
    catch (e) {
      if (signal.aborted) return;
      const message = (e as Error).message;
      if (openingDevice) {
        stop(message + " Check the camera and its permissions, then reconnect.");
      } else {
        setServiceIssue(true);
        stop(message === "Failed to fetch" ? "Cannot reach VisionIQ. Check the server and retry." : message);
      }
    }
  }

  return <div className="stack live-studio">
    <div className="row studio-title">
      <h1 className="page-title">Live detection</h1>
      <div className="task-choice" role="group" aria-label="Detection mode">
        <button className="btn" aria-pressed={mode === "detect"} disabled={active}
          onClick={() => choose("detect")}>
          <Focus aria-hidden="true" size={17} />Detect common objects
        </button>
        <button className="btn" aria-pressed={trained} disabled={active}
          onClick={() => choose("trained")}>
          <ScanLine aria-hidden="true" size={17} />Trained objects
        </button>
        <button className="btn" aria-pressed={matching} disabled={active}
          onClick={() => choose("match")}>
          <Cuboid aria-hidden="true" size={17} />Match my items
        </button>
      </div>
    </div>
    <p>Starting the camera sends {matching ?
      (closeUp ? "the center square at 75% of the shorter side" : "the largest centered square in the preview") : "JPEG frames"} to the server.
      Frames stay out of your job history. Stop to release the camera.</p>
    {trained && <p className="item-guidance">Experimental · 84 categories trained on generated drawings.
      Real objects may be missed or misidentified. Use Detect common objects for everyday camera use.</p>}
    {!active && !trained && <p className="item-guidance">{matching ?
      "After starting, enter one name below the preview. Try sunscreen directly or save three views of your headset." :
      "The detector knows 80 categories. For personal items such as sunscreen or a headset, choose Match my items."}</p>}
    <section className="panel studio-console" aria-label="Camera and results">
      <div className="row studio-action">
        <div>
          <p role="status" data-running={processed} data-issue={serviceIssue}
            aria-live={processed ? "off" : "polite"}>{status}</p>
          {serviceIssue && <Link href="/models">Open Model Lab</Link>}
        </div>
        <button className={active ? "btn btn-danger" : "btn"} onClick={() => active ? stop("Stopped") : connect()}>
          {active ? <Square size={16} aria-hidden="true"/> : <Video size={18} aria-hidden="true"/>}
          {active ? "Stop camera" : "Start camera"}
        </button>
      </div>
      <div className="studio-monitors">
        <div>
          <h2 className="lab-heading"><Video size={17} aria-hidden="true"/>Camera preview</h2>
          <div className="studio-preview" data-ready={preview}>
            <video muted playsInline ref={video} />
            {!preview && <Viewfinder pending={active} />}
          </div>
        </div>
        <div>
          <h2 className="lab-heading"><ScanLine size={17} aria-hidden="true"/>
            {matching ? "Center view for comparison" : "Latest processed frame"}</h2>
          <div className="studio-preview" data-ready={processed}>
            <canvas ref={canvas} />
            {!processed && <Viewfinder output pending={active} />}
          </div>
        </div>
      </div>
      {!matching && unconfirmed && <p className="item-guidance">
        A label could not be confirmed. Stop the camera and choose Match my items to check it by name.
      </p>}
      {!matching && processed && <div className="studio-results">
        {!detections.length && <span>No clear detection.</span>}
        {detections.map((d, i) => <span className="result-tag" key={d.label + "-" + (d.track ?? i)}>
          {d.track != null && "#"+d.track+" · "}{d.label} {!trained && <b>{(100 * d.score).toFixed(1)}%</b>}
        </span>)}
      </div>}
      {tracking && processed && <p>Unique tracks this session · {Object.entries(unique).map(([name,n])=>name+" "+n).join(", ") || "Waiting for objects"}</p>}
    </section>
    {matching && active && crop && <ItemMatcher crop={crop} />}
    <section className="panel live-controls" key={mode}>
      <div className="row">
        <h2 className="lab-heading"><SlidersHorizontal aria-hidden="true" size={18}/>Camera settings</h2>
        <span className="studio-model">{matching ? "ResNet-50" : "Faster R-CNN"}</span>
      </div>
      <div className="columns">
        <label>Camera<select disabled={active} className="input" id="live-camera" name="camera" value={device} onChange={e => select(e.target.value)}>
          <option value="">Default</option>
          {cameras.map(d => <option key={d.deviceId} value={d.deviceId}>{d.label}</option>)}
        </select>
        </label>
        {mode === "detect" && <label>Minimum detection score · {value.toFixed(2)}
          <input
            className="input"
            id="live-min-score"
            name="min_score"
            type="range"
            min={tracking ? .05 : 0}
            max={tracking ? .95 : 1}
            step={.01}
            value={value}
            onChange={e => set(threshold.current = +e.target.value)} />
        </label>}
      </div>
      {matching ? <>
        <label className="row"><input type="checkbox" id="live-close-up" name="close_up" checked={closeUp} disabled={active}
          onChange={event => setCloseUp(event.target.checked)} />Use a tighter center crop (75%)</label>
        <p>Leave some space around the item. If the named check is uncertain, try examples.
          Stopping clears your examples.</p>
      </> : <>
        <div className="studio-options">
          <label className="row"><input type="checkbox" id="live-steady" name="require_consecutive" disabled={active} checked={steady}
            onChange={e => stabilize(e.target.checked)} />Require two consecutive detections</label>
          {!trained && <label className="row"><input type="checkbox" id="live-tracking" name="track_objects" disabled={active} checked={tracking} onChange={e => {
            track(e.target.checked);
            if (e.target.checked) set(threshold.current = Math.min(.95, Math.max(.05, value)));
          }} />Track objects across frames</label>}
        </div>
        {trained ? <p>Only regions above the validation threshold are labelled. Scores are hidden because they are uncalibrated.</p> : <p>ResNet-50 double-checks book and hair dryer labels. Uncertain labels may be hidden.
          Scores can still be high for the wrong object.</p>}
        <SupportedLabels trained={trained} />
      </>}
    </section>
    <details className="studio-details"><summary>Frame handling and timeouts</summary>
      <p>{LIVE_TRANSPORT === "websocket" ?
        "Frames travel over one private WebSocket session per camera, one frame at a time. A dropped connection is retried up to three times. Sessions end after a minute without frames and at the deployment's time limit." :
        "Redis expires pending HTTP frames in 10 seconds. Tracking uses a private WebSocket queue with a 90-second inactivity limit."}</p>
    </details>
  </div>;
}
export default function Live() { return <Shell><Camera /></Shell>; }
