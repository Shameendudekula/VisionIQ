"use client";
import { useEffect, useId, useRef, useState } from "react";
import type { Job, Detection } from "@/lib/types";
import { API } from "@/lib/api";
async function draw(canvas: HTMLCanvasElement, job: Job, index: number, filter: string, signal: AbortSignal) {
  const image = new Image();
  image.crossOrigin = "use-credentials";
  image.src = API + "/media/" + job.media_id + "/frames/" + index;
  await image.decode();
  if (signal.aborted)
    return;
  const result = job.result!, frame = result.frames![index];
  if (canvas.width !== image.width || canvas.height !== image.height) {
    canvas.width = image.width;
    canvas.height = image.height;
  }
  const ctx = canvas.getContext("2d")!;
  ctx.drawImage(image, 0, 0);
  ctx.strokeStyle = "#00ffd5";
  ctx.lineWidth = 3;
  ctx.font = "bold 15px system-ui";
  for (const d of frame.detections.filter((x: Detection) => !filter || x.label === filter)) {
    const [x, y, right, bottom] = d.box;
    ctx.strokeRect(x, y, right - x, bottom - y);
    const label = [d.track ? "#" + d.track : "", d.label, (d.score * 100).toFixed(1) + "%"].join(" ");
    ctx.fillStyle = "#08241b";
    ctx.fillRect(x, y, ctx.measureText(label).width + 8, 23);
    ctx.fillStyle = "white";
    ctx.fillText(label, x + 3, y + 17);
    if (d.track) {
      ctx.beginPath();
      for (const [t, a, b] of result.tracks![d.track].points)
        if (t <= frame.time)
          ctx.lineTo(a, b);
      ctx.stroke();
    }
  }
}
export default function Clip({ job, filter, index }: {
  job: Job;
  filter: string;
  index: number;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [width, setWidth] = useState(0);
  const uid = useId();
  const [position, move] = useState(50);
  const line = width * position / 100;
  let left = 0, right = 0;
  for (const track of Object.values(job.result?.tracks || {})) {
    if (filter && filter !== track.label) continue;
    let previous = 0;
    for (const [, x] of track.points) {
      const side = Math.sign(x - line);
      if (!side) continue;
      if (previous < 0 && side > 0) right++;
      if (previous > 0 && side < 0) left++;
      previous = side;
    }
  }
  const [busy, wait] = useState(false), [error, fail] = useState(""), [url, set] = useState("");
  const controller = useRef<AbortController | null>(null);
  useEffect(() => {
    const c = new AbortController();
    const canvas = ref.current!;
    draw(canvas, job, index, filter, c.signal).then(() => {
      if (!c.signal.aborted) setWidth(canvas.width);
    }).catch(() => { if (!c.signal.aborted) fail("Unable to load frame"); });
    return () => c.abort();
  }, [job, index, filter]);
  useEffect(() => () => {
    controller.current?.abort(); if (url)
      URL.revokeObjectURL(url);
  }, [url]);
  async function encode() {
    wait(true);
    fail("");
    const canvas = document.createElement("canvas"), frames = job.result!.frames!;
    const c = new AbortController();
    controller.current = c;
    let stream: MediaStream | undefined;
    try {
      await draw(canvas, job, 0, filter, c.signal);
      stream = canvas.captureStream(12);
      const recorder = new MediaRecorder(stream, { mimeType: "video/webm;codecs=vp8" });
      const chunks: Blob[] = [];
      recorder.ondataavailable = e => chunks.push(e.data);
      const done = new Promise<void>((resolve, reject) => { recorder.onstop = () => resolve(); recorder.onerror = () => reject(Error("Recording failed")); });
      recorder.start();
      for (let i = 0; i < frames.length && !c.signal.aborted; i++) {
        const next = frames[i+1]?.time ?? job.result!.duration ?? frames[i].time + 1;
        const interval = (next - frames[i].time)*1000;
        const start = performance.now();
        await draw(canvas, job, i, filter, c.signal);
        await new Promise(resolve => setTimeout(resolve, Math.max(1, interval - performance.now() + start)));
      }
      recorder.stop();
      await done;
      if (!c.signal.aborted)
        set(URL.createObjectURL(new Blob(chunks, { type: "video/webm" })));
    }
    catch {
      fail("WebM encoding failed. Try Chromium or use the GIF export.");
    }
    finally {
      stream?.getTracks().forEach(t => t.stop());
      wait(false);
    }
  }
  return <div className="stack">
    <div style={{position:"relative"}}>
      <canvas ref={ref} aria-label="Timeline frame" style={{display:"block",width:"100%"}} />
      {job.task==="tracking" && <span aria-hidden style={{position:"absolute",top:0,bottom:0,left:position+"%",borderLeft:"2px dashed #ffcd52",pointerEvents:"none"}} />}
    </div>
    {job.task==="tracking" && width>0 && <>
      <label>Counting line · {position}%<input className="input" id={uid + "line"} name="counting_line" type="range" min={1} max={99} value={position} onChange={e=>move(+e.target.value)}/></label>
      <p>Crossings across the clip · {left} left · {right} right</p>
      <p>Each ID links detections across frames. Counts use consecutive observed centres. Occlusion, sparse sampling or ID switches can change the count. The line appears only in this preview.</p>
    </>}
    <button className="btn btn-secondary" disabled={busy} onClick={encode}>
      {busy ? "Encoding in real time…" : "Create annotated WebM"}
    </button>
    {url && <><video controls src={url} /><a href={url} download={"run-" + job.id + ".webm"}>Save WebM</a></>}
    {error && <p role="alert">{error}</p>}
  </div>;
}
