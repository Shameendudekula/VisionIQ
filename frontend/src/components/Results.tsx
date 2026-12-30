"use client";
import Clip from "./Clip";
import PrivateImage from "./PrivateImage";
import { useEffect, useId, useRef, useState } from "react";
import type { Job, Result, Detection } from "@/lib/types";
import { API } from "@/lib/api";
function Predictions({ result }: {
  result: Result;
}) {
  return <ol>
    {result.predictions?.map(p => <li className="row" key={p.label}>
      <span>{p.label}</span>
      <progress max={1} value={p.score} />
      {(p.score * 100).toFixed(2)}%</li>)}
  </ol>;
}
function Mask({ src, color }: {
  src: string;
  color?: string;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const img = new Image();
    img.crossOrigin = "use-credentials";
    img.onload = () => {
      const canvas = ref.current;
      if (!canvas)
        return;
      canvas.width = img.width;
      canvas.height = img.height;
      const ctx = canvas.getContext("2d")!;
      ctx.drawImage(img, 0, 0);
      if (color) {
        const pixels = ctx.getImageData(0, 0, img.width, img.height),
          d = pixels.data,
          key = parseInt(color.slice(1), 16);
        for (let i = 0; i < d.length; i += 4)
          if (((d[i] << 16) | (d[i + 1] << 8) | d[i + 2]) !== key)
            d[i + 3] = 0;
        ctx.putImageData(pixels, 0, 0);
      }
    };
    img.src = src;
    return () => { img.onload = null; };
  }, [src, color]);
  return <canvas aria-label="Region mask" ref={ref} />;
}
export function boxes(items: Detection[], ctx: CanvasRenderingContext2D, showScore = true) {
  ctx.lineWidth = 3;
  ctx.strokeStyle = "#00ffd5";
  ctx.font = "bold 16px system-ui";
  for (const d of items) {
    const [x, y, r, b] = d.box;
    ctx.strokeRect(x, y, r - x, b - y);
    ctx.fillStyle = "#08241b";
    const label = (d.track == null ? "" : "#"+d.track+" ") + d.label + (showScore ? " " + (100 * d.score).toFixed(1) + "%" : "");
    ctx.fillRect(x, y, ctx.measureText(label).width + 8, 22);
    ctx.fillStyle = "white";
    ctx.fillText(label, x + 4, y + 17);
  }
}
function Filtered({ src, items }: {
  src: string;
  items: Detection[];
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const img = new Image(); img.onload = () => {
      const canvas = ref.current; if (!canvas)
        return; canvas.width = img.width; canvas.height = img.height; const ctx = canvas.getContext("2d")!; ctx.drawImage(img, 0, 0); boxes(items, ctx);
    }; img.src = src; return () => { img.onload = null; };
  }, [src, items]);
  return <canvas aria-label="Detected objects" ref={ref} />;
}
function exportDetections(job:Job) {
  const csv = ["seconds,label,confidence,x1,y1,x2,y2,track_id"];
  const frames = job.result?.frames ?? [{time:0,detections:job.result?.detections || []}];
  for (const frame of frames) {
    for (const d of frame.detections) {
      const safe = /^[\s]*[=+@-]/.test(d.label) ? "'"+d.label : d.label;
      csv.push([frame.time,'"'+safe.replaceAll('"','""')+'"',d.score,...d.box,d.track??""].join(","));
    }
  }
  const url=URL.createObjectURL(new Blob([csv.join("\r\n")],{type:"text/csv;charset=utf-8"}));
  const link=document.createElement("a");
  link.href=url;
  link.download="detections-"+job.id+".csv";
  link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}
export default function Results({ job }: {
  job: Job;
}) {
  const [filter, set] = useState(""), [opacity, fade] = useState(.6), [index, seek] = useState(0);
  const uid = useId();
  const r = job.result!,
    original = API + "/media/" + job.media_id + "/source",
    artifact = API + "/jobs/" + job.id + "/annotated";
  if(job.task==="anomaly_fit") return <section className="panel stack">
    <h2>Reference calibration</h2>
    <p>{r.scores?.length} images · P95 {r.p95?.toFixed(3)} · threshold {r.threshold?.toFixed(2)}</p>
    <p>{r.scores?.map(score=>score.toFixed(3)).join(" · ")}</p>
    <a className="btn btn-secondary" href={API+"/analyses/"+job.id+"/export"}>Export calibration JSON</a>
  </section>;
  const all = r.detections || r.frames?.flatMap(f => f.detections) || [];
  const labels = Array.from(new Set(all.map(d => d.label)));
  const shown = (r.detections || r.frames?.[index].detections || []).filter(d => !filter || d.label === filter);
  return <div className="stack">
    <div className="row">
      <a
        className="btn btn-secondary"
        href={"data:application/json;charset=utf-8," + encodeURIComponent(JSON.stringify(job, null, 2))}
        download={"analysis-" + job.id + ".json"}>Export JSON</a>
      {(r.detections || r.frames) && <button className="btn btn-secondary" onClick={()=>exportDetections(job)}>Export all detections CSV</button>}
      {job.annotated_available && <a className="btn" href={artifact}>Download {r.frames ? "animation" : r.regions ? "mask" : "annotation"}
      </a>}
    </div>
    {r.inference_ms != null && <p>Preprocessing {r.pre_ms?.toFixed(1)} ms · Inference {r.inference_ms.toFixed(1)} ms · Postprocessing {r.post_ms?.toFixed(1)} ms</p>}
    {r.detections && <p>{labels.map(label=>label+" × "+all.filter(d=>d.label===label).length).join(" · ") || "No detections"}</p>}
    {labels.length > 0 && <label>Filter classes<select className="input" id={uid + "classes"} name="class_filter" value={filter} onChange={e => set(e.target.value)}>
      <option value="">All classes</option>
      {labels.map(x => <option key={x}>{x}</option>)}
    </select>
    </label>}
    {r.regions && <div className="columns">
      <label>Region<select className="input" id={uid + "region"} name="region_filter" value={filter} onChange={e => set(e.target.value)}>
        <option value="">All regions</option>
        {r.regions.map(p => <option key={p.color} value={p.color}>{p.label} · {p.pixels} pixels</option>)}
      </select>
      </label>
      <label>Mask opacity · {Math.round(opacity * 100)}%<input
        className="input"
        id={uid + "opacity"}
        name="mask_opacity"
        type="range"
        min={0}
        step={.01}
        max={1}
        value={opacity}
        onChange={e => fade(+e.target.value)} />
      </label>
    </div>}
    <div className="columns">
      {!r.frames && <figure className="panel">
        <figcaption>Original</figcaption>
        <PrivateImage src={original} alt="Original" />
      </figure>}
      {job.annotated_available && <figure className="panel">
        <figcaption>
          {r.frames ? "Sampled playback" : r.regions ? "Overlay" : r.score != null ? "Deviation heatmap" : "Detections"}
        </figcaption>
        {r.regions ? <div className="overlay">
          <PrivateImage src={original} alt="Source" />
          <div style={{ opacity }}><Mask src={artifact + "?download=false"} color={filter} /></div>
        </div> : r.detections ? <Filtered src={original} items={shown} /> : <PrivateImage src={artifact + "?download=false"} alt="Annotated output" />}
      </figure>}
      {r.predictions && <section aria-label="Classification results" className="panel">
        <h2>Top {r.predictions.length} predictions</h2>
        <Predictions result={r} />
      </section>}
      {r.frames && <section className="panel stack">
        <h2>Detection timeline</h2>
        <Clip key={filter} job={job} filter={filter} index={index} />
        <p>
          {Object.entries(r.counts || {}).map(([name, n]) => name + " × " + n).join(" · ") || "No detections"}
        </p>
        <label>Frame {index + 1} · {r.frames[index].time.toFixed(2)} s<input
          className="input"
          id={uid + "frame"}
          name="frame"
          type="range"
          min={0}
          max={r.frames.length - 1}
          value={index}
          onChange={e => seek(+e.target.value)} />
        </label>
        {job.task === "tracking" && <>
          <h2>{r.unique} unique {r.unique === 1 ? "track" : "tracks"}</h2>
          {Object.entries(r.tracks || {}).filter(([, v]) => !filter || v.label === filter).map(([id, v]) => <details key={id}>
            <summary>#{id} · {v.label} · {v.points.length} {v.points.length === 1 ? "sample" : "samples"}</summary>
            {v.points.map(([t, x, y]) => <p key={t}>{t.toFixed(2)} s · ({x.toFixed(1)}, {y.toFixed(1)})</p>)}
          </details>)}
        </>}
      </section>}
    </div>
    {(r.frames || r.detections) && <section className="panel stack">
      <h2>{shown.length} {shown.length === 1 ? "object" : "objects"} in frame</h2>
      {shown.map((d, i) => <div className="row" key={i}>
        {d.track && "#" + d.track + " · "}
        {d.label} · {(100 * d.score).toFixed(1)}%<span>{d.box.map(Math.round).join(", ")}</span>
      </div>)}
    </section>}
    {r.score != null && <section className="panel stack">
      <h2>{r.anomalous ? "Above threshold" : "Below threshold"} · {r.score.toFixed(4)}</h2>
      <p>
        {((r.fraction || 0) * 100).toFixed(2)}% of sampled pixels at or above {job.threshold}. Bright areas indicate larger colour deviations. This measures contrast and cannot establish whether a product is defective.</p>
    </section>}
    {r.runs && <>
      <p>
        {r.platform} · Submission to completion {job.end_to_end_ms?.toFixed(1)} ms · Worker {job.duration_ms?.toFixed(1)} ms · Times in milliseconds · Inference excludes adapter preprocessing and output formatting.</p>
      <div className="columns">
        {r.runs.map(run => <section className="panel stack" key={run.model}>
          <h2>{run.model}</h2>
          <p>Mean {run.mean_ms.toFixed(2)} · Median {run.median_ms.toFixed(2)} · P95 {run.p95_ms.toFixed(2)}</p>
          <p>
            {run.fps.toFixed(2)} images/s · CPU {run.cpu_seconds.toFixed(3)} s · Worker peak RSS {run.peak_rss} KiB</p>
          <div className="table-wrap">
            <table className="table">
              <thead><tr><th>Pre</th><th>Infer</th><th>Post</th><th>Total</th></tr></thead>
              <tbody>
                {run.samples.map((s, i) => <tr key={i}>
                  {[s.pre_ms, s.inference_ms, s.post_ms, s.total_ms].map((v, k) => <td key={k}>{v.toFixed(2)}</td>)}
                </tr>)}
              </tbody>
            </table>
          </div>
          <Predictions result={run.output} />
          <details><summary>Inspect output</summary><pre>{JSON.stringify(run.output, null, 2)}</pre></details>
        </section>)}
      </div>
    </>}
  </div>;
}
