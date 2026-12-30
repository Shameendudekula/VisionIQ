"use client";
import { CloudUpload, SlidersHorizontal, FolderOpen } from "lucide-react";
import Archive from "./Archive";
import Profiles from "./Profiles";
import PrivateImage from "./PrivateImage";
import { useEffect, useId, useRef, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { api, API, upload as send } from "@/lib/api";
import { ensureRuntime } from "@/lib/runtime";
import { samples } from "@/lib/video";
import type { Media, Model, Job } from "@/lib/types";
import Shell from "./Shell";
const taskNames:Record<string,string>={tracking:"Object tracking",anomaly:"Anomaly detection",classification:"Classification",segmentation:"Segmentation",video:"Video detection",detection:"Object detection"};
const labs = {
  images: ["detection", "classification", "segmentation", "anomaly"],
  video: ["video", "tracking"],
  models: ["comparison"],
  performance: ["benchmark"]
};
const titles = { images: "Image Lab", video: "Video Lab", performance: "Performance Lab", models: "Model Lab" };
type Props = {
  area: keyof typeof labs;
};
function Calibration({method,apply}:{method:string;apply:(threshold:number)=>void}) {
  const [runs,setRuns]=useState<Job[]>([]),[message,report]=useState("");
  const uid=useId();
  async function load(){
    try{
      const data=await api<Job[]>("/jobs?status=completed&limit_rows=50&q="+encodeURIComponent(method));
      setRuns(data.filter(j=>j.task==="anomaly"&&j.model_name===method));
      report("Select five or more distinct normal examples. The next hundredth above their 95th percentile becomes the threshold.");
    }catch(error){report((error as Error).message);}
  }
  async function estimate(){
    const ids=Array.from(document.querySelectorAll<HTMLInputElement>("[data-normal]:checked")).map(el=>el.value);
    try{
      const result=await api<{p95:number;threshold:number;count:number}>("/calibration?method="+encodeURIComponent(method),{method:"POST",body:JSON.stringify(ids)});
      apply(result.threshold);
      report(result.count+" images · P95 "+result.p95.toFixed(3)+" · threshold set to "+result.threshold.toFixed(2));
    }catch(error){report((error as Error).message);}
  }
  return <details>
    <summary>Calibrate with previous normal images</summary>
    <button type="button" className="btn btn-secondary" onClick={load}>Load reference results</button>
    <p aria-live="polite">{message}</p>
    {runs.map(j=><label key={j.id} className="row"><input id={uid+"normal-"+j.id} data-normal type="checkbox" value={j.id}/>
      <span>{new Date(j.created_at).toLocaleString()}</span>
      <Link href={"/jobs/"+j.id} target="_blank" rel="noopener noreferrer">Inspect {j.id.slice(-8)}</Link>
    </label>)}
    {runs.length>=5&&<button type="button" className="btn" onClick={estimate}>Set threshold</button>}
  </details>;
}
function Controls({ area }: Props) {
  const uid = useId();
  const video = area === "video",
    comparison = area === "models",
    bench = area === "performance",
    experiment = comparison || bench;
  const [models, setModels] = useState<Model[]>([]),
    [library, list] = useState<Media[]>([]),
    [uploaded, remember] = useState<Media>(),
    [mid, select] = useState(""),
    [offset, page] = useState(0);
  const [task, choose] = useState(labs[area][0]),
    [key, pick] = useState(""),
    [second, other] = useState(""),
    [threshold, confidence] = useState(.5),
    [fps, rate] = useState(1);
  const [file, setFile] = useState<File>(),
    [url, preview] = useState(""),
    [error, fail] = useState(""),
    [busy, status] = useState(""),
    [revision, refresh] = useState(0),
    [starting, progress] = useState("");
  const refreshed = useRef(false), stop = useRef<AbortController>(undefined);
  const router = useRouter();
  const choices = models.filter(m => video ? m.task === "detection" : experiment ? (!comparison || models.some(n => n.id !== m.id && n.task === m.task)) : m.task === task);
  const model = choices.find(m => m.id === key) || choices.find(m => m.available) || choices[0];
  const alternatives = choices.filter(m => m.id !== model?.id && m.task === model?.task && m.available);
  const compare = second || (comparison ? alternatives[0]?.id : undefined);
  // The refreshed page can arrive after submit, or omit an older duplicate.
  // Keep the server-confirmed upload selectable until the user changes pages.
  const media = uploaded && !library.some(m => m.id === uploaded.id)
    ? [uploaded, ...library] : library;
  function changePage(next: number) {
    select("");
    remember(undefined);
    list([]);
    page(next);
  }
  const selected = media.find(m => m.id === mid) || media[0];
  useEffect(() => { api<Model[]>("/models").then(setModels).catch(e => fail(e.message)); }, []);
  useEffect(() => {
    // A runtime that scales to zero may not have published its packages yet (a new deployment or
    // image): start it once and reload availability. Missing weights never start it.
    if (refreshed.current || !models.some(m => !m.available && m.weights_cached !== false))
      return;
    refreshed.current = true;
    const ctrl = new AbortController();
    stop.current = ctrl;
    ensureRuntime("frame", ctrl.signal, progress)
      .then(() => api<Model[]>("/models", { signal: ctrl.signal }))
      .then(setModels)
      .catch(e => { if (!ctrl.signal.aborted) fail(e.message); })
      .finally(() => progress(""));
  }, [models]);
  useEffect(() => () => stop.current?.abort(), []);
  useEffect(() => {
    let stale = false; api<Media[]>("/media/images?video=" + video + "&offset=" + offset).then(x => {
      if (!stale)
        list(x);
    }).catch(e => fail(e.message)); return () => { stale = true; };
  }, [video, offset, revision]);
  useEffect(() => {
    if (!file) {
      preview("");
      return;
    } const src = URL.createObjectURL(file); preview(src); return () => URL.revokeObjectURL(src);
  }, [file]);
  function accept(f?: File) {
    fail("");
    setFile(undefined);
    if (!f)
      return;
    if (!(video ? ["video/mp4", "video/quicktime", "video/webm"] : ["image/png", "image/jpeg", "image/webp"]).includes(f.type) || f.size > (video ? 100 : 20) * 1048576) {
      fail("Unsupported type or file too large.");
      return;
    }
    setFile(f);
  }
  async function upload() {
    if (!file)
      return;
    try {
      fail("");
      status("Preparing…");
      const body = video ? await samples(file, fps, status) : new FormData();
      if (!video)
        body.append("file", file);
      status("Uploading…");
      const m = await send<Media>(video ? "/media/videos" : "/media/images", { body });
      remember(m);
      select(m.id);
      setFile(undefined);
      page(0);
      refresh(x => x + 1);
    }
    catch (e) {
      fail((e as Error).message);
    }
    finally {
      status("");
    }
  }
  async function remove() {
    if (!confirm("Delete this media, its job history and profiles using it as a reference?"))
      return;
    try {
      await api("/media/images/" + selected.id, { method: "DELETE" });
      remember(undefined);
      list(rows => rows.filter(row => row.id !== selected.id));
      select("");
      refresh(x => x + 1);
    }
    catch (e) {
      fail((e as Error).message);
    }
  }
  async function run(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    fail("");
    status("Submitting…");
    const fields = Object.fromEntries(new FormData(e.currentTarget));
    try {
      const job = await api<Job>("/media/images/" + selected.id + "/analyze", {
        method: "POST",
        body: JSON.stringify({ ...fields, threshold, model_name: model.id, task, compare })
      });
      router.push("/jobs/" + job.id);
    }
    catch (e) {
      fail((e as Error).message);
      status("");
    }
  }
  return <div className="stack">
    <header className="row">
      <h1 className="page-title">{titles[area]}</h1>
      <Link href={"/jobs?q=" + task}>View {task} history →</Link>
    </header>
    {!experiment && <nav aria-label="Analysis tasks" className="task-choice">{labs[area].map(t=><button type="button" className={task===t?"btn":"btn btn-secondary"} aria-pressed={task===t} key={t} onClick={()=>{choose(t);pick("");}}>{taskNames[t]}</button>)}</nav>}
    {comparison && <>
      <p>Compare compatible methods on one image. ResNet-50 flip averages normal and mirrored predictions using the same weights. Availability checks files by hash. Successful jobs confirm runtime compatibility. The two neural checkpoints cover different tasks. These comparisons evaluate configurations or classical methods.</p>
      <div className="grid">
        {models.map(m => <article className="panel stack" key={m.id}>
          <div className="eyebrow">{m.task} · {m.version}</div>
          <h2>{m.id}</h2>
          <p>{m.runtime}</p>
          <p>
            {m.weights || "Algorithm"}
            {m.weights && (m.weights_cached ? "· verified" : "· absent or corrupt")} · {m.available ? "Runtime detected" : "Unavailable"}
          </p>
          <p>{Object.entries(m.packages).map(([k, v]) => k + " " + v).join(" · ") || "No worker heartbeat"}</p>
          <p className="muted">{m.licence_note}</p>
        </article>)}
      </div>
    </>}
    {error && <p role="alert" className="error">{error}</p>}
    <div className="columns">
      <section className="panel stack">
        <h2 className="lab-heading"><FolderOpen size={19} aria-hidden="true" />Input library</h2>
        <label
          className="drop source-picker"
          onDragOver={e => e.preventDefault()}
          onDrop={e => { e.preventDefault(); accept(e.dataTransfer.files[0]); }}>
          <CloudUpload size={30} aria-hidden="true" />
          <strong>Drop {video ? "a video" : "an image"} here or <span>browse files</span></strong>
          <small>{video ? "MP4, QuickTime or WebM · 100 MiB · 60 s" : "JPEG, PNG or WebP · 20 MiB"}</small>
          <input
            aria-label="Source file"
            className="input"
            id={uid + "source"}
            name="source_file"
            type="file"
            accept={video ? "video/mp4,video/quicktime,video/webm" : "image/jpeg,image/png,image/webp"}
            onChange={e => { accept(e.target.files?.[0]); e.target.value = ""; }} />
        </label>
        {video && <>
          <label>Samples per second<select className="input" id={uid + "fps"} name="samples_per_second" value={fps} onChange={e => rate(+e.target.value)}>
            {[.5, 1, 2, 4, 8].map(x => <option key={x}>{x}</option>)}
          </select>
          </label>
          <p className="muted">Analysis uploads up to 60 sampled frames without audio. Archiving the original is optional.</p>
          <Archive file={file} select={accept}/>
        </>}
        {file && url && <>
          {video ? <video controls src={url} /> : <PrivateImage src={url} alt="Upload preview" />}
          <button className="btn" disabled={!!busy} onClick={upload}>Upload {file.name}</button>
          <button className="btn btn-secondary" disabled={!!busy} onClick={() => accept()}>Discard selection</button>
        </>}
        {!file && selected && <>
          <label>Saved input<select className="input" id={uid + "saved"} name="saved_input" onChange={e => select(e.target.value)} value={selected.id}>
            {media.map(m => <option key={m.id} value={m.id}>#{m.id} · {m.filename}</option>)}
          </select>
          </label>
          {!video && <PrivateImage src={API + "/media/" + selected.id + "/source"} alt="Selected input" />}
          <div className="row">
            {selected.width} × {selected.height} · {Math.ceil(selected.size_bytes / 1024)} KiB {selected.duration && " · " + selected.duration.toFixed(2) + " s"}
            <button className="btn btn-secondary" onClick={remove}>Delete media</button>
          </div>
        </>}
        {!selected && !file && <p>No inputs on this page.</p>}
        <div className="row">
          {offset > 0 && <button onClick={() => changePage(offset - 25)}>Previous</button>}
          {library.length === 25 && <button onClick={() => changePage(offset + 25)}>Next</button>}
        </div>
      </section>
      {/* Submitted with Object.fromEntries(new FormData(form)) to an API that refuses unknown
          fields: only fields meant to be sent have a name; the others (and the calibration and
          profile fields rendered inside) are identified by id only. */}
      <form className="panel stack" onSubmit={run}>
        <h2 className="lab-heading"><SlidersHorizontal size={19} aria-hidden="true" />Run configuration</h2>
        {!experiment && <label>Task<select className="input" id={uid + "task"} value={task} onChange={e => { choose(e.target.value); pick(""); }}>
          {labs[area].map(t => <option key={t}>{t}</option>)}
        </select>
        </label>}
        <label>Model or method<select className="input" id={uid + "model"} value={model?.id || ""} onChange={e => { pick(e.target.value); other(""); }}>
          {choices.map(m => <option key={m.id} value={m.id}>{m.id}{m.available ? "" : " · unavailable"}</option>)}
        </select>
        </label>
        {model && !model.available && (starting
          ? <p role="status">{starting}</p>
          : <p role="alert">Check the inference worker, runtime and model cache in Model Lab.</p>)}
        {experiment && alternatives.length > 0 && <label>Compare with<select className="input" id={uid + "compare"} value={compare || ""} onChange={e => other(e.target.value)}>
          {bench && <option value="">Single run</option>}
          {alternatives.map(m => <option key={m.id}>{m.id}</option>)}
        </select>
        </label>}
        {model?.task === "classification" && <label>Top K<input className="input" id={uid + "top-k"} required name="top_k" type="number" defaultValue={5} min={1} max={20} />
        </label>}
        {model?.task === "segmentation" && <p>Classical segmentation · RGB k-means groups similar pixels by colour. Cluster labels show mean RGB values. These regions carry no object semantics.</p>}
        {model?.task === "anomaly" && <Calibration key={"calibration-"+model.id} method={model.id} apply={confidence}/>}
        {model?.task === "anomaly" && <p>Visual irregularity baseline · no industrial defect validation. Score uses the 99.5th percentile of colour deviation from a local blur or global median. Texture and edges can trigger high scores. Choose a threshold using representative normal images.</p>}
        {(model?.task === "detection" || model?.task === "anomaly") && <label>Threshold · {threshold.toFixed(2)}
          <input
            className="input"
            id={uid + "threshold"}
            type="range"
            min={0}
            max={1}
            step={.01}
            value={threshold}
            onChange={e => confidence(+e.target.value)} />
        </label>}
        {task==="anomaly" && model && <Profiles key={"profiles-"+model.id} media={media} selected={file ? undefined : selected} method={model.id} threshold={threshold}/>}
        {experiment && <>
          <label>Warm-up runs<input className="input" id={uid + "warmup"} name="warmup" type="number" min={1} max={5} defaultValue={1} required />
          </label>
          <label>Measured iterations<input
            className="input"
            id={uid + "iterations"}
            type="number"
            name="iterations"
            min={1}
            max={50}
            defaultValue={comparison ? 3 : 20}
            required />
          </label>
        </>}
        <button
          className="btn"
          disabled={!!busy || !!file || !selected || !model?.available || (comparison && !compare)}>Run {task}
        </button>
        <p role="status">{busy}</p>
      </form>
    </div>
  </div>;
}
export default function Lab(props: Props) { return <Shell><Controls {...props} /></Shell>; }
