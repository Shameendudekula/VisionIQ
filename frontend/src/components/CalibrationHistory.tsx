"use client";
import {useId, useState} from "react";
import Link from "next/link";
import {api, API} from "@/lib/api";

type Revision = {
  version:number; status:string; reason:string; fit:string; references:string[];
  created_at:string; threshold:number|null; p95:number|null;
  statistics:{min:number;mean:number;max:number;stddev:number}|null;
};
type Inspection = {
  id:string; media_id:string; version:number|null; score:number|null;
  threshold:number; anomalous:boolean|null; status:string;
};
type History={versions:Revision[]; inspections:Inspection[]};
type Scores={n:number; accuracy:number; precision:number|null; recall:number; specificity:number; f1:number};
function measure(n:number|null){return n==null ? "—" : n.toFixed(4);}

function Inspections({path,revision,runs}:{path:string;revision:Revision;runs:Inspection[]}){
  const [labels,set]=useState<Record<string,string>>({});
  const uid=useId(); // inside the Lab run form: ids only, no names (they would be submitted)
  const [scores,show]=useState<Scores>();
  const [error,fail]=useState("");
  const labelled=Object.entries(labels).filter(([,label])=>label!=="");
  async function evaluate(){
    try {
      fail("");
      show(await api<Scores>(path+"/evaluate",{
        method:"POST",body:JSON.stringify({version:revision.version,
          labels:labelled.map(([job_id,value])=>({job_id,anomalous:value==="anomaly"}))})
      }));
    }catch(e){fail((e as Error).message);}
  }
  if(!runs.length)return null;
  return <div className="stack">
    <p>Evaluate only with independently verified labels on distinct held-out images. Labels are used for this calculation only.</p>
    {runs.map(run=><div key={run.id} className="row">
      <Link href={"/jobs/"+run.id}>Inspection {run.id.slice(-8)}</Link>
      {run.score==null ? run.status :
        <span>{measure(run.score)} · {run.anomalous?"At or above":"Below"} {measure(run.threshold)}</span>}
      <a href={API+"/analyses/"+run.id+"/export"}>Export inspection</a>
      {run.score!=null && !revision.references.includes(run.media_id) && <label>Ground truth
        <select className="input" id={uid+"truth-"+run.id} value={labels[run.id]||""} onChange={e=>{
          set({...labels,[run.id]:e.target.value});show(undefined);fail("");
        }}>
          <option value="">Unlabelled</option><option value="normal">Normal</option>
          <option value="anomaly">Anomalous</option>
        </select>
      </label>}
    </div>)}
    <button className="btn btn-secondary" type="button" disabled={new Set(labelled.map(([,v])=>v)).size!==2}
      onClick={evaluate}>Evaluate labelled inspections</button>
    {error && <p role="alert">{error}</p>}
    {scores && <p>Labelled examples {scores.n} · Accuracy {measure(scores.accuracy)} · Precision {measure(scores.precision)} · Recall {measure(scores.recall)} · Specificity {measure(scores.specificity)} · F1 {measure(scores.f1)}</p>}
  </div>;
}

export default function CalibrationHistory({id}:{id:string}){
  const path="/anomaly-profiles/"+id;
  const [history,load]=useState<History>();
  const [error,fail]=useState("");
  async function read(){
    fail("");
    try{load(await api<History>(path+"/history"));}
    catch(e){fail((e as Error).message);}
  }
  return <div className="stack">
    <div className="row">
      <button type="button" onClick={read}>{history?"Refresh history":"Calibration history"}</button>
      <a href={API+path+"/export"}>Export profile</a>
    </div>
    {error && <p role="alert">{error}</p>}
    {history?.versions.map(v=><section className="stack" key={v.version}>
      <strong>Version {v.version} · {v.reason} · {v.status}</strong>
      <span>{new Date(v.created_at).toLocaleString()} · {v.references.length} references</span>
      <Link href={"/jobs/"+v.fit}>View calibration job</Link>
      {v.statistics && <p>Range {measure(v.statistics.min)} – {measure(v.statistics.max)} · Mean {measure(v.statistics.mean)} · Standard deviation {measure(v.statistics.stddev)} · P95 {measure(v.p95)} · Threshold {measure(v.threshold)}</p>}
      <Inspections path={path} revision={v} runs={history.inspections.filter(r=>r.version===v.version)}/>
    </section>)}
    {history?.inspections.filter(r=>r.version===null).map(r=><Link key={r.id} href={"/jobs/"+r.id}>Earlier inspection without a version · {r.id.slice(-8)}</Link>)}
  </div>;
}
