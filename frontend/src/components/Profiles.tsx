"use client";
import {useEffect, useId, useState} from "react";
import {useRouter} from "next/navigation";
import CalibrationHistory from "./CalibrationHistory";
import {api} from "@/lib/api";
import type {Media} from "@/lib/types";

type Profile={id:string;version:number; name:string; status:string; model_key:string; threshold:number|null; image_count:number};
const base="/anomaly-profiles";
export default function Profiles({media, selected, method, threshold}:{
  media:Media[]; selected?:Media; method:string; threshold:number
}){
  const [profiles, list]=useState<Profile[]>([]);
  const uid=useId(); // inside the Lab run form: ids only, no names (they would be submitted)
  const [edits,edit]=useState<Record<string,string>>({});
  const [name, rename]=useState("");
  const [ids, choose]=useState<string[]>([]);
  const [error, fail]=useState("");
  const [busy, setBusy]=useState(false);
  const [version, refresh]=useState(0);
  const router=useRouter();
  useEffect(()=>{
    let current=true;
    let timer:number|undefined;
    async function read(){
      try {
        const {items}=await api<{items:Profile[]}>(base);
        if(!current)return;
        list(items.filter(p=>p.model_key===method));
        if(items.some(p=>p.status==="building")) timer=window.setTimeout(read,1500);
      }catch(e){if(current) fail((e as Error).message);}
    }
    void read();
    return ()=>{current=false; clearTimeout(timer);};
  },[version,method]);
  async function change(path:string,verb:string,data?:object){
    try{
      fail("");
      setBusy(true);
      const result=await api<{id:string}>(base+path,{method:verb,body:data?JSON.stringify(data):undefined});
      if(path==="/analyze"){router.push("/jobs/"+result.id);return;}
      if(!path){rename("");choose([]);}
      refresh(v=>v+1);
    }catch(e){fail((e as Error).message);}finally{setBusy(false);}
  }
  const eligible=ids.length>=5 && ids.length<=32;
  return <details>
    <summary>Saved contrast profiles</summary>
    <div className="stack">
      <p>Choose at least five distinct normal images. A worker measures the reference scores for {method} and sets a threshold above their 95th percentile.</p>
      <label>Profile name<input className="input" id={uid+"name"} autoComplete="off" maxLength={80} value={name} onChange={e=>rename(e.target.value)}/></label>
      {media.map(m=><label key={m.id} className="row"><input type="checkbox" id={uid+"ref-"+m.id} data-reference={m.id} checked={ids.includes(m.id)} onChange={e=>choose(e.target.checked?[...ids,m.id]:ids.filter(i=>i!==m.id))}/>{m.filename} · {m.id.slice(-8)}</label>)}
      <button type="button" className="btn" disabled={busy||!eligible||!name.trim()} onClick={()=>change("","POST",{name,model_key:method,media_ids:ids})}>Fit profile</button>
      {error && <p role="alert">{error}</p>}
      {profiles.map(p=><article key={p.id} className="panel stack" data-profile={p.id}>
        <strong>{p.name} · {p.status} · {p.image_count} references</strong>
        <p>Current version {p.version}</p>
        <label>Rename profile<input className="input" id={uid+"rename-"+p.id} autoComplete="off" maxLength={80}
          value={edits[p.id]??p.name} onChange={e=>edit({...edits,[p.id]:e.target.value})}/></label>
        <button type="button" disabled={busy||!edits[p.id]?.trim()||edits[p.id]===p.name}
          onClick={()=>change("/"+p.id,"PATCH",{name:edits[p.id]})}>Save profile name</button>
        <CalibrationHistory key={p.version+"-"+p.status} id={p.id}/>
        {p.status==="ready" && <>
          <p>Saved threshold · {p.threshold?.toFixed(2)}</p>
          <button type="button" disabled={busy||threshold<=0} onClick={()=>change("/"+p.id,"PATCH",{threshold})}>Save current threshold</button>
          <button type="button" disabled={busy||!selected} onClick={()=>change("/analyze","POST",{profile_id:p.id,version:p.version,model_key:method,media_id:selected?.id})}>Analyze selected input with profile</button>
        </>}
        <button type="button" disabled={busy||p.status==="building"||(!eligible&&ids.length>0)} onClick={()=>change("/"+p.id+"/refit","POST",ids.length?{media_ids:ids}:{})}>Refit profile</button>
        <button type="button" disabled={busy} onClick={()=>{if(confirm("Delete this profile and its jobs?"))void change("/"+p.id,"DELETE");}}>Delete profile</button>
      </article>)}
    </div>
  </details>;
}
