"use client";
import {useEffect, useId, useState} from "react";
import {API, api, upload} from "@/lib/api";

type Clip = {id:string; display_name:string; content_type:string};
export default function Archive({file, select}:{file?:File; select:(file:File)=>void}) {
  const [clips, list] = useState<Clip[]>([]);
  const uid = useId();
  const [id, choose] = useState("");
  const [version, refresh] = useState(0);
  const [message, report] = useState("");
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    let current=true;
    api<{items:Clip[]}>("/media?kind=video&limit=100").then(({items})=>{
      if(current) list(items.filter(item=>item.content_type.startsWith("video/")));
    }).catch(e=>{ if(current) report(e.message); });
    return ()=>{current=false;};
  }, [version]);
  const clip = clips.find(item => item.id === id) || clips[0];
  const src = clip && API+"/media/"+clip.id+"/content";
  async function perform(action:"store"|"use"|"delete"){
    try {
      setBusy(true);
      report("");
      if(action==="store" && file){
        if(file.size>64*1024**2) throw Error("The archive limit is 64 MiB.");
        const saved=await upload<Clip>("/media/containers",{
          body:file,headers:{"Content-Type":file.type,
          "Content-Disposition":"attachment; filename*=UTF-8''"+encodeURIComponent(file.name)}
        });
        choose(saved.id);
        report("Original stored privately.");
      } else if(action==="use" && clip){
        const res=await fetch(src,{credentials:"include"});
        if(!res.ok) throw Error("Cannot read the archived clip.");
        select(new File([await res.blob()],clip.display_name,{type:clip.content_type}));
        report("Selected for browser sampling. Choose Upload to save the sampled input.");
      } else if(action==="delete" && clip && confirm("Delete the archived container? Sampled inputs will remain.")){
        await api("/media/"+clip.id,{method:"DELETE"});
        choose("");
        report("Archived container deleted.");
      }
      refresh(v=>v+1);
    } catch(e){ report((e as Error).message); } finally { setBusy(false); }
  }
  return <details>
    <summary>Private video archive</summary>
    <div className="stack">
      <p>Save an MP4 or QuickTime container up to 64 MiB and 60 seconds. Metadata boxes are cleaned. Audio and video remain. Playback and sampling depend on browser codec support.</p>
      {file && ["video/mp4","video/quicktime"].includes(file.type) &&
        <button type="button" className="btn" disabled={busy} onClick={()=>perform("store")}>Save original container</button>}
      {clip && <>
        <label>Archived video<select className="input" id={uid + "clip"} name="archived_video" value={clip.id} onChange={e=>choose(e.target.value)}>
          {clips.map(c=><option key={c.id} value={c.id}>{c.display_name}</option>)}
        </select></label>
        <video aria-label="Archived playback" controls crossOrigin="use-credentials" src={src} />
        <div className="row">
          <button type="button" disabled={busy} onClick={()=>perform("use")}>Select for sampling</button>
          <a href={src+"?download=true"}>Download</a>
          <button type="button" disabled={busy} onClick={()=>perform("delete")}>Delete original</button>
        </div>
      </>}
      <p aria-live="polite">{message}</p>
    </div>
  </details>;
}
