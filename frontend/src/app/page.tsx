"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { ArrowRight, ArrowUpRight, ChartNoAxesColumn, Clock3, History, Plus } from "lucide-react";
import Shell from "@/components/Shell";
import { api } from "@/lib/api";
import type { Job, Model } from "@/lib/types";

type Stats = {
  jobs_total: number;
  completed: number;
  running: number;
  pending: number;
  failed: number;
  cancelled: number;
  mean_ms: number | null;
  distribution: Record<string, number>;
  recent_jobs: Job[];
};

const labs = [
  ["images", "Image Lab", "Analyze a still image"],
  ["video", "Video Lab", "Track objects across frames"],
  ["live", "Live detection", "Explore your camera feed"],
] as const;

function Illustration({lab}: {lab: typeof labs[number][0]}) {
  return <svg className="lab-illustration" aria-hidden="true" viewBox="0 0 180 128"
    stroke="currentColor" fill="none" strokeWidth="1.7" strokeLinejoin="round" strokeLinecap="round">
    {lab === "images" && <>
      <rect x="36" y="24" width="108" height="77" rx="10" transform="rotate(-13 90 64)" fill="currentColor" fillOpacity=".06" opacity=".46" />
      <g transform="rotate(6 90 64)">
        <rect x="40" y="26" width="108" height="78" rx="10" fill="var(--art-bg)" />
        <path d="M40 89L73 56Q76 53 79 56L100 77L113 64Q116 61 119 64L148 93V95Q148 104 138 104H50Q40 104 40 94Z" fill="currentColor" fillOpacity=".2"/>
        <path d="M61 104L94 71M100 77L126 104M90 105L117 78L141 102" opacity=".45"/>
        <circle cx="115" cy="45" r="7" fill="currentColor"/>
      </g>
    </>}
    {lab === "video" && <g transform="rotate(-7 90 64)">
      <rect x="34" y="23" width="112" height="82" rx="11" fill="currentColor" fillOpacity=".08"/>
      <path d="M34 40H146M34 88H146" opacity=".6" />
      {[47,65,83,101,119].map(x => <g key={x} fill="currentColor" stroke="none" opacity=".7">
        <rect x={x} y="29" width="12" height="6" rx="1.5"/><rect x={x} y="94" width="12" height="6" rx="1.5"/>
      </g>)}
      <path d="M81 50L105 64L81 78Z" fill="currentColor"/>
      <path d="M18 53H58M25 64H52M12 75H60" opacity=".55"/>
    </g>}
    {lab === "live" && <>
      <path d="M33 44V20H57M123 20H147V44M147 84V108H123M57 108H33V84"/>
      <g className="lab-cube">
        <path d="M90 25L125 44L90 64L55 44Z" fill="currentColor" fillOpacity=".35"/>
        <path d="M55 44V84L90 103V64Z" fill="currentColor" fillOpacity=".19"/>
        <path d="M125 44V84L90 103V64Z" fill="currentColor" fillOpacity=".05"/>
        <path d="M90 25V64L125 84M90 64L55 84" strokeDasharray="3 5" opacity=".58"/>
      </g>
      <path className="lab-scan" d="M15 66H165" />
    </>}
  </svg>;
}

function Overview() {
  const [stats, setStats] = useState<Stats>();
  const [models, setModels] = useState<Model[]>([]);
  const [error, setError] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    const opts = {signal: controller.signal};
    Promise.all([api<Stats>("/dashboard", opts), api<Model[]>("/models", opts), api("/health/ready", opts)])
      .then(([dashboard, catalogue]) => {setStats(dashboard); setModels(catalogue);})
      .catch(e => {if (!controller.signal.aborted) setError(e.message);});
    return () => controller.abort();
  }, []);
  if (error) return <p role="alert" className="error">{error}</p>;
  if (!stats) return <p role="status">Loading workspace…</p>;
  const available = models.filter(m => m.available);
  const counts = [
    ["Total analyses", stats.jobs_total], ["Completed", stats.completed],
    ["Queued", stats.pending], ["Running", stats.running],
    ["Failed", stats.failed], ["Cancelled", stats.cancelled]
  ] as const;
  return <div className="overview">
    <header className="hero-row">
      <div>
        <div className="ready-line"><span /> System online</div>
        <h1 className="page-title">Workspace overview</h1>
      </div>
      <Link className="btn" href="/images"><Plus size={17} aria-hidden="true"/>New analysis</Link>
    </header>
    <nav aria-label="Analysis tools" className="lab-launchers">
      {labs.map(([href,title,description]) => <Link className={"lab-launch lab-" + href} key={href} href={"/" + href}>
        <ArrowUpRight className="lab-open" size={19} aria-hidden="true" />
        <Illustration lab={href}/>
        <strong>{title}</strong>
        <span>{description}</span>
      </Link>)}
    </nav>
    <section className="panel run-totals" aria-label="Analysis counts">
      {counts.map(([label, count]) => <div key={label}>
        <div><i />{label}</div><b>{count.toLocaleString()}</b>
      </div>)}
    </section>
    <div className="columns overview-columns">
      <section className="panel">
        <div className="overview-heading"><h2>Analysis by task</h2><Link href="/performance">Performance <ArrowRight size={14}/></Link></div>
        {stats.jobs_total ? Object.entries(stats.distribution).map(([task,count]) =>
          <Link className="task-bar" key={task} href={"/jobs?q=" + encodeURIComponent(task)}>
            <span>{task.replaceAll("_"," ")}</span><progress value={count} max={stats.jobs_total}/><b>{count}</b>
          </Link>) :
          <div className="overview-empty"><ChartNoAxesColumn size={28}/><strong>No analyses yet</strong>
            <span>Choose an input above to see your task breakdown.</span></div>}
        <p className="average-time"><Clock3 size={15}/>Mean completion time <b>{stats.mean_ms == null ? "—" : Math.round(stats.mean_ms).toLocaleString() + " ms"}</b></p>
      </section>
      <section className="panel">
        <div className="overview-heading"><h2>Recent activity</h2><Link href="/jobs">Browse history <ArrowRight size={14}/></Link></div>
        {stats.recent_jobs.length ? stats.recent_jobs.map(j =>
          <Link className="job-link" key={j.id} href={"/jobs/" + j.id}>
            <span>{j.task.replaceAll("_"," ")} <small>#{j.id.slice(0,8)}</small></span>
            <span className="pill" data-state={j.status}>{j.status}</span>
          </Link>) :
          <div className="overview-empty"><History size={28}/><strong>Your history is empty</strong>
            <span>Open a recent job here to review its results.</span></div>}
      </section>
    </div>
    <section className="panel">
      <div className="overview-heading"><h2>Available models and methods</h2><Link href="/models">Model Lab <ArrowRight size={14}/></Link></div>
      <div className="model-strip">
        {available.map(m => <span key={m.id}>{m.id}</span>)}
        {!available.length && <span>No methods currently available</span>}
      </div>
    </section>
  </div>;
}

export default function Home() {
  return <Shell><Overview /></Shell>;
}
