"use client";
import { useState, useEffect } from "react";
import Shell from "@/components/Shell";
import Link from "next/link";
import { api } from "@/lib/api";
import { runtimeState } from "@/lib/runtime";
import type { Job } from "@/lib/types";
function History() {
  const [q, query] = useState(""),
    [state, filter] = useState(""),
    [offset, page] = useState(0),
    [jobs, set] = useState<Job[]>(),
    [error, fail] = useState(""),
    [starting, setStarting] = useState(false);
  useEffect(() => { query(new URLSearchParams(location.search).get("q") || ""); }, []);
  useEffect(() => {
    let closed = false, timer: number;
    async function load() {
      try {
        const rows = await api<Job[]>("/jobs?q=" + encodeURIComponent(q) + "&status=" + state + "&offset=" + offset);
        // Queued work on a cloud deployment may be waiting for inference to start on demand.
        const waiting = rows.some(j => j.state === "queued")
          ? await runtimeState().then(r => r.on_demand && !r.ready.jobs, () => false) : false;
        if (!closed) {
          set(rows);
          setStarting(waiting);
          fail("");
          timer = window.setTimeout(load, 5000);
        }
      }
      catch (e) {
        if (!closed)
          fail((e as Error).message);
      }
    }
    timer = window.setTimeout(load, 200);
    return () => { closed = true; clearTimeout(timer); };
  }, [q, state, offset]);
  return <div className="stack">
    <h1 className="page-title">Analysis jobs</h1>
    <div className="columns">
      <label>Search by ID, task or model<input className="input" id="jobs-search" name="q" autoComplete="off" value={q} onChange={e => { page(0); query(e.target.value); }} />
      </label>
      <label>Status<select className="input" id="jobs-status" name="status" value={state} onChange={e => { page(0); filter(e.target.value); }}>
        <option value="">All statuses</option>
        {["pending", "running", "completed", "cancelled", "failed"].map(x => <option key={x}>{x}</option>)}
      </select>
      </label>
    </div>
    {error && <p role="alert">{error}</p>}
    {starting && <p role="status" className="muted">
      The inference service is starting. Queued analyses begin automatically, usually within three minutes.
    </p>}
    {!jobs ? "Loading…" : !jobs.length ? "No matching analyses" : jobs.map(j => <Link className="panel row" key={j.id} href={"/jobs/" + j.id}>
      <b>#{j.id} · {j.task}</b>
      {j.model_name}
      <span className="muted">{new Date(j.created_at).toLocaleString()}</span>
      <span className="pill">{j.state === "cancelling" ? "cancelling" : j.status} · {j.progress}%</span>
    </Link>)}
    <div className="row">
      {offset > 0 && <button onClick={() => page(offset - 25)}>Previous</button>}
      {jobs?.length === 25 && <button onClick={() => page(offset + 25)}>Next</button>}
    </div>
  </div>;
}
export default function Jobs() { return <Shell><History /></Shell>; }
