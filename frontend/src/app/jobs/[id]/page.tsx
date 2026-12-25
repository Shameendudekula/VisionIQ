"use client";
import Shell from "@/components/Shell";
import Results from "@/components/Results";
import { useEffect, useState } from "react";
import { useParams, useRouter } from "next/navigation";
import { api } from "@/lib/api";
import type { Job } from "@/lib/types";
function Detail({ id }: {
  id: string;
}) {
  const [job, set] = useState<Job>(), [error, fail] = useState("");
  const [action, setAction] = useState<"cancel" | "retry" | null>(null);
  const router = useRouter();
  useEffect(() => {
    // A GET started before the mutation must not overwrite its response.
    if (action || error) return;
    let closed = false, timer: number;
    async function poll() {
      try {
        const j = await api<Job>("/jobs/" + id);
        if (!closed) {
          set(j);
          fail("");
          if (["pending", "running"].includes(j.status))
            timer = window.setTimeout(poll, j.state === "cancelling" ? 500 : 1200);
        }
      }
      catch (e) {
        if (!closed)
          fail((e as Error).message);
      }
    }
    poll();
    return () => { closed = true; clearTimeout(timer); };
  }, [id, action, error]);
  async function change(next: "cancel" | "retry") {
    if (action) return;
    setAction(next);
    try {
      const updated = await api<Job>("/jobs/" + id + "/" + next, {method: "POST"});
      if (next === "retry") {
        router.push("/jobs/" + updated.id);
        return;
      }
      set(updated);
    } catch (e) {
      fail((e as Error).message);
    }
    setAction(null);
  }
  if (error)
    return <p role="alert">{error} <button onClick={() => fail("")}>Reload</button></p>;
  if (!job)
    return <p>Loading run…</p>;
  const cancelling = job.state === "cancelling";
  return <div className="stack">
    <div className="row">
      <h1 className="page-title">#{id} · {job.task}</h1>
      <span role="status" className="pill">{cancelling ? "cancelling" : job.status}</span>
    </div>
    <p>
      {job.model_name} · {new Date(job.created_at).toLocaleString()}
      {job.duration_ms != null && " · " + job.duration_ms.toFixed(1) + " ms worker time"}
    </p>
    {job.profile_version && <p>Saved profile · version {job.profile_version} · {job.model_name}</p>}
    {job.error_message && <p role="alert">{job.error_message}</p>}
    {["pending", "running"].includes(job.status) ? <div className="row">
      <progress value={job.progress} max={100} />
      {job.progress}%
      {cancelling ? <p>Cancellation requested. Waiting for the current step to finish.</p> :
        <button className="btn btn-secondary" disabled={!!action} onClick={() => change("cancel")}>
          {action ? "Requesting cancellation…" : "Cancel job"}
        </button>}
    </div> : job.result ? <Results job={job} /> : job.profile_id ? <a href="/images">Open Image Lab to refit or use the saved profile</a> : <button className="btn" disabled={!!action} onClick={() => change("retry")}>
      {action ? "Starting retry…" : "Retry job"}
    </button>}
  </div>;
}
export default function Page() {
  const { id } = useParams<{
    id: string;
  }>(); return <Shell><Detail key={id} id={id} /></Shell>;
}
