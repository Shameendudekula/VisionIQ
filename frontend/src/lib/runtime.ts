import { api } from "./api";

export type RuntimeRole = "jobs" | "frame" | "live";
export type RuntimeState = {
  on_demand: boolean;
  paused?: boolean;
  allowance_used?: boolean;
  ready: Record<RuntimeRole, boolean>;
  waking: boolean;
};

const POLL_MS = 3000;
const LIMIT_MS = 240000;

/**
 * Make sure the inference runtime for `role` is running. Local deployments always run it, so this
 * returns at once (`on_demand` is false). A cloud deployment may have scaled it to zero: then the
 * runtime is asked to start and polled until it reports in, with progress for a status line.
 */
export async function ensureRuntime(
  role: RuntimeRole,
  signal: AbortSignal,
  progress: (message: string) => void,
): Promise<void> {
  let state = await api<RuntimeState>("/runtime", { signal, cache: "no-store" });
  if (state.paused)
    throw Error("Inference is paused on this deployment. Your account, uploads and saved results still work.");
  if (state.allowance_used)
    throw Error("This demo deployment has used its inference time for the month. Your account, uploads and saved results still work; inference resumes on the first day of next month (UTC).");
  if (!state.on_demand || state.ready[role]) return;
  const started = performance.now();
  state = await api<RuntimeState>("/runtime/wake", { method: "POST", signal });
  while (!state.ready[role]) {
    const waited = Math.round((performance.now() - started) / 1000);
    if (waited * 1000 > LIMIT_MS)
      throw Error("The inference service did not start in time. Try again in a minute.");
    progress(
      "Starting the inference service… " +
        (waited < 5 ? "this can take up to three minutes after a quiet period."
          : waited + " s elapsed."),
    );
    await new Promise<void>((resolve, reject) => {
      const timer = window.setTimeout(resolve, POLL_MS);
      signal.addEventListener("abort", () => {
        window.clearTimeout(timer);
        reject(new DOMException("Aborted", "AbortError"));
      }, { once: true });
    });
    // Keep the start request fresh (the server throttles repeats) while waiting.
    state = await api<RuntimeState>(
      waited % 30 < 3 ? "/runtime/wake" : "/runtime",
      waited % 30 < 3 ? { method: "POST", signal } : { signal, cache: "no-store" },
    );
  }
}

export async function runtimeState(signal?: AbortSignal): Promise<RuntimeState> {
  return api<RuntimeState>("/runtime", { signal, cache: "no-store" });
}
