const API = process.env.NEXT_PUBLIC_API_URL || "http://localhost:18759/api/v1";
export function csrf() {
  return document.cookie.split("; ").find(x => /^(?:__Host-)?viq_csrf=/.test(x))?.split("=")[1];
}
export async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  const csrfToken = csrf();
  const headers = new Headers(init.headers);
  if (!(init.body instanceof FormData) && init.body && !headers.has("Content-Type"))
    headers.set("Content-Type", "application/json");
  if (["POST", "PUT", "PATCH", "DELETE"].includes((init.method || "GET").toUpperCase()) && csrfToken)
    headers.set("X-CSRF-Token", csrfToken);
  const response = await fetch(`${API}${path}`, { ...init, headers, credentials: "include" });

  if (response.status === 401 && !path.startsWith("/auth/login")) {

    window.location.replace("/login");
  }
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    if(path==="/media/images" && [415,422].includes(response.status)) throw new Error("Invalid or unsafe image. "+(body.error?.message||""));
    throw new Error(body.error?.message || body.detail || `Request failed (${response.status})`);
  }
  if (response.status === 204) return undefined as T;
  const result = await response.json();
  return path === "/auth/me" ? result.user : result;
}
export { API };

// Cloud deployments: uploads go straight to the API's own address with a single-use ticket
// obtained through the web host, so large files never pass through its proxy (unset locally).
const DIRECT_UPLOAD = process.env.NEXT_PUBLIC_DIRECT_UPLOAD_URL?.replace(/\/$/, "");

/** POST an upload (`/media/images`, `/media/videos` or `/media/containers`). */
export async function upload<T>(path: string, init: RequestInit): Promise<T> {
  if (!DIRECT_UPLOAD) return api<T>(path, { ...init, method: "POST" });
  const { ticket } = await api<{ ticket: string }>("/media/upload-ticket", {
    method: "POST", body: JSON.stringify({ endpoint: path }), signal: init.signal,
  });
  const headers = new Headers(init.headers);
  headers.set("X-VisionIQ-Upload-Ticket", ticket);
  let response: Response;
  try {
    response = await fetch(DIRECT_UPLOAD + "/direct" + path,
      { ...init, method: "POST", headers, credentials: "omit" });
  } catch {
    throw new Error("The upload could not reach VisionIQ. Check your connection and try again.");
  }
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    if (path === "/media/images" && [415, 422].includes(response.status))
      throw new Error("Invalid or unsafe image. " + (body.error?.message || ""));
    throw new Error(body.error?.message || body.detail || `Upload failed (${response.status})`);
  }
  return response.json();
}

/**
 * The live WebSocket's base URL. Defaults to the API URL (resolved against the page for a
 * relative API such as "/api/v1"). Set NEXT_PUBLIC_WS_URL when the HTTP API is proxied by the
 * web host but WebSockets must go to the API's own address (cloud deployment).
 */
export function socketBase(): string {
  const base = new URL(process.env.NEXT_PUBLIC_WS_URL || API, window.location.href);
  base.protocol = base.protocol === "https:" || base.protocol === "wss:" ? "wss:" : "ws:";
  return base.toString().replace(/\/$/, "");
}
