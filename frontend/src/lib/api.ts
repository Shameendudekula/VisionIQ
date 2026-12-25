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
