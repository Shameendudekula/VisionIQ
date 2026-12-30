"use client";
import Shell from "@/components/Shell";
import { api } from "@/lib/api";
import { useEffect, useState } from "react";
type Profile = {
  email: string;
  display_name: string;
  theme: string;
};
type Session = {
  id: string;
  current: boolean;
  expires: string;
};
function Preferences() {
  const [user, set] = useState<Profile>(),
    [sessions, list] = useState<Session[]>([]),
    [message, notify] = useState("");
  useEffect(() => { api<Profile>("/auth/me").then(set).catch(e => notify(e.message)); api<Session[]>("/auth/sessions").then(list).catch(e => notify(e.message)); }, []);
  async function change(path: string, method: string, data?: object) {
    try {
      await api("/auth/" + path, { method, body: data ? JSON.stringify(data) : undefined });
      if (method === "PATCH" && user) {
        document.documentElement.dataset.theme = user.theme;
        notify("Preferences saved");
      }
      else if(path==="password"){await api("/auth/logout",{method:"POST"});location.assign("/login");}
      else if (path.startsWith("sessions/"))
        list(sessions.filter(s => "sessions/" + s.id !== path));
      else
        location.assign("/login");
    }
    catch (e) {
      notify((e as Error).message);
    }
  }
  return <>
    <h1 className="page-title">Settings</h1>
    <p role="status">{message}</p>
    <div className="columns">
      {user && <form
        className="panel stack"
        onSubmit={e => { e.preventDefault(); change("me", "PATCH", { display_name: user.display_name, theme: user.theme }); }}>
        <h2>{user.email}</h2>
        <label>Display name<input
          className="input"
          id="settings-display-name"
          name="display_name"
          autoComplete="name"
          value={user.display_name}
          maxLength={80}
          onChange={e => set({ ...user, display_name: e.target.value })} />
        </label>
        <label>Theme<select className="input" id="settings-theme" name="theme" value={user.theme} onChange={e => set({ ...user, theme: e.target.value })}>
          <option>dark</option>
          <option>light</option>
        </select>
        </label>
        <button className="btn">Save preferences</button>
      </form>}
      <section className="panel stack">
        <h2>Sessions</h2>
        {sessions.map(s => <div key={s.id}>#{s.id} · Expires {new Date(s.expires).toLocaleString()}
          <button
            className="btn btn-secondary"
            onClick={() => s.current ? change("logout", "POST") : change("sessions/" + s.id, "DELETE")}>
            {s.current ? "Sign out" : "Revoke"}
          </button>
        </div>)}
      </section>
      <form
        className="panel stack"
        onSubmit={e => { e.preventDefault(); change("password", "POST", Object.fromEntries(new FormData(e.currentTarget))); }}>
        <h2>Change password</h2>
        {/* Tells password managers which account the passwords belong to; unnamed, so not sent. */}
        {user && <input type="email" id="settings-password-username" autoComplete="username" value={user.email} readOnly hidden />}
        <label>Current password<input className="input" id="settings-current-password" name="current_password" autoComplete="current-password" required type="password" /></label>
        <label>New password<input className="input" type="password" id="settings-new-password" name="new_password" autoComplete="new-password" minLength={15} maxLength={128} required />
        </label>
        <button className="btn">Change password and sign out everywhere</button>
      </form>
      <form
        className="panel stack"
        onSubmit={e => {
          e.preventDefault(); if (confirm("Permanently delete your account, files, jobs and sessions?"))
            change("me", "DELETE", Object.fromEntries(new FormData(e.currentTarget)));
        }}>
        <h2>Delete workspace</h2>
        <p>All media and results will be removed permanently.</p>
        {user && <input type="email" id="settings-delete-username" autoComplete="username" value={user.email} readOnly hidden />}
        <label>Confirm password<input type="password" required className="input" id="settings-delete-password" name="password" autoComplete="current-password" /></label>
        <button className="btn btn-secondary">Delete account</button>
      </form>
    </div>
  </>;
}
export default function Settings() { return <Shell><Preferences /></Shell>; }
