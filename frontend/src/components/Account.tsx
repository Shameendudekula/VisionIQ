"use client";

import Link from "next/link";
import { useState, type ReactNode } from "react";
import { Aperture, ArrowRight, Check, Eye, EyeOff, KeyRound, LoaderCircle, LockKeyhole, Mail, MailCheck, UserRound } from "lucide-react";
import OpticalField from "./OpticalField";

export function Wordmark() {
  return <span className="viq-wordmark">
    <span><Aperture aria-hidden="true" size={25} strokeWidth={2.2} /></span>
    Vision<span>IQ</span>
  </span>;
}

export function AuthFrame({ children, title, description, state = "form" }: {
  children: ReactNode;
  title: string;
  description: ReactNode;
  state?: "form" | "sent" | "complete" | "password";
}) {
  const Icon = state === "sent" ? MailCheck : state === "complete" ? Check : KeyRound;
  return <main className="account-view">
    <aside className="account-art">
      <Wordmark />
      <OpticalField />
      <div className="account-caption">
        <p>Computer vision lab</p>
        <h2>See more in <em>every frame.</em></h2>
        <div>Analyze images, track objects in video, and explore live detection in one workspace.</div>
      </div>
    </aside>
    <section className="account-side">
      <div className="account-body" key={state}>
        {state !== "form" && <div className="account-seal"><Icon aria-hidden="true" size={28} /></div>}
        <h1>{title}</h1>
        <div className="account-description">{description}</div>
        {children}
      </div>
    </section>
  </main>;
}

export function AccountField({ kind }: { kind: "email" | "display_name" | "password" | "new-password" }) {
  const [visible, setVisible] = useState(false);
  const password = kind === "password" || kind === "new-password";
  const fresh = kind === "new-password";
  const label = {email: "Email address", display_name: "Display name", password: "Password", "new-password": "New password"}[kind];
  const Icon = password ? LockKeyhole : kind === "email" ? Mail : UserRound;
  const Toggle = visible ? EyeOff : Eye;
  return <div className="account-field">
    <div>
      <label htmlFor={kind}>{label}</label>
      {kind === "password" && <Link href="/forgot">Forgot password?</Link>}
    </div>
    <div className="account-input">
      <Icon aria-hidden="true" size={18} />
      <input id={kind} name={password ? "password" : kind} required
        type={password && !visible ? "password" : kind === "email" ? "email" : "text"}
        autoComplete={kind === "display_name" ? "name" : kind === "password" ? "current-password" : kind}
        minLength={fresh ? 15 : undefined} maxLength={fresh ? 128 : kind === "display_name" ? 80 : undefined}
        aria-describedby={fresh ? "phrase-hint" : undefined}
        placeholder={password ? (fresh ? "Choose a passphrase" : "Enter your password") : kind === "email" ? "you@example.com" : "Your name"} />
      {password && <button type="button" className="account-reveal"
        onClick={() => setVisible(v => !v)} aria-label={visible ? "Hide password" : "Show password"}>
        <Toggle size={19} aria-hidden="true" />
      </button>}
    </div>
    {fresh && <p id="phrase-hint">Use at least 15 characters.</p>}
  </div>;
}

export function AccountSubmit({ busy, children }: { busy: boolean; children: ReactNode }) {
  return <button type="submit" className="account-action" aria-busy={busy} disabled={busy}>
    {children}{busy ? <LoaderCircle aria-hidden="true" className="account-spinner" size={18}/> : <ArrowRight aria-hidden="true" size={18}/>}
  </button>;
}

export function AccountError({message}: {message: string}) {
  return message ? <p className="account-error" role="alert">{message}</p> : null;
}

export function BackToLogin() {
  return <p className="account-switch"><Link href="/login">Back to sign in</Link></p>;
}

