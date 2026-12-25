"use client";

import { useState, useRef, useEffect, type FormEvent } from "react";
import Link from "next/link";
import { api } from "@/lib/api";
import { AccountError, AccountField, AccountSubmit, AuthFrame, BackToLogin } from "./Account";

export default function Recovery({mode}: {mode: "verify" | "reset"}) {
  const signup = mode === "verify";
  const [busy, setBusy] = useState(false);
  const [done, setDone] = useState(false);
  const [error, setError] = useState("");
  const token = useRef("");

  useEffect(() => {
    if (location.hash) {
      token.current = new URLSearchParams(location.hash.slice(1)).get("token") || "";
      history.replaceState(history.state, "", signup ? "/verify" : "/reset");
    }
    if (!token.current) setError("Open the link from your email to continue.");
  }, [signup]);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy || !token.current) return;
    setBusy(true);
    setError("");
    try {
      const fields = Object.fromEntries(new FormData(event.currentTarget));
      await api(signup ? "/auth/verify-email" : "/auth/reset", {
        method: "POST", body: JSON.stringify({...fields, token: token.current})
      });
      token.current = "";
      setDone(true);
    } catch (reason) {
      setError((reason as Error).message);
    } finally {
      setBusy(false);
    }
  }

  if (done) return <AuthFrame state="complete"
    title={signup ? "Email verified" : "Password updated"}
    description={signup ? "Your workspace is ready. Sign in to start your first analysis." : "Use your new password to sign in again."}>
    <Link href="/login" className="account-action">Sign in</Link>
  </AuthFrame>;

  return <AuthFrame state="password"
    title={signup ? "Finish registration" : "Reset password"}
    description={signup ? "Choose a name and password for your workspace." : "Choose a new password for your account."}>
    <form className="account-form" method="post" onSubmit={submit}>
      {signup && <AccountField kind="display_name" />}
      <AccountField kind="new-password" />
      {error && <div>
        <AccountError message={error} />
        <Link href={signup ? "/resend" : "/forgot"}>Request another link</Link>
      </div>}
      <AccountSubmit busy={busy}>{busy ? "Saving…" : signup ? "Verify and create account" : "Reset password"}</AccountSubmit>
    </form>
    <BackToLogin />
  </AuthFrame>;
}
