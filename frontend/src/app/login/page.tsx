"use client";

import { useState, type FormEvent } from "react";
import { useRouter } from "next/navigation";
import Link from "next/link";
import LocalMailbox from "@/components/LocalMailbox";
import { AccountError, AccountField, AccountSubmit, AuthFrame } from "@/components/Account";
import { api } from "@/lib/api";

export default function Login() {
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const router = useRouter();

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy) return;
    setError("");
    setBusy(true);
    try {
      const fields = Object.fromEntries(new FormData(event.currentTarget));
      await api("/auth/login", {method: "POST", body: JSON.stringify(fields)});
      router.replace("/");
    } catch (reason) {
      setError((reason as Error).message);
      setBusy(false);
    }
  }

  return <AuthFrame title="Welcome back" description="Sign in to your VisionIQ workspace.">
    <form onSubmit={submit} className="account-form" method="post">
      <AccountField kind="email" />
      <AccountField kind="password" />
      <AccountError message={error} />
      <AccountSubmit busy={busy}>{busy ? "Signing in…" : "Sign in"}</AccountSubmit>
    </form>
    <p className="account-switch">New to VisionIQ? <Link href="/register">Create an account</Link></p>
    <p className="account-meta">Need a new link? <Link href="/resend">Resend verification</Link></p>
    <LocalMailbox />
  </AuthFrame>;
}
