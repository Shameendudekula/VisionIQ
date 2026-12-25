"use client";

import Link from "next/link";
import { useState, type FormEvent } from "react";
import { api } from "@/lib/api";
import { AccountError, AccountField, AccountSubmit, AuthFrame, BackToLogin } from "./Account";
import LocalMailbox from "./LocalMailbox";

const requests = {
  register: {
    title: "Create your account", action: "Create account", path: "register",
    intro: "Enter your email to get a verification link. You’ll choose a password after opening it."
  },
  forgot: {
    title: "Forgot your password?", action: "Request a reset link", path: "forgot",
    intro: "Enter the email you use for VisionIQ to request a password reset."
  },
  resend: {
    title: "Resend verification", action: "Resend verification", path: "resend-verification",
    intro: "Enter the email you used to sign up. Check your inbox for the latest link."
  }
};

export default function EmailRequest({mode}: {mode: keyof typeof requests}) {
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [address, setAddress] = useState("");
  const request = requests[mode];

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy) return;
    setBusy(true);
    setError("");
    const email = String(new FormData(event.currentTarget).get("email")).trim();
    try {
      const response = await api<{message: string}>("/auth/" + request.path, {
        method: "POST", body: JSON.stringify({email})
      });
      setAddress(email);
      setMessage(response.message);
    } catch (reason) {
      setError((reason as Error).message);
    } finally {
      setBusy(false);
    }
  }

  if (message) return <AuthFrame state="sent" title="Check your email"
    description={<p role="status">{message}</p>}>
    <div className="account-recipient"><strong>{address}</strong>
      <button type="button" onClick={() => setMessage("")}>Change email</button>
    </div>
    <LocalMailbox />
    <p className="account-meta">Check your spam folder if the link hasn’t arrived.{" "}
      {mode === "register" ? <Link href="/resend">Resend verification</Link> :
        <button type="button" onClick={() => setMessage("")}>Try again</button>}
    </p>
    <BackToLogin />
  </AuthFrame>;

  return <AuthFrame title={request.title} description={request.intro}>
    <form className="account-form" method="post" onSubmit={submit}>
      <AccountField kind="email" />
      <AccountError message={error} />
      <AccountSubmit busy={busy}>{busy ? "Requesting link…" : request.action}</AccountSubmit>
    </form>
    {mode === "register" ?
      <p className="account-switch">Already registered? <Link href="/login">Sign in</Link></p> :
      <><BackToLogin /><LocalMailbox /></>}
  </AuthFrame>;
}
