"use client";

import Link from "next/link";
import { useEffect, useRef, useState, type FormEvent } from "react";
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

  // An invitation link (/register#invite=…&email=…) fills in its address; the invitation is sent
  // with the request (invitation-only deployments need it, others ignore it). It travels in the
  // fragment, which browsers never send to a server (no request logs, no Referer), and is removed
  // from the address bar and history as soon as it has been read.
  const invite = useRef<string | null>(null);
  useEffect(() => {
    if (mode !== "register" || !window.location.hash) return;
    const params = new URLSearchParams(window.location.hash.slice(1));
    invite.current = params.get("invite");
    const invited = params.get("email");
    const field = document.getElementById("email") as HTMLInputElement | null;
    if (invited && field && !field.value) field.value = invited;
    window.history.replaceState(window.history.state, "", window.location.pathname);
  }, [mode]);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy) return;
    setBusy(true);
    setError("");
    const email = String(new FormData(event.currentTarget).get("email")).trim();
    try {
      const token = mode === "register" ? invite.current : null;
      const response = await api<{message: string}>("/auth/" + request.path, {
        method: "POST", body: JSON.stringify(token ? {email, invite: token} : {email})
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
