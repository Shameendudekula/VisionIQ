import { Inbox } from "lucide-react";

// Only the development Compose override supplies this public loopback port.
export default function LocalMailbox() {
  const port = process.env.NEXT_PUBLIC_MAILPIT_PORT;
  if (!port || !/^[1-9][0-9]{0,4}$/.test(port) || Number(port) > 65535) return null;
  return <div className="account-local">
    <Inbox aria-hidden="true" size={18} />
    <div><strong>Local test inbox</strong>
      <p>Open your latest verification email or reset link here. Mail stays in this installation.</p>
    </div>
    <a href={"http://localhost:" + port + "/"} target="_blank" rel="noopener noreferrer">Open Mailpit</a>
  </div>;
}
