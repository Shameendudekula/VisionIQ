"""A parent process for the parent-pause test: runs the production supervisor against a port.

``python -m tests.support.supervise_harness <port> <deadline_s>``. Prints the child's PID as
soon as it starts, then the classified report as JSON when the supervisor returns. The test
stops this process with SIGSTOP while its child is mid-conversation.
"""

import json
import sys
import time
import uuid
from datetime import UTC, datetime, timedelta

from visioniq.modules.notifications.deadline import DispatchTiming, SendDeadline
from visioniq.modules.notifications.email import (
    SmtpSender,
    SmtpTransport,
    compose_verification_email,
)
from visioniq.modules.notifications.supervisor import classify, run_smtp_child


def main() -> None:
    port, deadline_s = int(sys.argv[1]), float(sys.argv[2])
    now_m, now_w, now_db = time.monotonic(), time.time(), datetime.now(UTC)
    deadline = SendDeadline(
        event_id=uuid.uuid4(),
        lease_token=uuid.uuid4(),
        lease_expires_at=now_db + timedelta(seconds=deadline_s + 30),
        db_now=now_db,
        m0=now_m,
        m1=now_m,
        monotonic_s=now_m + deadline_s,
        wall_s=now_w + deadline_s,
    )
    sender = SmtpSender(
        SmtpTransport(host="127.0.0.1", port=port, security="none"), timing=DispatchTiming()
    )
    email = compose_verification_email(
        to="someone@example.com",
        token="T" * 43,
        public_app_url="http://localhost:3000",
        email_from="VisionIQ <no-reply@visioniq.example.com>",
    )

    def announce(pid: int) -> None:
        sys.stdout.write(json.dumps({"child_pid": pid}) + "\n")
        sys.stdout.flush()

    report = run_smtp_child(sender.payload(email), deadline, kill_grace_s=2.0, on_started=announce)
    result = classify(report)
    summary = {
        "deadline": deadline.monotonic_s,
        "events": report.events,
        "exit_status": report.exit_status,
        "killed_by_parent": report.killed_by_parent,
        "outcome": result.outcome.value,
    }
    sys.stdout.write(json.dumps(summary) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
