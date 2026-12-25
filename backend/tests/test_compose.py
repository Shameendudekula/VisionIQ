"""The Compose stack and container images.

- The notifier's stop timeout (security review F10): ``docker compose stop`` sends SIGTERM, then
  SIGKILL once ``stop_grace_period`` has passed. The notifier stops only after its current email,
  so the grace period must cover the longest possible send; a shorter one can kill it after SMTP
  accepted a message but before that was recorded, which causes a duplicate email on retry.
- The default stack runs the notifier (B6): without it there are no verification emails and no
  retention cleanup (docs/privacy.md). It sends through the SMTP provider configured in .env;
  Mailpit, the development mail sink, exists only in docker-compose.dev.yml.
- Every backend service names its database explicitly. The settings have no default database
  (Step 0; before it, the default was ``visioniq_dev``), so a service without one refuses to
  start.
- Every third-party image is pinned by digest (B6), so a rebuild cannot silently pick up a
  different image under the same tag.
"""

import re
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]  # PyYAML ships no type information

from tests.conftest import BACKEND_ROOT
from visioniq.modules.notifications.deadline import DEFAULT_TIMING

COMPOSE_FILE = BACKEND_ROOT.parent / "docker-compose.yml"
COMPOSE_DEV_FILE = BACKEND_ROOT.parent / "docker-compose.dev.yml"
# Room after the send for the finishing transaction and the process exit.
FINISH_ALLOWANCE_S = 10.0
_DURATION = re.compile(r"(\d+(?:\.\d+)?)(h|m|s|ms)")
_UNIT_S = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001}


def duration_s(value: str) -> float:
    """A Compose duration such as ``75s`` or ``1m15s``, in seconds."""
    parts = _DURATION.findall(value)
    assert parts, f"not a Compose duration: {value!r}"
    assert "".join(number + unit for number, unit in parts) == value, value
    return sum(float(number) * _UNIT_S[unit] for number, unit in parts)


def compose_service(name: str, path: Path = COMPOSE_FILE) -> dict[str, Any]:
    document = yaml.safe_load(path.read_text())
    service = document["services"][name]
    assert isinstance(service, dict)
    return service


def test_duration_parsing() -> None:
    assert duration_s("75s") == 75
    assert duration_s("1m15s") == 75
    assert duration_s("1h") == 3600


def test_the_notifier_may_finish_its_longest_send_before_it_is_killed() -> None:
    notifier = compose_service("notifier")
    longest_send_s = DEFAULT_TIMING.send_budget_s + DEFAULT_TIMING.kill_grace_s  # 62 s
    assert duration_s(notifier["stop_grace_period"]) >= longest_send_s + FINISH_ALLOWANCE_S


def test_the_stop_signal_reaches_the_notifier_itself() -> None:
    notifier = compose_service("notifier")
    # SIGTERM is what the notifier handles (SIGINT too); exec form makes Python PID 1, so no
    # shell sits in between and swallows the signal.
    assert notifier.get("stop_signal", "SIGTERM") == "SIGTERM"
    assert notifier["command"] == ["python", "-m", "visioniq.worker.outbox_dispatcher"]


def test_the_notifier_health_check_uses_the_heartbeat_check() -> None:
    """Security review F14: the container health check runs ``--check`` (heartbeat + backlog),
    and gives a new container time for its first pass before failures count."""
    healthcheck = compose_service("notifier")["healthcheck"]
    assert healthcheck["test"] == [
        "CMD",
        "python",
        "-m",
        "visioniq.worker.outbox_dispatcher",
        "--check",
    ]
    assert duration_s(healthcheck["start_period"]) >= DEFAULT_TIMING.poll_interval_s
    # Docker marks the container unhealthy after this many failed checks; together they must
    # not be shorter than one stale-heartbeat window, or a single long send could flap it.
    window_s = duration_s(healthcheck["interval"]) * healthcheck["retries"]
    assert window_s >= DEFAULT_TIMING.send_budget_s + DEFAULT_TIMING.kill_grace_s


def compose_document(path: Path = COMPOSE_FILE) -> dict[str, Any]:
    document = yaml.safe_load(path.read_text())
    assert isinstance(document, dict)
    return document


def test_the_default_stack_runs_the_notifier() -> None:
    """A plain ``docker compose up`` starts the notifier: it sends verification emails and runs
    the hourly retention cleanup."""
    notifier = compose_service("notifier")
    assert "profiles" not in notifier
    assert notifier["environment"]["VISIONIQ_EMAIL_BACKEND"] == "smtp"


def test_the_default_stack_has_no_development_mail_sink() -> None:
    """Mailpit is development infrastructure only: the default stack neither defines it nor
    points the notifier at it, so real email can never go to a sink by accident."""
    document = compose_document()
    assert "mailpit" not in document["services"]
    notifier = document["services"]["notifier"]
    assert "mailpit" not in str(notifier["environment"])
    assert "mailpit" not in notifier.get("depends_on", {})


def test_the_default_stack_takes_its_smtp_provider_from_configuration() -> None:
    """Production-style SMTP: host, port, TLS mode and credentials all come from .env. TLS is the
    default; an unset host stays empty, which the notifier refuses (core/config.py)."""
    environment = compose_service("notifier")["environment"]
    assert environment["VISIONIQ_SMTP_HOST"] == "${VISIONIQ_SMTP_HOST:-}"
    assert environment["VISIONIQ_SMTP_PORT"] == "${VISIONIQ_SMTP_PORT:-587}"
    assert environment["VISIONIQ_SMTP_SECURITY"] == "${VISIONIQ_SMTP_SECURITY:-starttls}"
    assert environment["VISIONIQ_SMTP_USERNAME"] == "${VISIONIQ_SMTP_USERNAME:-}"
    assert environment["VISIONIQ_SMTP_PASSWORD"] == "${VISIONIQ_SMTP_PASSWORD:-}"


def test_the_development_override_points_the_notifier_at_mailpit() -> None:
    dev = compose_document(COMPOSE_DEV_FILE)["services"]
    assert set(dev) == {"notifier", "mailpit", "frontend"}
    assert dev["frontend"] == {
        "build": {"args": {"NEXT_PUBLIC_MAILPIT_PORT": "${MAIL_PORT:-18059}"}}
    }
    assert "NEXT_PUBLIC_MAILPIT_PORT" not in compose_service("frontend")["build"]["args"]
    assert dev["mailpit"]["ports"] == ["127.0.0.1:${MAIL_PORT:-18059}:8025"]
    environment = dev["notifier"]["environment"]
    assert environment["VISIONIQ_SMTP_HOST"] == "mailpit"
    assert environment["VISIONIQ_SMTP_SECURITY"] == "none"
    # No credentials with plaintext SMTP (they would be refused anyway).
    assert environment["VISIONIQ_SMTP_USERNAME"] == ""
    assert environment["VISIONIQ_SMTP_PASSWORD"] == ""
    assert dev["notifier"]["depends_on"]["mailpit"]["condition"] == "service_healthy"
    assert dev["mailpit"]["healthcheck"]["test"] == ["CMD", "/mailpit", "readyz"]
    assert all(port.startswith("127.0.0.1:") for port in dev["mailpit"]["ports"])


BACKEND_SERVICES = (
    "migrate",
    "api",
    "worker",
    "notifier",
    "maintenance",
    "model-worker",
    "live-worker",
    "channel-worker",
)


def test_every_backend_service_uses_the_compose_database_only() -> None:
    """No container can reach the development database: every backend service sets its database
    URL explicitly (to the stack's own PostgreSQL service), so the settings' default
    (``visioniq_dev`` on localhost) never applies inside a container."""
    services = compose_document()["services"]
    built_from_backend = {
        name
        for name, service in services.items()
        if isinstance(service.get("build"), dict) and service["build"]["context"] == "./backend"
    }
    assert built_from_backend == set(BACKEND_SERVICES)
    for name in BACKEND_SERVICES:
        url = services[name]["environment"]["VISIONIQ_DATABASE_URL"]
        assert "@postgres:5432/" in url, name
        assert "visioniq_dev" not in url, name
    for name in ("api", "worker", "channel-worker", "live-worker", "model-worker"):
        assert services[name]["environment"]["VISIONIQ_REDIS_URL"] == "redis://redis:6379/0"


_DIGEST = re.compile(r"@sha256:[0-9a-f]{64}$")
DOCKERFILES = [BACKEND_ROOT / "Dockerfile", BACKEND_ROOT.parent / "frontend" / "Dockerfile"]
CI_WORKFLOW = BACKEND_ROOT.parent / ".github" / "workflows" / "ci.yml"


def third_party_images() -> list[str]:
    """Every image reference that is not built from this repository."""
    images = [
        service["image"]
        for path in (COMPOSE_FILE, COMPOSE_DEV_FILE)
        for service in compose_document(path)["services"].values()
        if "image" in service and "build" not in service
    ]
    for dockerfile in DOCKERFILES:
        text = dockerfile.read_text()
        images += re.findall(r"^ARG [A-Z_]+_IMAGE=(\S+)$", text, flags=re.MULTILINE)
        images += [
            ref
            for ref in re.findall(r"^FROM (\S+)", text, flags=re.MULTILINE)
            if not ref.startswith("${") and ref not in {"runtime-base"}
        ]
    workflow = yaml.safe_load(CI_WORKFLOW.read_text())
    for job in workflow["jobs"].values():
        images += [service["image"] for service in job.get("services", {}).values()]
    return images


def test_every_third_party_image_is_pinned_by_digest() -> None:
    images = third_party_images()
    # postgres, redis (Compose); mailpit (development override); python and node
    # (Dockerfiles); PostgreSQL and Redis in two CI jobs.
    assert len(images) == 9
    assert {ref.split(":")[0] for ref in images} == {
        "postgres",
        "redis",
        "axllent/mailpit",
        "python",
        "node",
    }
    unpinned = [image for image in images if not _DIGEST.search(image)]
    assert unpinned == []


def test_ci_service_containers_use_the_compose_images() -> None:
    """CI tests against exactly the PostgreSQL and Redis images the stack runs."""
    compose = {name: compose_service(name)["image"] for name in ("postgres", "redis")}
    workflow = yaml.safe_load(CI_WORKFLOW.read_text())
    for job in workflow["jobs"].values():
        for name, service in job.get("services", {}).items():
            assert service["image"] == compose[name]


def test_the_maintenance_process_runs_with_media_and_its_own_health_check() -> None:
    """B9 (owner decision C): the reaper and the media clean-up run in their own process, with the
    media volume, and Compose checks its heartbeat, not the notifier's."""
    maintenance = compose_service("maintenance")
    assert maintenance["command"] == ["python", "-m", "visioniq.worker.maintenance"]
    assert "media:/data/media" in maintenance["volumes"]
    assert maintenance["environment"]["VISIONIQ_MEDIA_ROOT"] == "/data/media"
    assert maintenance["healthcheck"]["test"] == [
        "CMD",
        "python",
        "-m",
        "visioniq.worker.maintenance",
        "--check",
    ]
    assert "profiles" not in maintenance  # part of the default stack
    assert maintenance["build"]["target"] == "api"  # no ML dependencies


def test_no_compose_service_enables_the_fake_detector() -> None:
    """The fake detector (B9) produces made-up detections: no stack turns it on by default."""
    for name, service in compose_document()["services"].items():
        environment = service.get("environment") or {}
        assert "VISIONIQ_ANALYSIS_FAKE_DETECTOR_ENABLED" not in environment, name
