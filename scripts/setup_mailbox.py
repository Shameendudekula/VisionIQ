"""Connect a dedicated Gmail sender. Never take credentials from command arguments."""

import argparse
import getpass
import os
import re
import secrets
import smtplib
import ssl
import subprocess
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 465


def check_login(address: str, password: str) -> None:
    """Verify SMTP authentication over implicit TLS without submitting a message."""
    context = ssl.create_default_context()
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    try:
        with smtplib.SMTP_SSL(
            SMTP_HOST, SMTP_PORT, timeout=15, context=context
        ) as server:
            server.login(address, password)
    except smtplib.SMTPAuthenticationError:
        raise SystemExit(
            "Gmail refused the login. Check the address and app password."
        ) from None
    except (OSError, smtplib.SMTPException):
        raise SystemExit("Could not verify the connection to Gmail over TLS.") from None


def write_private(path: Path, text: str) -> None:
    with os.fdopen(
        os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w"
    ) as f:
        f.write(text + "\n")


def setup(folder: Path) -> None:
    if folder.exists() or folder.is_symlink():
        raise SystemExit(
            "Mailbox settings already exist. Existing files were left unchanged."
        )
    if not sys.stdin.isatty():
        raise SystemExit("Use an interactive terminal for mailbox setup.")
    address = input("Dedicated Gmail address: ").strip().lower()
    if not re.fullmatch(r"[a-z0-9]+(?:\.[a-z0-9]+)*@gmail\.com", address):
        raise SystemExit(
            "Enter the dedicated @gmail.com address without a display name."
        )
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        try:
            password = getpass.getpass("Google app password (hidden): ").replace(
                " ", ""
            )
        except getpass.GetPassWarning:
            raise SystemExit("Cannot hide the password in this terminal.") from None
    if not re.fullmatch(r"[a-zA-Z0-9]{16}", password):
        raise SystemExit("Use a 16-character Google app password.")
    check_login(address, password)
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    secret = folder / "smtp-password"
    write_private(secret, password)
    write_private(
        folder / "sender.env",
        f"VISIONIQ_SMTP_HOST={SMTP_HOST}\n"
        f"VISIONIQ_SMTP_PORT={SMTP_PORT}\n"
        "VISIONIQ_SMTP_SECURITY=ssl\n"
        f"VISIONIQ_SMTP_USERNAME={address}\n"
        f"VISIONIQ_EMAIL_FROM='VisionIQ No Reply <{address}>'\n"
        f"VISIONIQ_SMTP_PASSWORD_FILE='{secret}'",
    )
    print("Gmail accepted the login. No email was submitted.")


def start_local(folder: Path) -> None:
    """Keep local real mail separate from all test, developer and public installations."""
    local = folder / "local.env"
    if not local.exists():
        write_private(
            local,
            f"COMPOSE_PROJECT_NAME=viq_mailbox_{secrets.token_hex(6)}\n"
            f"APP_KEY={secrets.token_hex(40)}\nPG_PASSWORD={secrets.token_hex(40)}\n"
            "WEB_PORT=13869\nAPI_PORT=18869",
        )
    # Ambient provider and Compose variables must never redirect credentials or reuse QA data.
    env = {k: os.environ[k] for k in ("PATH", "HOME", "TMPDIR") if k in os.environ}
    compose = [
        "docker",
        "compose",
        "--env-file",
        str(folder / "sender.env"),
        "--env-file",
        str(local),
        "-f",
        "docker-compose.yml",
        "-f",
        "docker-compose.mailbox.yml",
    ]
    subprocess.run([*compose, "config", "--quiet"], env=env, cwd=ROOT, check=True)
    subprocess.run([*compose, "build"], env=env, cwd=ROOT, check=True)
    # A previous installation can use its verified volume without the original source.
    weights = os.environ.get("WEIGHTS_DIR")
    source = Path(weights) if weights else None
    mount = ["-v", f"{source.resolve()}:/input:ro"] if source and source.is_dir() else []
    try:
        with (ROOT / "scripts/import_models.py").open("rb") as importer:
            subprocess.run(
                [
                    *compose,
                    "run",
                    "--rm",
                    "--no-deps",
                    "-T",
                    *mount,
                    "model-worker",
                    "python",
                    "-",
                ],
                stdin=importer,
                env=env,
                cwd=ROOT,
                check=True,
            )
    except subprocess.CalledProcessError:
        raise SystemExit(
            "Model import failed. Check Docker and set WEIGHTS_DIR to the directory "
            "containing both approved checkpoints. Existing files were preserved."
        ) from None
    subprocess.run(
        [*compose, "up", "-d", "--no-build", "--wait", "--wait-timeout", "240"],
        env=env,
        cwd=ROOT,
        check=True,
    )
    print("Open http://localhost:13869/register and use an inbox you control.")
    print("This local workspace sends real email. Open links on this Mac.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--local",
        action="store_true",
        help="Start a separate local VisionIQ workspace with real email.",
    )
    args = parser.parse_args()
    folder = Path.home() / ".config" / "visioniq" / "gmail"
    if not args.local or not (folder / "sender.env").is_file():
        setup(folder)
    if args.local:
        start_local(folder)


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError):
        raise SystemExit(
            "Setup failed. Check file permissions and Docker Desktop."
        ) from None
    except (KeyboardInterrupt, EOFError):
        raise SystemExit("Setup cancelled.") from None
