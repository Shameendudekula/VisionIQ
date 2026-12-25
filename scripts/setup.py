import os
import secrets
from pathlib import Path

path = Path(".env")
with os.fdopen(os.open(path, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600), "w") as config:
    for key in ["APP_KEY", "PG_PASSWORD"]:
        print(key, secrets.token_hex(40), sep="=", file=config)
