"""Safely validate and test a PostgreSQL DATABASE_URL without logging credentials."""

from __future__ import annotations

import os
import sys
from urllib.parse import urlsplit


def inspect_database_url(raw: str) -> dict[str, object]:
    """Return non-sensitive connection-string properties or raise a generic error."""
    value = raw.strip()
    if not value:
        raise ValueError("DATABASE_URL is empty")

    try:
        parsed = urlsplit(value)
        # Accessing .port can raise ValueError for malformed or out-of-range ports.
        port = parsed.port
    except ValueError:
        raise ValueError("DATABASE_URL is malformed") from None

    if parsed.scheme not in {"postgres", "postgresql"}:
        raise ValueError("DATABASE_URL must use postgres:// or postgresql://")
    if not parsed.hostname:
        raise ValueError("DATABASE_URL must include a hostname")
    if not parsed.username:
        raise ValueError("DATABASE_URL must include a username")
    if parsed.password is None or parsed.password == "":
        raise ValueError("DATABASE_URL must include a password")
    if not parsed.path or parsed.path == "/":
        raise ValueError("DATABASE_URL must include a database name")

    return {
        "scheme": parsed.scheme,
        "host_present": bool(parsed.hostname),
        "port_present": port is not None,
        "username_present": bool(parsed.username),
        "password_present": parsed.password is not None,
        "database_present": bool(parsed.path.lstrip("/")),
    }


def main() -> int:
    raw = os.environ.get("DATABASE_URL", "")
    print("secret present:", bool(raw))
    print("has leading/trailing whitespace or newline:", raw != raw.strip() or "\n" in raw)

    try:
        details = inspect_database_url(raw)
    except ValueError as exc:
        print("DATABASE_URL format invalid:", str(exc))
        return 2

    print("scheme:", details["scheme"])
    print("host present:", details["host_present"])
    print("port explicitly present:", details["port_present"])
    print("username present:", details["username_present"])
    print("password present:", details["password_present"])
    print("database present:", details["database_present"])

    try:
        import psycopg

        with psycopg.connect(raw.strip(), connect_timeout=15) as connection:
            connection.execute("SELECT 1")
        print("CONNECTED: database authentication succeeded")
    except Exception as exc:
        # Provider exception messages can contain connection details. Never print them.
        print("CONNECT FAILED:", type(exc).__name__)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
