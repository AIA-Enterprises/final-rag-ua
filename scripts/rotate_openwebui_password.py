#!/usr/bin/env python3
"""Rotate the Open WebUI admin password directly in the SQLite store.

This utility avoids external dependencies by using Python's ``crypt`` module to
produce a bcrypt-compatible hash. A strong password is generated on demand
unless provided explicitly and is written to ``secrets/openwebui_admin_password``
(permissions 600) so operators can retrieve it securely.
"""

from __future__ import annotations

import argparse
import os
import secrets
import sqlite3
import stat
import string
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=DeprecationWarning)
import crypt

DEFAULT_SECRET_PATH = Path("secrets/openwebui_admin_password")
DEFAULT_DB_PATH = Path("data/openwebui/webui.db")
SAFE_CHARS = string.ascii_letters + string.digits + "!@#$%^*-_=+?"


def _generate_password(length: int) -> str:
    if length < 16:
        raise ValueError("Password length must be at least 16 characters")
    return "".join(secrets.choice(SAFE_CHARS) for _ in range(length))


def _read_secret(path: Path) -> str:
    data = path.read_text(encoding="utf-8").strip()
    if not data:
        raise ValueError(f"Password file {path} is empty")
    return data


def _write_secret(path: Path, password: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(password)
        handle.write("\n")
    os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)


def _hash_password(password: str, rounds: int) -> str:
    try:
        # Some libc builds require powers-of-two for rounds; fallback to default when unsupported.
        if rounds:
            try:
                salt = crypt.mksalt(crypt.METHOD_BLOWFISH, rounds=rounds)
            except (TypeError, ValueError):
                salt = crypt.mksalt(crypt.METHOD_BLOWFISH)
        else:
            salt = crypt.mksalt(crypt.METHOD_BLOWFISH)
    except AttributeError as exc:  # pragma: no cover - defensive guard
        raise RuntimeError("Host libc does not support bcrypt/blowfish salts") from exc
    hashed = crypt.crypt(password, salt)
    if not hashed or not hashed.startswith("$2"):
        raise RuntimeError("Failed to generate bcrypt hash via crypt module")
    return hashed


def _update_auth_record(conn: sqlite3.Connection, email: str, hashed: str, now: int) -> None:
    with conn:
        updated = conn.execute(
            "UPDATE auth SET password = ?, active = 1 WHERE email = ?",
            (hashed, email),
        )
        if updated.rowcount == 0:
            raise RuntimeError(f"No auth record found for email {email}")
        conn.execute(
            "UPDATE user SET updated_at = ? WHERE email = ?",
            (now, email),
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rotate Open WebUI admin password")
    parser.add_argument(
        "--db",
        default=str(DEFAULT_DB_PATH),
        help="Path to Open WebUI SQLite database (default: data/openwebui/webui.db)",
    )
    parser.add_argument(
        "--email",
        default="admin@example.com",
        help="Target admin email to rotate (default: admin@example.com)",
    )
    parser.add_argument(
        "--new-password",
        dest="new_password",
        help="Explicit new password to apply (discouraged for interactive terminals)",
    )
    parser.add_argument(
        "--new-password-file",
        dest="new_password_file",
        help="Read the new password from a file",
    )
    parser.add_argument(
        "--length",
        type=int,
        default=32,
        help="Length for generated password when none supplied (default: 32)",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=12,
        help="bcrypt cost factor (default: 12)",
    )
    parser.add_argument(
        "--write-secret",
        dest="secret_path",
        default=str(DEFAULT_SECRET_PATH),
        help="File to store the new password (default: secrets/openwebui_admin_password)",
    )
    parser.add_argument(
        "--no-write-secret",
        dest="write_secret",
        action="store_false",
        help="Skip writing the password to disk",
    )
    args = parser.parse_args(argv)

    db_path = Path(args.db)
    if not db_path.exists():
        raise SystemExit(f"Database not found at {db_path}")

    if args.new_password and args.new_password_file:
        raise SystemExit("Provide either --new-password or --new-password-file, not both")

    if args.new_password_file:
        new_password = _read_secret(Path(args.new_password_file))
    elif args.new_password:
        new_password = args.new_password
    else:
        new_password = _generate_password(args.length)

    hashed = _hash_password(new_password, args.rounds)

    conn = sqlite3.connect(db_path)
    try:
        _update_auth_record(conn, args.email, hashed, int(time.time()))
    finally:
        conn.close()

    if args.write_secret:
        secret_path = Path(args.secret_path)
        _write_secret(secret_path, new_password)
        print(f"[ok] Stored rotated password at {secret_path}")
    else:
        print("[ok] Password rotated; secret not written to disk")

    return 0


if __name__ == "__main__":
    sys.exit(main())
