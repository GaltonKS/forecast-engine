"""Create a person's account at a company, through the API.

    python scripts/create_user.py --url https://forecast-api.onrender.com \
        --tenant <tenant id> --email sam@acme.com --first-name Sam

Uses the admin or a service key from API_KEY (or --key). Asks for the
password without echoing it, so it doesn't land in shell history; or pass
--generate to make a strong one and print it once. Share it with the person
by hand until invites exist.
"""
from __future__ import annotations

import argparse
import getpass
import os
import secrets
import sys

import httpx


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True, help="API base URL")
    ap.add_argument("--key", default=os.getenv("API_KEY"), help="admin or service key (default: $API_KEY)")
    ap.add_argument("--tenant", required=True, help="tenant id")
    ap.add_argument("--email", required=True)
    ap.add_argument("--first-name", required=True)
    ap.add_argument("--generate", action="store_true", help="generate a password and print it")
    args = ap.parse_args(argv)

    if not args.key:
        print("Needs an admin or service key: set API_KEY or pass --key.", file=sys.stderr)
        return 2
    if args.generate:
        password = secrets.token_urlsafe(15)
    else:
        password = getpass.getpass("Password (12+ characters): ")
        if password != getpass.getpass("Again: "):
            print("The passwords don't match.", file=sys.stderr)
            return 2

    r = httpx.post(
        f"{args.url.rstrip('/')}/tenants/{args.tenant}/users",
        json={"email": args.email, "firstName": args.first_name, "password": password},
        headers={"Authorization": f"Bearer {args.key}"},
        timeout=30,
    )
    if r.status_code != 201:
        detail = r.json().get("detail") if r.headers.get("content-type", "").startswith("application/json") else r.text
        print(f"Failed ({r.status_code}): {detail}", file=sys.stderr)
        return 1
    user = r.json()
    print(f"Created {user['email']} (user id {user['id']}).")
    if args.generate:
        print(f"Password: {password}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
