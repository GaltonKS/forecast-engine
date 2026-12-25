"""User accounts and sessions (Task 1.1): sign-in, sign-out, lockout, the user principal."""
import sys
from datetime import timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select, update
from sqlalchemy.orm import Session

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.auth import hash_password, verify_password  # noqa: E402
from app.config import Settings  # noqa: E402
from app.limits import MemoryCounter  # noqa: E402
from app.main import create_app  # noqa: E402
from app.models import User, UserSession, utcnow  # noqa: E402

ADMIN = "admin-key"
PW = "correct horse battery"
SAMPLE = ROOT / "sample_data" / "sample_financials.csv"


def h(token=ADMIN):
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def env(tmp_path):
    url = f"sqlite:///{tmp_path}/users.db"
    with TestClient(create_app(Settings(database_url=url, api_key=ADMIN, cors_origins=[]))) as c:
        acme = c.post("/tenants", json={"name": "Acme"}, headers=h()).json()["id"]
        bravo = c.post("/tenants", json={"name": "Bravo"}, headers=h()).json()["id"]
        add_user(c, acme, "sam@acme.test")
        yield c, acme, bravo, url


def add_user(c, tenant, email, password=PW, key=ADMIN):
    r = c.post(f"/tenants/{tenant}/users", json={"email": email, "firstName": "Sam", "password": password},
               headers=h(key))
    assert r.status_code == 201, r.text
    return r.json()


def sign_in(c, email="sam@acme.test", password=PW):
    return c.post("/auth/sign-in", json={"email": email, "password": password})


def token(c, **kw):
    r = sign_in(c, **kw)
    assert r.status_code == 200, r.text
    return r.json()["token"]


def db(url):
    return Session(create_engine(url))


# ---------- passwords ----------

def test_password_hashing():
    stored = hash_password(PW)
    assert stored.startswith("scrypt$") and PW not in stored
    assert verify_password(PW, stored)
    assert not verify_password(PW + "x", stored)
    assert hash_password(PW) != stored  # per-user salt
    assert not verify_password(PW, "garbage")


# ---------- creating users ----------

def test_create_user_stores_a_hash_and_lowercase_email(env):
    c, acme, _, url = env
    u = add_user(c, acme, "  Pat@Acme.TEST ")
    assert u["email"] == "pat@acme.test" and set(u) == {"id", "firstName", "email"}
    with db(url) as s:
        row = s.scalars(select(User).where(User.email == "pat@acme.test")).one()
        assert row.password_hash.startswith("scrypt$") and PW not in row.password_hash


def test_create_user_rules(env):
    c, acme, bravo, _ = env
    body = {"email": "sam@acme.test", "firstName": "Sam", "password": PW}
    assert c.post(f"/tenants/{bravo}/users", json=body, headers=h()).status_code == 409  # emails are global
    assert c.post(f"/tenants/{acme}/users", json={**body, "email": "x@a.test", "password": "short"},
                  headers=h()).status_code == 422
    tenant_key = c.post("/admin/keys", json={"name": "t", "kind": "tenant", "tenant_id": acme},
                        headers=h()).json()["key"]
    assert c.post(f"/tenants/{acme}/users", json={**body, "email": "y@a.test"},
                  headers=h(tenant_key)).status_code == 403
    service_key = c.post("/admin/keys", json={"name": "s", "kind": "service"}, headers=h()).json()["key"]
    add_user(c, acme, "z@acme.test", key=service_key)
    # A signed-in user can't create users either.
    assert c.post(f"/tenants/{acme}/users", json={**body, "email": "w@a.test"},
                  headers=h(token(c))).status_code == 403


# ---------- sign-in ----------

def test_sign_in_returns_a_session(env):
    c, acme, _, _ = env
    r = sign_in(c, email=" SAM@acme.test ")
    assert r.status_code == 200 and "x-stub" not in r.headers
    s = r.json()
    assert set(s) == {"token", "user", "tenantId", "expiresAt"}
    assert s["token"].startswith("fes_") and s["tenantId"] == acme
    assert s["user"]["email"] == "sam@acme.test" and s["user"]["firstName"] == "Sam"
    assert s["expiresAt"].endswith("Z")


def test_wrong_password_and_unknown_email_look_the_same(env):
    c, *_ = env
    wrong, unknown = sign_in(c, password="nope"), sign_in(c, email="nobody@acme.test")
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json() == {"detail": "Check your email and password and try again."}


def test_session_is_stored_hashed(env):
    c, _, _, url = env
    t = token(c)
    with db(url) as s:
        row = s.scalars(select(UserSession)).one()
        assert row.token_hash != t and t not in row.token_hash and row.prefix == t[:12]


def test_lockout_after_ten_failures(env):
    c, *_ = env
    for _ in range(10):
        assert sign_in(c, password="nope").status_code == 401
    locked = sign_in(c)  # even the right password
    assert locked.status_code == 429 and "15 minutes" in locked.json()["detail"]
    # Unknown emails lock the same way, so the lockout doesn't reveal accounts.
    for _ in range(10):
        sign_in(c, email="ghost@acme.test")
    assert sign_in(c, email="ghost@acme.test").status_code == 429
    # Another email isn't affected.
    c.post("/tenants/{}/users".format(env[1]), json={"email": "kim@acme.test", "firstName": "Kim",
                                                      "password": PW}, headers=h())
    assert sign_in(c, email="kim@acme.test").status_code == 200


def test_success_resets_the_failure_count(env):
    c, *_ = env
    for _ in range(9):
        sign_in(c, password="nope")
    assert sign_in(c).status_code == 200
    for _ in range(9):
        sign_in(c, password="nope")
    assert sign_in(c).status_code == 200


def test_memory_counter_window_expires():
    ctr = MemoryCounter()
    assert ctr.hit("k", timedelta(seconds=60)) == 1
    assert ctr.hit("k", timedelta(seconds=60)) == 2
    assert ctr.hit("short", timedelta(seconds=0)) == 1
    assert ctr.get("short") == 0  # already expired
    ctr.reset("k")
    assert ctr.get("k") == 0


def test_disabled_user_cannot_sign_in_and_loses_sessions(env):
    c, acme, _, url = env
    t = token(c)
    with db(url) as s:
        s.execute(update(User).values(disabled_at=utcnow()))
        s.commit()
    assert sign_in(c).status_code == 401
    assert c.get(f"/tenants/{acme}/config", headers=h(t)).status_code == 401


# ---------- sessions ----------

def test_session_reaches_its_tenant(env):
    c, acme, _, _ = env
    t = token(c)
    assert c.get(f"/tenants/{acme}/config", headers=h(t)).json()["name"] == "Acme"
    assert c.get(f"/tenants/{acme}", headers=h(t)).status_code == 200


def test_session_cannot_reach_another_tenant(env):
    c, acme, bravo, _ = env
    t = token(c)
    for path in ["", "/config", "/overview", "/cash-forecast", "/saved-ideas", "/connections",
                 "/forecasts", "/actuals/monthly"]:
        r = c.get(f"/tenants/{bravo}{path}", headers=h(t))
        assert r.status_code == 404, (path, r.status_code)


def test_user_cannot_create_tenants_or_manage_keys(env):
    c, acme, _, _ = env
    t = token(c)
    assert c.post("/tenants", json={"name": "Mine"}, headers=h(t)).status_code == 403
    assert c.get("/admin/keys", headers=h(t)).status_code == 403
    assert c.post("/admin/keys", json={"name": "x", "kind": "service"}, headers=h(t)).status_code == 403
    assert c.put(f"/tenants/{acme}/config", json={"headlineMetrics": [], "panels": [], "starterQuestions": []},
                 headers=h(t)).status_code == 403


def test_user_cannot_use_server_only_routes(env):
    c, acme, _, _ = env
    t = token(c)
    up = c.post(f"/tenants/{acme}/actuals/upload", files={"file": ("d.csv", SAMPLE.read_bytes(), "text/csv")},
                headers=h(t))
    assert up.status_code == 403
    assert c.post(f"/tenants/{acme}/forecasts", json={}, headers=h(t)).status_code == 403
    assert c.post(f"/tenants/{acme}/forecast-jobs", json={}, headers=h(t)).status_code == 403
    assert c.post(f"/tenants/{acme}/scenario-jobs", json={"scenarios": []}, headers=h(t)).status_code == 403
    assert c.post(f"/tenants/{acme}/query", json={"prompt": "hi"}, headers=h(t)).status_code == 403
    assert c.get(f"/tenants/{acme}/jobs", headers=h(t)).status_code == 403


def test_expired_session_is_rejected(env):
    c, acme, _, url = env
    t = token(c)
    with db(url) as s:
        s.execute(update(UserSession).values(expires_at=utcnow() - timedelta(seconds=1)))
        s.commit()
    r = c.get(f"/tenants/{acme}/config", headers=h(t))
    assert r.status_code == 401 and "sign in again" in r.json()["detail"]


def test_sign_out_revokes_and_is_harmless_twice(env):
    c, acme, _, _ = env
    t, other = token(c), token(c)
    assert c.post("/auth/sign-out", headers=h(t)).status_code == 204
    assert c.get(f"/tenants/{acme}/config", headers=h(t)).status_code == 401
    assert c.post("/auth/sign-out", headers=h(t)).status_code == 204
    assert c.post("/auth/sign-out").status_code == 204
    # Only that session ends; the person's other devices stay signed in.
    assert c.get(f"/tenants/{acme}/config", headers=h(other)).status_code == 200


def test_made_up_session_token_is_rejected_even_on_an_open_server(tmp_path):
    url = f"sqlite:///{tmp_path}/open.db"
    with TestClient(create_app(Settings(database_url=url, api_key=None, cors_origins=[]))) as c:
        t = c.post("/tenants", json={"name": "Dev"}).json()["id"]
        assert c.get(f"/tenants/{t}/config", headers=h("fes_made_up")).status_code == 401
        assert c.get(f"/tenants/{t}/config").status_code == 200  # open dev server, no token


def test_session_last_used_is_touched(env):
    c, acme, _, url = env
    t = token(c)
    c.get(f"/tenants/{acme}/config", headers=h(t))
    with db(url) as s:
        assert s.scalars(select(UserSession)).one().last_used_at is not None


def test_create_user_script(env, monkeypatch, capsys):
    c, acme, _, url = env
    import httpx

    from scripts import create_user

    monkeypatch.setattr(httpx, "post", lambda u, **kw: c.post(u.replace("http://test", ""), **{
        k: v for k, v in kw.items() if k != "timeout"}))
    code = create_user.main(["--url", "http://test", "--key", ADMIN, "--tenant", acme,
                             "--email", "lee@acme.test", "--first-name", "Lee", "--generate"])
    out = capsys.readouterr().out
    assert code == 0 and "Created lee@acme.test" in out
    password = out.split("Password: ")[1].strip()
    assert sign_in(c, email="lee@acme.test", password=password).status_code == 200
    # Duplicate: a plain failure, not a traceback.
    code = create_user.main(["--url", "http://test", "--key", ADMIN, "--tenant", acme,
                             "--email", "lee@acme.test", "--first-name", "Lee", "--generate"])
    assert code == 1 and "already has an account" in capsys.readouterr().err


def test_valkey_counter_fails_open_when_unreachable():
    from app.limits import ValkeyCounter, make_counter

    ctr = ValkeyCounter("redis://127.0.0.1:1/0")  # nothing listens on port 1
    assert ctr.hit("k", timedelta(minutes=1)) == 0 and ctr.get("k") == 0
    ctr.reset("k")
    assert isinstance(make_counter("memory://"), MemoryCounter)
    assert isinstance(make_counter("rediss://example.test:6379"), ValkeyCounter)
