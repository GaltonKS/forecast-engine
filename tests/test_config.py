"""Company config (Task 1.2): GET/PUT /tenants/{id}/config backed by tenant_profiles."""
import sys
import uuid
from decimal import Decimal
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.models import TenantProfile  # noqa: E402
from app.routes.tenant_config import DEFAULT_CONFIG  # noqa: E402

ADMIN = "admin-key"
PW = "correct horse battery"

CONFIG_KEYS = {
    "id", "name", "accentColor", "vocabulary", "headlineMetrics", "panels",
    "starterQuestions", "features",
}


def h(token=ADMIN):
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def env(tmp_path):
    url = f"sqlite:///{tmp_path}/config.db"
    with TestClient(create_app(Settings(database_url=url, api_key=ADMIN, cors_origins=[]))) as c:
        acme = c.post("/tenants", json={"name": "Acme Plumbing"}, headers=h()).json()["id"]
        bravo = c.post("/tenants", json={"name": "Bravo"}, headers=h()).json()["id"]
        yield c, acme, bravo, url


def key(c, kind, tenant_id=None):
    r = c.post("/admin/keys", json={"name": "t", "kind": kind, "tenant_id": tenant_id}, headers=h())
    return r.json()["key"]


def db(url):
    return Session(create_engine(url))


def sample_body(**overrides):
    body = {
        "accentColor": "#1A6B5C",
        "vocabulary": {"cash": "money in the bank"},
        "headlineMetrics": ["revenue", "runwayDays"],
        "panels": ["cash", "metrics"],
        "starterQuestions": ["Can we hire?"],
        "features": {"ask": True},
        "cashSafetyLine": 40000,
    }
    body.update(overrides)
    return body


def test_get_defaults_when_there_is_no_profile(env):
    c, acme, _, url = env
    r = c.get(f"/tenants/{acme}/config", headers=h())
    assert r.status_code == 200, r.text
    assert "x-stub" not in r.headers
    cfg = r.json()
    assert set(cfg) == CONFIG_KEYS
    assert cfg["id"] == acme and cfg["name"] == "Acme Plumbing"
    assert cfg["accentColor"] is None
    assert cfg["vocabulary"] == {}
    assert cfg["headlineMetrics"] == DEFAULT_CONFIG["headline_metrics"]
    assert cfg["panels"] == DEFAULT_CONFIG["panels"]
    assert cfg["starterQuestions"] == DEFAULT_CONFIG["starter_questions"]
    assert cfg["features"] == {}
    assert "cashSafetyLine" not in cfg
    with db(url) as s:
        assert s.get(TenantProfile, uuid.UUID(acme)) is None


def test_put_stores_config_and_get_returns_it(env):
    c, acme, _, url = env
    body = sample_body()
    r = c.put(f"/tenants/{acme}/config", json=body, headers=h())
    assert r.status_code == 200, r.text
    assert "x-stub" not in r.headers
    saved = r.json()
    assert set(saved) == CONFIG_KEYS
    assert saved["name"] == "Acme Plumbing"
    assert saved["accentColor"] == "#1A6B5C"
    assert saved["vocabulary"] == {"cash": "money in the bank"}
    assert saved["headlineMetrics"] == ["revenue", "runwayDays"]
    assert saved["panels"] == ["cash", "metrics"]
    assert saved["starterQuestions"] == ["Can we hire?"]
    assert saved["features"] == {"ask": True}
    assert "cashSafetyLine" not in saved

    got = c.get(f"/tenants/{acme}/config", headers=h()).json()
    assert got == saved

    with db(url) as s:
        row = s.get(TenantProfile, uuid.UUID(acme))
        assert row is not None
        assert row.config["accent_color"] == "#1A6B5C"
        assert row.config["headline_metrics"] == ["revenue", "runwayDays"]
        assert "cash_safety_line" not in row.config
        assert row.cash_safety_line == Decimal("40000.00")


def test_put_replaces_an_existing_profile(env):
    c, acme, _, url = env
    assert c.put(f"/tenants/{acme}/config", json=sample_body(), headers=h()).status_code == 200
    second = sample_body(accentColor="#112233", cashSafetyLine=None, headlineMetrics=["payables"])
    r = c.put(f"/tenants/{acme}/config", json=second, headers=h())
    assert r.status_code == 200, r.text
    assert r.json()["accentColor"] == "#112233"
    assert r.json()["headlineMetrics"] == ["payables"]
    with db(url) as s:
        row = s.get(TenantProfile, uuid.UUID(acme))
        assert row.cash_safety_line is None
        assert row.config["accent_color"] == "#112233"


def test_put_rejects_unknown_metrics_and_bad_accent(env):
    c, acme, _, url = env
    bad = c.put(f"/tenants/{acme}/config", json=sample_body(headlineMetrics=["profitz"]), headers=h())
    assert bad.status_code == 422 and "profitz" in bad.json()["detail"]
    color = c.put(f"/tenants/{acme}/config", json=sample_body(accentColor="green"), headers=h())
    assert color.status_code == 422
    with db(url) as s:
        assert s.get(TenantProfile, uuid.UUID(acme)) is None


def test_put_needs_staff(env):
    c, acme, _, _ = env
    body = sample_body()
    tenant_key = key(c, "tenant", acme)
    assert c.put(f"/tenants/{acme}/config", json=body, headers=h(tenant_key)).status_code == 403
    assert c.put(f"/tenants/{acme}/config", json=body, headers=h(key(c, "service"))).status_code == 200

    created = c.post(f"/tenants/{acme}/users",
                     json={"email": "dana@acme.test", "firstName": "Dana", "password": PW},
                     headers=h())
    assert created.status_code == 201, created.text
    token = c.post("/auth/sign-in", json={"email": "dana@acme.test", "password": PW}).json()["token"]
    assert c.put(f"/tenants/{acme}/config", json=body, headers=h(token)).status_code == 403
    got = c.get(f"/tenants/{acme}/config", headers=h(token))
    assert got.status_code == 200 and got.json()["accentColor"] == "#1A6B5C"


def test_config_is_isolated_by_tenant(env):
    c, acme, bravo, _ = env
    assert c.put(f"/tenants/{acme}/config", json=sample_body(), headers=h()).status_code == 200
    acme_key = key(c, "tenant", acme)
    assert c.get(f"/tenants/{bravo}/config", headers=h(acme_key)).status_code == 404
    # Another company looks like it doesn't exist, even on staff-only writes.
    assert c.put(f"/tenants/{bravo}/config", json=sample_body(), headers=h(acme_key)).status_code == 404
    other = c.get(f"/tenants/{bravo}/config", headers=h()).json()
    assert other["name"] == "Bravo"
    assert other["headlineMetrics"] == DEFAULT_CONFIG["headline_metrics"]
    assert c.get(f"/tenants/{uuid.uuid4()}/config", headers=h()).status_code == 404
    assert c.get(f"/tenants/{acme}/config").status_code == 401
