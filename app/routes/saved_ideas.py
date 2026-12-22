"""Saved ideas (mobile endpoints 9 to 11).

STUB (Task 0.1): sample ideas, nothing stored. Task 1.5 copies the question
and result from the finished job into saved_ideas.
"""
from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends

from ..deps import get_tenant
from ..mobile_schema import SavedIdea, SaveIdeaIn
from ..models import Tenant
from . import _samples
from ._samples import mark_stub

router = APIRouter(dependencies=[Depends(mark_stub)])


@router.get("/tenants/{tenant_id}/saved-ideas", response_model=list[SavedIdea])
def list_saved_ideas(tenant: Tenant = Depends(get_tenant)):
    """Newest first."""
    return [_samples.saved_idea()]


@router.get("/tenants/{tenant_id}/saved-ideas/{idea_id}", response_model=SavedIdea)
def read_saved_idea(idea_id: uuid.UUID, tenant: Tenant = Depends(get_tenant)):
    return _samples.saved_idea(str(idea_id))


@router.post("/tenants/{tenant_id}/saved-ideas", response_model=SavedIdea, status_code=201)
def save_idea(body: SaveIdeaIn, tenant: Tenant = Depends(get_tenant)):
    return _samples.saved_idea(str(uuid.uuid4()), title=body.title)
