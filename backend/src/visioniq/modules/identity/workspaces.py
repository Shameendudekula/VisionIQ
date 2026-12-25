"""Workspace access (FR-AUTH-4; roadmap Phase 2, criterion 2; docs/security.md#workspace-access).

Every user-owned resource belongs to a workspace, and every request acts in one. The rules:

1. **The workspace a request acts in comes from its session** (:data:`CurrentWorkspaceDep` in
   :mod:`~visioniq.modules.identity.dependencies`), never from anything the client sends.
2. A workspace identifier that does arrive from a client (a path parameter) is only a lookup key
   (:data:`AccessibleWorkspaceDep`): it resolves to a workspace the signed-in user may access, or
   to ``404 not_found`` — the same answer for "malformed", "does not exist" and "belongs to someone
   else", so a response never reveals whether a workspace or resource exists.
3. **Who may access a workspace is decided in one place,** :func:`access_condition`, and applied
   inside the query, so a row the user may not access is never loaded in the first place. Today
   access means ownership (``workspaces.owner_id``); there is no membership yet. The planned
   ``workspace_members`` table (docs/database-design.md) would extend this function only.
4. **Repositories scope every query** on a workspace-owned table with :meth:`WorkspaceScope.where`
   (``select(Media).where(Media.id == media_id, scope.where(Media.workspace_id))``) and treat
   "no row" as not found.

No HTTP and no SQL execution here: the dependencies resolve scopes, repositories apply them.
"""

import uuid
from dataclasses import dataclass

from sqlalchemy import ColumnElement
from sqlalchemy.orm import InstrumentedAttribute

from visioniq.modules.identity.models import Workspace


@dataclass(frozen=True, slots=True)
class WorkspaceScope:
    """A workspace the signed-in user may act in, resolved on the server."""

    workspace_id: uuid.UUID
    user_id: uuid.UUID

    def where(
        self, column: InstrumentedAttribute[uuid.UUID] | ColumnElement[uuid.UUID]
    ) -> ColumnElement[bool]:
        """The filter that keeps a query inside this workspace (``column`` is the table's
        ``workspace_id``)."""
        return column == self.workspace_id


def access_condition(user_id: uuid.UUID) -> ColumnElement[bool]:
    """Workspaces ``user_id`` may access. Ownership only: there is no membership yet."""
    return Workspace.owner_id == user_id


def parse_workspace_id(value: str) -> uuid.UUID | None:
    """A client-supplied workspace identifier, or ``None`` if it cannot name any workspace (the
    caller answers that like an unknown one: 404, never a validation error that echoes it)."""
    try:
        return uuid.UUID(value)
    except ValueError:
        return None
