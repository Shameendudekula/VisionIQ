"""Reusable column definitions so every table follows the same conventions.

Usage::

    class Thing(Base):
        id: Mapped[UUIDPrimaryKey]
        created_at: Mapped[CreatedAt]
"""

import uuid
from datetime import datetime
from typing import Annotated

from sqlalchemy import func
from sqlalchemy.orm import mapped_column

from visioniq.core.ids import uuid7

# UUIDv7 generated in Python (ADR-0008), so the ID is known before the INSERT is flushed.
# Also applies to Core inserts, because it is a column-level default.
UUIDPrimaryKey = Annotated[uuid.UUID, mapped_column(primary_key=True, default=uuid7)]

# Set by the database clock (transaction start time), stored as timestamptz via Base's
# type_annotation_map, so all rows share one time source regardless of app server clocks.
CreatedAt = Annotated[datetime, mapped_column(server_default=func.now())]
