"""Import every ORM model module so ``Base.metadata`` is complete.

Alembic's ``env.py`` imports this module. Add each new ``modules/<name>/models.py`` here when it is
created; ``alembic check`` in CI fails if a model is missing a migration.
"""

from visioniq.modules.account import models as account_models
from visioniq.modules.analysis import models as analysis_models
from visioniq.modules.identity import models as identity_models
from visioniq.modules.media import models as media_models
from visioniq.modules.notifications import models as notification_models
from visioniq.modules.performance import models as performance_models

__all__ = [
    "account_models",
    "performance_models",
    "analysis_models",
    "identity_models",
    "media_models",
    "notification_models",
]
