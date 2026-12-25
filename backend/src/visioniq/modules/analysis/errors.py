"""Client errors for analysis requests. Messages never repeat submitted values."""

from visioniq.core.errors import AppError


class ActiveJobLimitError(AppError):
    """ADR-0013 limits: the workspace already has its maximum of unfinished jobs. No
    ``Retry-After``: the wait depends on the running jobs, not on a time window."""

    status_code = 429
    code = "active_job_limit"
    message = "This workspace already has the maximum number of unfinished analyses."


class ModelNotAvailableError(AppError):
    status_code = 422
    code = "model_not_available"
    message = "This model is not available for analyses."


class AnalysisFinishedError(AppError):
    status_code = 409
    code = "conflict"
    message = "The analysis has already finished."
