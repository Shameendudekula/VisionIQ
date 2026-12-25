import math
import resource
import sys
import time
from typing import Any
from uuid import UUID

from visioniq.modules.performance.models import PerformanceMeasurement


def observation(
    job: UUID | None,
    workspace: UUID,
    task: str,
    key: str,
    samples: list[dict[str, Any]],
    wall_ms: float,
    cpu_start: float,
) -> PerformanceMeasurement:
    def mean(short: str, long: str) -> float:
        return sum(float(s.get(short, s.get(long, 0))) for s in samples) / len(samples)

    latencies = sorted(float(s["inference_ms"]) for s in samples)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return PerformanceMeasurement(
        workspace_id=workspace,
        job_id=job,
        source="job" if job else "live",
        task=task,
        model_key=key,
        device="cpu",
        frames=len(samples),
        load_ms=samples[0].get("load_ms"),
        wall_ms=wall_ms,
        preprocess_ms=mean("pre_ms", "preprocess_ms"),
        inference_ms=mean("inference_ms", "inference_ms"),
        postprocess_ms=mean("post_ms", "postprocess_ms"),
        cpu_ms=(time.process_time() - cpu_start) * 1000,
        peak_rss_mb=rss / (1048576 if sys.platform == "darwin" else 1024),
        p95_ms=latencies[math.ceil(0.95 * len(latencies)) - 1] if len(latencies) > 1 else None,
    )
