"""Long-lived media resources of the API process, created in the app lifespan.

Uploads are bounded twice over: a request must hold one of ``upload_concurrency`` slots while its
body is read, validated and stored, and the CPU-bound work (decoding, cleaning, writing) runs in
an executor with exactly that many threads, so it never queues behind other requests and never
runs on the event loop (ADR-0013: "a dedicated thread pool with a concurrency cap").
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack
from dataclasses import dataclass

from visioniq.core.config import Settings
from visioniq.storage.base import StorageBackend
from visioniq.storage.local import LocalStorage


@dataclass(frozen=True, slots=True)
class MediaResources:
    storage: StorageBackend
    executor: ThreadPoolExecutor
    upload_slots: asyncio.Semaphore
    max_image_bytes: int
    max_image_pixels: int
    max_video_bytes: int = 64 * 1024**2


def create_media_resources(settings: Settings, stack: AsyncExitStack) -> MediaResources:
    executor = ThreadPoolExecutor(
        max_workers=settings.upload_concurrency, thread_name_prefix="visioniq-media"
    )
    stack.callback(executor.shutdown, wait=True, cancel_futures=True)
    return MediaResources(
        storage=LocalStorage(settings.media_root, min_free_bytes=settings.media_min_free_bytes),
        executor=executor,
        upload_slots=asyncio.Semaphore(settings.upload_concurrency),
        max_image_bytes=settings.max_image_bytes,
        max_video_bytes=settings.max_video_bytes,
        max_image_pixels=settings.max_image_pixels,
    )
