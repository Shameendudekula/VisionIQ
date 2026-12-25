from __future__ import annotations

import io
import zipfile
from collections import Counter
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, BinaryIO

from PIL import GifImagePlugin, Image, ImageDraw

from visioniq.ml.catalogue import DET
from visioniq.ml.motion import ByteTracker
from visioniq.ml.types import Detection

if TYPE_CHECKING:
    from visioniq.modules.analysis.runner import ClaimedJob


def video(
    path: BinaryIO,
    stream: io.BytesIO,
    job: ClaimedJob,
    duration: float,
    progress: Callable[[int], None],
) -> dict[str, Any]:
    from visioniq.ml.analysis import infer

    tracks: dict[int, dict[str, Any]] = {}
    frames = []
    counts: Counter[str] = Counter()
    with zipfile.ZipFile(path) as source:
        n = len(source.namelist())
        tracker = ByteTracker(frame_rate=n / duration, lost_seconds=max(1, 2 * duration / n))
        for index, name in enumerate(source.namelist()):
            progress(int(100 * index / n))
            t = float(name)
            if n > 60 or source.getinfo(name).file_size > 2 * 1024**2:
                raise ValueError("Invalid archive")
            with Image.open(io.BytesIO(source.read(name)), formats=["JPEG"]) as raw:
                if raw.width * raw.height > 960 * 720:
                    raise ValueError("Invalid dimensions")
                image = raw.convert("RGB")
            # Feed weak observations to association without publishing subthreshold boxes.
            candidates: list[dict[str, Any]] = []
            tracking = job.params["task"] == "tracking"
            result, render, times = infer(
                image,
                DET,
                job.params["threshold"],
                track_candidates=candidates if tracking else None,
            )
            items = result["detections"]
            counts.update(d["label"] for d in items)
            if tracking:
                observations = [
                    Detection(d["label_id"], d["label"], d["score"], *d["box"]) for d in candidates
                ]
                for track in tracker.update(observations):
                    if track.score < job.params["threshold"]:
                        continue
                    d = next(
                        x
                        for x in items
                        if "track" not in x
                        and x["label_id"] == track.class_id
                        and x["box"] == [track.x1, track.y1, track.x2, track.y2]
                    )
                    d["track"] = track.track_id
                    tracks.setdefault(track.track_id, dict(label=d["label"], points=[]))[
                        "points"
                    ].append([t, (track.x1 + track.x2) / 2, (track.y1 + track.y2) / 2])
                draw = ImageDraw.Draw(render)
                for d in items:
                    if "track" not in d:
                        continue
                    points = tracks[d["track"]]["points"]
                    if len(points) > 1:
                        draw.line([(x, y) for _, x, y in points], fill="yellow", width=3)
                    draw.text(
                        tuple(d["box"][2:]),
                        f"#{d['track']}",
                        anchor="rd",
                        fill="yellow",
                        stroke_width=2,
                        stroke_fill="black",
                    )
            frames.append(dict(time=t, **result, **times))
            pal = render.quantize()
            if index == 0:
                for chunk in GifImagePlugin.getheader(pal, info={"loop": 0})[0]:
                    stream.write(chunk)
            for chunk in GifImagePlugin.getdata(
                pal,
                duration=max(
                    10,
                    round(
                        1000
                        * ((float(source.namelist()[index + 1]) if index + 1 < n else duration) - t)
                    ),
                ),
                include_color_table=True,
            ):
                stream.write(chunk)
        stream.write(b";")
    return dict(
        duration=duration,
        frames=frames,
        counts=dict(counts),
        tracks=tracks,
        unique=len(tracks),
    )
