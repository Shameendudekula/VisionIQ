from typing import Any


def iou(a: list[float], b: list[float]) -> float:
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / max(1, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


class Tracker:
    def __init__(self) -> None:
        self.tracks: dict[int, dict[str, Any]] = {}

    def step(self, items: list[dict[str, Any]], index: int, t: float) -> None:
        pairs = sorted(
            (
                (iou(d["box"], v["box"]), i, k)
                for i, d in enumerate(items)
                for k, v in self.tracks.items()
                if v["label"] == d["label"] and index - v["last"] <= 2
            ),
            reverse=True,
        )
        used = set()
        for score, i, k in pairs:
            if score >= 0.25 and k not in used and "track" not in items[i]:
                items[i]["track"] = k
                used.add(k)
        for d in items:
            k = d.setdefault("track", len(self.tracks) + 1)
            track = self.tracks.setdefault(k, {"label": d["label"], "points": []})
            a, b, c, e = d["box"]
            track.update(last=index, box=d["box"])
            track["points"].append([t, (a + c) / 2, (b + e) / 2])
