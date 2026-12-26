import io

from PIL import Image
from visioniq_demo import render
from visioniq_demo.models import Detection

BOXES = (
    Detection(label="car", score=0.91, box=(10.0, 40.0, 110.0, 120.0)),
    Detection(label="bus", score=0.62, box=(120.0, 30.0, 190.0, 140.0)),
    Detection(label="car", score=0.55, box=(5.0, 5.0, 30.0, 30.0)),
)


def test_annotate_draws_on_a_copy() -> None:
    image = Image.new("RGB", (200, 160), (0, 0, 0))
    out = render.annotate(image, BOXES)
    assert image.getpixel((10, 80)) == (0, 0, 0)  # the input is untouched
    assert out.size == image.size
    assert out.getpixel((10, 80)) != (0, 0, 0)  # left edge of the first box
    assert out.getpixel((60, 100)) == (0, 0, 0)  # inside the box stays clear


def test_same_label_same_colour_and_no_detections_returns_the_image() -> None:
    labels = ["car", "bus"]
    assert render.colour_for("car", labels) == render.PALETTE[0]
    assert render.colour_for("bus", labels) == render.PALETTE[1]
    image = Image.new("RGB", (40, 40), (5, 6, 7))
    assert render.annotate(image, ()).tobytes() == image.tobytes()


def test_png_export_has_no_metadata() -> None:
    data = render.png_bytes(render.annotate(Image.new("RGB", (64, 64)), BOXES[:1]))
    assert data.startswith(b"\x89PNG")
    with Image.open(io.BytesIO(data)) as decoded:
        assert decoded.size == (64, 64)
        assert not decoded.info.get("exif")
        assert not getattr(decoded, "text", {})


def test_counts_are_sorted_by_frequency_then_name() -> None:
    assert render.counts(BOXES) == [("car", 2), ("bus", 1)]
    assert render.counts(()) == []
