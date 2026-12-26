"""VisionIQ Public Demo: object detection and image classification with VisionIQ's own models.

Run locally from the repository root:

    streamlit run demo/streamlit_app.py
"""

import logging
import platform
from pathlib import Path
from typing import Any

import streamlit as st
from visioniq_demo import images, models, render

DET, CLS = models.DET, models.CLS

LOG = logging.getLogger("visioniq_demo")
SAMPLES_DIR = Path(__file__).parent / "samples"
SAMPLES = {
    "street-vehicles.jpg": "SUV and bus",
    "cats.jpg": "Two cats",
    "desk.jpg": "Laptop desk",
    "buffet.jpg": "Buffet table",
}
REPO = "https://github.com/Shameendudekula/VisionIQ"
LINKS = {
    "GitHub repository": REPO,
    "Architecture": f"{REPO}/blob/main/ARCHITECTURE.md",
    "Benchmarks": f"{REPO}/blob/main/README.md#benchmark-results",
    "Portfolio": "https://portfolio-shameen.vercel.app/",
}
NOTICE = (
    "VisionIQ Public Demo — resource-optimized demonstration of the complete VisionIQ "
    "computer vision platform."
)
TASKS = ("Detect objects", "Classify image")
# The detector runs once per image at this floor; the slider then filters the stored result.
# torchvision drops boxes below the cutoff before NMS and keeps the top 100, so a filtered result
# equals a fresh run at the higher cutoff whenever fewer than 100 boxes pass the floor.
SCORE_FLOOR = 0.05

st.set_page_config(
    page_title="VisionIQ Public Demo",
    page_icon=":material/center_focus_strong:",
    layout="wide",
    initial_sidebar_state="auto",
    menu_items={"About": NOTICE},
)

STYLE = """
<style>
:root { --viq-accent:#54e2b4; --viq-line:#24323d; --viq-panel:#111a22; --viq-muted:#91a2ae; }
.viq-hero { display:flex; align-items:center; gap:14px; margin:0 0 6px; }
.viq-mark { width:44px; height:44px; border-radius:13px; display:grid; place-items:center;
  border:1px solid #347e69; background:#153b32; color:var(--viq-accent); font-weight:800;
  font-size:22px; flex:none; }
.viq-hero h1 { font-size:1.7rem; line-height:1.15; margin:0; padding:0; letter-spacing:-.02em; }
.viq-hero h1 span { color:var(--viq-accent); }
.viq-tag { font:600 .68rem ui-monospace,SFMono-Regular,Menlo,monospace; letter-spacing:.12em;
  color:#78cdb0; text-transform:uppercase; }
.viq-notice { border:1px solid #28443e; background:linear-gradient(145deg,#132820,#101c20);
  border-radius:12px; padding:10px 14px; color:#c9dbd5; font-size:.92rem; margin:6px 0 4px; }
.viq-links { display:flex; flex-wrap:wrap; gap:8px; margin:10px 0 4px; }
.viq-links a { border:1px solid var(--viq-line); border-radius:99px; padding:5px 12px;
  font-size:.82rem; color:#dce7ec !important; text-decoration:none; transition:border-color .2s; }
.viq-links a:hover, .viq-links a:focus-visible { border-color:var(--viq-accent); }
.viq-muted { color:var(--viq-muted); font-size:.9rem; }
[class*="st-key-viq-card"] { border:1px solid var(--viq-line); border-radius:14px;
  background:var(--viq-panel); padding:14px 16px; animation:viq-in .35s ease-out both; }
@keyframes viq-in { from { opacity:0; transform:translateY(6px); }
  to { opacity:1; transform:none; } }
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primary"] p { color:#06231a; }
@media (max-width: 640px) {
  .st-key-viq-samples [data-testid="stHorizontalBlock"],
  [class*="st-key-viq-metrics"] [data-testid="stHorizontalBlock"] { flex-wrap:wrap; gap:.75rem; }
  .st-key-viq-samples [data-testid="stColumn"],
  [class*="st-key-viq-metrics"] [data-testid="stColumn"] {
    flex:1 1 calc(50% - .75rem) !important; min-width:calc(50% - .75rem) !important; }
}
@media (prefers-reduced-motion: reduce) {
  [class*="st-key-viq-card"] { animation:none; }
  .viq-links a { transition:none; }
}
</style>
"""


@st.cache_resource(show_spinner=False)
def inference_gate() -> models.InferenceGate:
    return models.InferenceGate()


@st.cache_resource(show_spinner=False)
def prepared_model(key: str, live: bool) -> dict[str, Any]:
    """Download (first start only), verify and load one model, once per server process.

    Exceptions are not cached, so a failed download is retried on the next request.
    """
    threads = models.configure_torch()
    load_ms = models.load_model(key, inference_gate(), live=live)
    return {"threads": threads, "load_ms": load_ms}


def header() -> None:
    st.markdown(STYLE, unsafe_allow_html=True)
    links = "".join(
        f'<a href="{url}" target="_blank" rel="noopener noreferrer">{name} ↗</a>'
        for name, url in LINKS.items()
    )
    st.markdown(
        '<div class="viq-hero"><div class="viq-mark" aria-hidden="true">V</div><div>'
        '<div class="viq-tag">Public demo · CPU inference</div>'
        "<h1>Vision<span>IQ</span> Public Demo</h1></div></div>"
        f'<div class="viq-notice">{NOTICE}</div>'
        f'<nav class="viq-links" aria-label="Project links">{links}</nav>',
        unsafe_allow_html=True,
    )


def clear_results() -> None:
    for key in ("detection", "classification", "error", "rendered"):
        st.session_state.pop(key, None)


def set_source(data: bytes, label: str) -> None:
    clear_results()
    try:
        st.session_state["decoded"] = images.load_image(data)
        st.session_state["source_label"] = label
    except images.RejectedImageError as exc:
        LOG.info("rejected image: %s", exc.reason)
        st.session_state.pop("decoded", None)
        st.session_state.pop("source_label", None)
        st.session_state["error"] = exc.message


def reset() -> None:
    for key in ("decoded", "source_label", "detection", "classification", "error", "rendered"):
        st.session_state.pop(key, None)
    st.session_state["uploader_key"] = st.session_state.get("uploader_key", 0) + 1
    st.session_state["camera_on"] = False


def uploader_key() -> str:
    return f"upload-{st.session_state.get('uploader_key', 0)}"


def on_upload() -> None:
    uploaded = st.session_state.get(uploader_key())
    if uploaded is not None:
        set_source(uploaded.getvalue(), "Your upload")


def on_camera() -> None:
    shot = st.session_state.get("camera-shot")
    if shot is not None:
        set_source(shot.getvalue(), "Camera snapshot")


def on_sample(name: str, title: str) -> None:
    set_source((SAMPLES_DIR / name).read_bytes(), f"Sample: {title}")


def _torch_version() -> str:
    import torch

    return str(torch.__version__)


def sidebar() -> None:
    with st.sidebar:
        st.subheader("Models")
        for key in (DET, CLS):
            info = models.MODELS[key]
            st.markdown(
                f"**{info.name}**  \n{info.task} · {info.training}  \n"
                f"Weights `{info.source.sha256[:10]}…` (SHA-256)"
            )
        st.caption(
            "The same checkpoints and inference function (visioniq.ml.analysis) as the full "
            "VisionIQ application, running on a shared CPU."
        )
        with st.expander("What this demo does not include"):
            st.markdown(
                "These features belong to the complete, self-hosted VisionIQ application:\n\n"
                "- live camera streaming with tracking\n"
                "- video analysis\n"
                "- accounts, workspaces and saved history\n"
                "- the model laboratory, benchmarks and comparisons\n"
                "- the experimental Trained objects classifier\n"
                "- segmentation and anomaly baselines\n\n"
                f"The [repository]({REPO}) explains how to run the full stack with Docker Compose."
            )
        with st.expander("Privacy"):
            st.markdown(
                "Images are processed on this demo's server, not in your browser. The app keeps "
                "your image and results in memory for your session only, writes no visitor image "
                "to disk and shares nothing between sessions. Reset or closing the tab discards "
                "them. The hosting provider's own infrastructure and logs are outside the app's "
                "control."
            )
        with st.expander("System status"):
            memory = models.memory_mb()
            rows = {
                "Python": platform.python_version(),
                "PyTorch": _torch_version(),
                "Process memory": (
                    f"{memory['current']:.0f} MB" if memory["current"] is not None else "n/a"
                ),
                "Peak memory": f"{memory['peak']:.0f} MB",
                "Requests waiting": str(inference_gate().waiting),
            }
            st.table([{"Item": k, "Value": v} for k, v in rows.items()])


@st.cache_data(show_spinner=False)
def thumbnail(name: str) -> bytes:
    """A uniform 4:3 preview of a bundled sample (static files only, never visitor data)."""
    from PIL import Image, ImageOps

    with Image.open(SAMPLES_DIR / name) as image:
        preview = ImageOps.fit(image.convert("RGB"), (480, 360), Image.Resampling.LANCZOS)
    return render.jpeg_bytes(preview)


def input_panel() -> None:
    with st.container(key="viq-card-input"):
        st.markdown("#### 1 · Choose an image")
        samples, upload, camera = st.tabs(["Sample images", "Upload", "Camera"])
        with samples:
            st.caption("CC0 photographs from the WordPress Photo Directory (credits in the repo).")
            columns = st.container(key="viq-samples").columns(len(SAMPLES))
            for column, (name, title) in zip(columns, SAMPLES.items(), strict=True):
                with column:
                    st.image(thumbnail(name), width="stretch", alt=f"Sample photo: {title}")
                    st.button(
                        title,
                        key=f"sample-{name}",
                        width="stretch",
                        on_click=on_sample,
                        args=(name, title),
                    )
        with upload:
            st.file_uploader(
                f"JPEG, PNG or WebP, up to {images.MAX_UPLOAD_MB} MB and "
                f"{images.MAX_PIXELS // 1_000_000} megapixels",
                type=["jpg", "jpeg", "png", "webp"],
                key=uploader_key(),
                on_change=on_upload,
                max_upload_size=images.MAX_UPLOAD_MB,
            )
            st.caption("The file's content is checked, not its name. Metadata is discarded.")
        with camera:
            st.caption("Take a single snapshot. Your browser asks for permission first.")
            if st.toggle("Enable camera", key="camera_on"):
                st.camera_input("Snapshot", key="camera-shot", on_change=on_camera)


def warm_up(key: str, live: bool) -> bool:
    """Whether the model is ready; during a cold start, show what is happening while it loads."""
    name = models.MODELS[key].name
    status = None
    if not models.is_loaded(key, live=live):
        status = st.status(f"Preparing {name}…", expanded=True)
        status.write(
            "The first request after the demo has been idle downloads the verified checkpoint "
            "from the PyTorch project and loads it on CPU. This can take a minute."
        )
    try:
        ready = prepared_model(key, live)
    except models.BusyError as exc:
        if status is not None:
            status.update(label=f"{name} is waiting for the server", state="error")
        st.warning(str(exc))
        return False
    except models.ModelUnavailableError as exc:
        if status is not None:
            status.update(label=f"{name} is unavailable", state="error")
        st.error(f"{exc} Inference is unavailable until this succeeds; please retry shortly.")
        return False
    except Exception:
        LOG.exception("model initialisation failed")
        if status is not None:
            status.update(label=f"{name} is unavailable", state="error")
        st.error("The model could not be initialised. Please try again in a minute.")
        return False
    if status is not None:
        status.update(
            label=f"{name} ready (loaded in {ready['load_ms'] / 1000:.1f} s)",
            state="complete",
            expanded=False,
        )
    return True


def run(task: str, mode: str) -> None:
    decoded: images.DecodedImage = st.session_state["decoded"]
    if task == TASKS[0]:
        key, live = DET, models.DETECTOR_MODES[mode].live
    else:
        key, live = CLS, False
    if not warm_up(key, live):
        return
    try:
        if key == DET:
            label = f"Detecting objects ({models.DETECTOR_MODES[mode].label.lower()} mode)…"
            with st.spinner(label, show_time=True):
                st.session_state["detection"] = models.detect(
                    decoded.image, SCORE_FLOOR, inference_gate(), mode
                )
                st.session_state["detection_seq"] = st.session_state.get("detection_seq", 0) + 1
        else:
            with st.spinner("Classifying image…", show_time=True):
                st.session_state["classification"] = models.classify(
                    decoded.image, inference_gate()
                )
    except models.BusyError as exc:
        st.warning(str(exc))
    except Exception:
        LOG.exception("inference failed")
        st.error("Inference failed for this image. Please try another image.")


def metrics_row(items: list[tuple[str, str]]) -> None:
    columns = st.container(key=f"viq-metrics-{len(items)}").columns(len(items))
    for column, (label, value) in zip(columns, items, strict=True):
        column.metric(label, value)


def timing_caption(timings: dict[str, float], decoded: images.DecodedImage) -> None:
    size = f"{decoded.image.width}×{decoded.image.height}"
    reduced = (
        f" (reduced from {decoded.original_size[0]}×{decoded.original_size[1]})"
        if decoded.reduced
        else ""
    )
    st.caption(
        f"Measured on this server: validation and decode {decoded.decode_ms:.0f} ms · "
        f"preprocessing {timings['pre_ms']:.0f} ms · model {timings['inference_ms']:.0f} ms · "
        f"post-processing {timings['post_ms']:.0f} ms. Input {size}{reduced}. "
        "Latency varies with server load and image content."
    )


def annotated_alt(counts: list[tuple[str, int]]) -> str:
    if not counts:
        return "Annotated image: no objects above the threshold"
    listed = ", ".join(f"{n} {label}" for label, n in counts)
    return f"Annotated image with bounding boxes: {listed}"


def rendered(
    result: models.DetectionResult, threshold: float, shown: tuple[models.Detection, ...]
) -> tuple[Any, bytes]:
    """The annotated image and its PNG, computed once per result and threshold."""
    key = (st.session_state.get("detection_seq", 0), threshold)
    cached = st.session_state.get("rendered")
    if cached is None or cached[0] != key:
        annotated = render.annotate(st.session_state["decoded"].image, shown)
        cached = (key, annotated, render.png_bytes(annotated))
        st.session_state["rendered"] = cached
    return cached[1], cached[2]


def detection_results(result: models.DetectionResult, threshold: float) -> None:
    decoded: images.DecodedImage = st.session_state["decoded"]
    shown = tuple(d for d in result.detections if d.score >= threshold)
    counts = render.counts(shown)
    annotated, png = rendered(result, threshold, shown)
    mode = models.DETECTOR_MODES[result.mode]
    with st.container(key="viq-card-detection"):
        st.markdown("#### 3 · Detection results")
        if shown:
            plural = "s" if len(shown) != 1 else ""
            st.success(f"Found {len(shown)} object{plural} at or above {threshold:.0%} confidence.")
        else:
            st.info(
                f"No objects at or above {threshold:.0%} confidence. Try a lower threshold, the "
                "Detailed mode or another image. The model knows the 80 COCO categories only."
            )
        metrics_row(
            [
                ("Objects", str(len(shown))),
                ("Distinct labels", str(len(counts))),
                ("Model inference", f"{result.timings['inference_ms']:,.0f} ms"),
                ("End to end", f"{result.timings['total_ms'] + decoded.decode_ms:,.0f} ms"),
            ]
        )
        st.caption(f"{models.MODELS[DET].name}, {mode.label} mode. {mode.description}")
        original, boxed = st.columns(2)
        original.image(decoded.image, caption="Original", width="stretch", alt="Original image")
        boxed.image(annotated, caption="Annotated", width="stretch", alt=annotated_alt(counts))
        if shown:
            chart, table = st.columns([2, 3])
            with chart:
                st.markdown("**Objects per label**")
                st.bar_chart(
                    {"Label": [c[0] for c in counts], "Count": [c[1] for c in counts]},
                    x="Label",
                    y="Count",
                    horizontal=True,
                    color="#54e2b4",
                    height=max(160, 34 * len(counts)),
                )
            with table:
                st.markdown("**Detections**")
                st.dataframe(
                    [
                        {
                            "Label": d.label,
                            "Confidence": d.score,
                            "Box (x1, y1, x2, y2)": ", ".join(f"{v:.0f}" for v in d.box),
                        }
                        for d in shown
                    ],
                    column_config={
                        "Confidence": st.column_config.ProgressColumn(
                            "Confidence", min_value=0.0, max_value=1.0, format="percent"
                        )
                    },
                    hide_index=True,
                    width="stretch",
                )
        st.download_button(
            "Download annotated image (PNG)",
            data=png,
            file_name="visioniq-detection.png",
            mime="image/png",
            icon=":material/download:",
            on_click="ignore",  # no rerun: the page stays as it is while the file downloads
        )
        timing_caption(result.timings, decoded)


def classification_results(result: models.ClassificationResult) -> None:
    decoded: images.DecodedImage = st.session_state["decoded"]
    top = result.predictions[0]
    with st.container(key="viq-card-classification"):
        st.markdown("#### 3 · Classification results")
        st.success(f"Top prediction: {top.label} ({top.score:.1%}).")
        metrics_row(
            [
                ("Top class", top.label),
                ("Probability", f"{top.score:.1%}"),
                ("Model inference", f"{result.timings['inference_ms']:,.0f} ms"),
                ("End to end", f"{result.timings['total_ms'] + decoded.decode_ms:,.0f} ms"),
            ]
        )
        picture, chart = st.columns([2, 3])
        picture.image(decoded.image, caption="Input", width="stretch", alt="Input image")
        with chart:
            st.markdown("**Top 5 ImageNet classes**")
            st.bar_chart(
                {
                    "Class": [p.label for p in result.predictions],
                    "Probability": [p.score for p in result.predictions],
                },
                x="Class",
                y="Probability",
                horizontal=True,
                color="#8eb8ff",
                height=220,
            )
            st.caption(
                "Softmax probabilities over the 1,000 ImageNet classes, not calibrated "
                "confidence. One label describes the whole image."
            )
        timing_caption(result.timings, decoded)


def main() -> None:
    header()
    sidebar()
    input_panel()
    if error := st.session_state.get("error"):
        st.error(error)
    decoded: images.DecodedImage | None = st.session_state.get("decoded")
    if decoded is None:
        st.markdown(
            '<p class="viq-muted">Choose a sample, upload an image or take a snapshot to begin.'
            "</p>",
            unsafe_allow_html=True,
        )
        return
    with st.container(key="viq-card-run"):
        st.markdown("#### 2 · Analyse")
        st.markdown(
            f"**{st.session_state.get('source_label', 'Image')}** · {decoded.format} · "
            f"{decoded.image.width}×{decoded.image.height}"
        )
        task = (
            st.segmented_control("Task", TASKS, default=TASKS[0], key="task", required=True)
            or TASKS[0]
        )
        mode = "fast"
        threshold = 0.5
        if task == TASKS[0]:
            mode_label = st.segmented_control(
                "Detector mode",
                [m.label for m in models.DETECTOR_MODES.values()],
                default="Fast",
                required=True,
                key="mode",
                help=" ".join(
                    f"{m.label}: {m.description}" for m in models.DETECTOR_MODES.values()
                ),
            )
            mode = "detailed" if mode_label == "Detailed" else "fast"
            threshold = st.slider(
                "Confidence threshold",
                min_value=SCORE_FLOOR,
                max_value=0.95,
                value=0.5,
                step=0.05,
                key="threshold",
                help="Detections below this score are hidden. Changing it filters the current "
                "result instantly; the model is not run again.",
            )
        go, clear = st.columns([3, 1])
        action = "Run detection" if task == TASKS[0] else "Run classification"
        if go.button(action, type="primary", width="stretch", icon=":material/play_arrow:"):
            run(task, mode)
        clear.button("Reset", on_click=reset, width="stretch", icon=":material/restart_alt:")
    detection = st.session_state.get("detection")
    classification = st.session_state.get("classification")
    if task == TASKS[0] and detection is not None and detection.mode == mode:
        detection_results(detection, threshold)
    elif task == TASKS[1] and classification is not None:
        classification_results(classification)


main()
