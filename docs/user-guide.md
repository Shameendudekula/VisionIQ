# User guide

How to use each part of the VisionIQ workspace. For installation see the [deployment guide](deployment.md).

## Workspace sections

- Open Image Lab to upload JPEG, PNG or WebP images. Choose detection, classification, RGB clustering or visual irregularity analysis. Analysis jobs retains the input, options, status and results. Cancelling a running job takes effect at the next processing boundary. Wait for the cancelled status before retrying. The detection class filter affects the preview. [Saved contrast profiles](profiles.md) support normal reference selection, asynchronous fitting, history, threshold revisions, heatmaps and evaluation with your own labels. JSON contains the complete job. CSV lists all detected objects across the sampled frames or image.
- Video Lab decodes in the browser. The optional private archive stores cleaned MP4 and MOV containers separately for playback and seeking. Choose a sample rate within the 60-frame budget and a clip of at most 60 seconds. Review the timeline and tracking trails. The vertical line counts estimated crossings by direction between observed centres. GIF and WebM are sampled exports without source audio.
- Live Detection sends JPEG frames to the local server with permission. The preview and processed view run at different rates. Enable Track objects across frames before starting to use a stateful WebSocket and see session-specific IDs and counts. Stop capture when finished.
- Model Lab lists availability. A horizontal flip ensemble and plain ResNet-50 use the same weights. Performance Lab reports measured samples from a selected input. These runs measure latency, not dataset accuracy.
- Settings supports profile, theme, sessions, password changes and account removal. Account removal is irreversible.

Classical RGB k-means groups pixels by colour. Semantic class masks are outside the approved two-checkpoint scope. The two contrast methods highlight unusual colours or edges and have no industrial defect validation. Use representative normal references to assess the threshold. Neither a score nor a bounding box establishes ground truth.

## Account and workspace interface

The login, registration, verification and recovery pages share an animated illustration. The illustration uses a generated canvas and never requests camera access. The workspace overview links to Image Lab, Video Lab and Live detection. Use the menu button on narrow screens. Motion follows the browser's reduced-motion preference. The light and dark workspace themes are available in Settings.

Registration queues an automatic email for eligible addresses. Using the default development installation sends it to the local test inbox. For a real sender, follow [dedicated Gmail setup](deployment.md#dedicated-gmail-sender-without-a-custom-domain). The sender display name is VisionIQ No Reply. The actual Gmail address is visible and accepts replies. Open local links on the computer running the matching application. The setup command’s local mode starts the full workspace with the two approved checkpoints and independent data. Other devices need the public HTTPS deployment.

## Live detection

Open Live detection and sign in if prompted. Start camera checks the selected checkpoint and the relevant worker before asking the browser for camera access. The two viewfinders show when the preview and first inference arrive. For a model or service error, check Model Lab and the worker health, then retry. A camera permission error requires access in the browser and macOS. You can stop while waiting for either the camera or the first result.

Detect common objects shows the supported label list from the active model catalogue. The default score cutoff is 0.75. The browser waits for two consecutive detections of the same label at overlapping positions or with a shared track ID. Adjust the cutoff or switch off the two-frame check before starting for brief or fast-moving objects. A high score can still be wrong. The detector cannot name an object outside its 80 categories. ResNet-50 double-checks book and hair dryer labels in live mode. This can suppress genuine detections and does not guarantee rejection of all wrong labels.

For a single item, select **Match my items** and start the camera. Enter a name such as **sunscreen** below the views before saving examples. ResNet-50 checks for an exact ImageNet label. The page shows a possible match only after two strong predictions agree. Start a new session or remove all examples to return to this mode.

For a **headset**, a wrapper or another personal item, use examples. Keep the camera and background steady. Save a clear empty background, then center one item with a little room around the edges, type a name and save at least three different views. Repeat with another item or add a confusing object as a negative. Use new angles for testing. The result is a possible visual match to your examples. This mode compares one center crop at a time and does not locate multiple items. Stopping or leaving clears the examples.

## Trained objects (experimental)

An optional third live mode classifies detector regions into 80 COCO categories plus four extra labels. It needs a separately built data file and has only been evaluated on generated drawings. See [the experimental classifier guide](experimental-classifier.md).
