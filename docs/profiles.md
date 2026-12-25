# Saved anomaly profiles

## Inspect an image

In Image Lab, upload distinct images of normal examples using the image uploader. Pick Anomaly detection and select local or global contrast. Open Saved contrast profiles. Select 5–32 normal images, give the profile a unique workspace name and choose Fit profile. Use similar illumination and framing to the images you will inspect. The selector shows the current media page. A binary duplicate resolves to the same media ID.

Each fit runs in the long queue. A profile starts in the building state, then becomes ready or failed. Check the fit job for progress. A cancelled, failed or stale fit cannot serve new inspections. Refit after correcting the input or worker condition. Refitting without selections reuses the saved set. With selections it replaces the set. Review Calibration history for every fit attempt and threshold edit.

Choose a new saved input and Analyze selected input with profile. The inspection job pins the profile ID, version, fit ID, method and threshold. The result gives the numeric score, decision, fraction of pixels at or above the threshold, estimated bounds and a deviation heatmap. The PNG is a visualization of the contrast operation. It does not explain an object category or root cause. A profile changes the decision boundary. It does not learn a visual representation.

Rename a profile independently of the calibration. Save current threshold to publish a new version using the selected threshold. Review or download the profile and each inspection from Calibration history. Deleting the profile removes its versions and associated jobs, keeping the uploaded source images. Deleting a reference image also removes profiles that rely on it, including earlier revisions. Deleting an inspection image removes its own results. Exports contain private measurements and internal identifiers. Store them accordingly.

## Method and evidence

Both methods derive scores from image pixels without training or additional weights. The local baseline uses a Gaussian blur with radius 6. The global baseline uses the per-channel median. The maximum absolute channel difference at each sampled pixel is scaled by 255. The image score is the 99.5th percentile of this map. The worker stores all reference scores, minimum, maximum, arithmetic mean, population standard deviation, parameters, nearest-rank 95th percentile and threshold. The default threshold is the next hundredth above that percentile, capped at 1. Saturation at 1 refuses calibration. Texture, framing, shadows and exposure can dominate scores. A boundary equal to the score counts as anomalous.

To evaluate, assign independent ground truth to completed inspections of distinct held-out inputs from one version. Both classes are required. The server rejects duplicate jobs and inputs, reference IDs, incomplete or foreign jobs, mixed versions and non-boolean labels. It reports sample size, confusion counts, precision, recall, specificity, F1 and accuracy. Precision is null without positive predictions. Labels are submitted for one calculation and are not saved. Operators remain responsible for label quality and excluding near-duplicates and related scenes. No suitable labelled industrial dataset was supplied. The automated test labels verify arithmetic and filtering only.

The historical PatchCore-specific memory bank, feature fitting and unbounded distance thresholds have no counterpart in these approved methods. Their lifecycle contracts have been migrated to measured contrast calibration. No claim of PatchCore compatibility is made.

## API under /api/v1

| Method and path | Contract |
|---|---|
| GET /anomaly-profiles | Current workspace, up to 100 profiles |
| POST /anomaly-profiles | Unique name, model_key and media_ids. Returns 202 with profile and job |
| GET /anomaly-profiles/{id} | References, latest fit, threshold, statistics and version |
| PATCH /anomaly-profiles/{id} | Name or threshold in (0, 1]. Threshold edits require a ready fit |
| POST /anomaly-profiles/{id}/refit | Optional replacement media_ids. Reject concurrent fits |
| POST /anomaly-profiles/analyze | profile_id, media_id, optional model_key and version. Stale versions return 409 |
| GET /anomaly-profiles/{id}/history or /export | Ordered versions, statistics and inspections. Export downloads JSON |
| POST /anomaly-profiles/{id}/evaluate | version and labels, each containing job_id and boolean anomalous |
| GET /analyses/{job}/export | Complete inspection result as private JSON |
| GET /jobs/{job}/annotated | Private PNG when available |
| DELETE /anomaly-profiles/{id} | Remove the profile and dependent history |

All routes require an active session. Mutations require the matching CSRF token and allowed origin. The API derives the workspace and locks it before version allocation. Jobs commit before relay publication. The runner checks its claim, progress, deadline and cancellation between images. The fitted measurements and completion status are committed together. Older inspections that predate versioning keep their original parameters and an unknown version. Historical threshold edits cannot be inferred. History responses are currently unpaginated and intended for bounded local workspaces.

## Offline ResNet-50 feasibility check

The separate scripts/probe_features.py probe runs inside the existing model worker. It verifies the local ResNet-50 checksum before use. Seven synthetic ring images produced a 7 × 2048 × 7 × 7 feature tensor before pooling and classification. Two consecutive forwards had zero maximum absolute difference on the tested CPU. The cosine distance from the normalized mean of five intact reference vectors was 0.001060 for a translated intact example and 0.102881 for the same translation with a rectangular cutout. These are illustrative distances for two generated inputs. No classification threshold was validated and no predictive performance follows. ResNet-50 can supply features without additional packages or checkpoints. This experiment is separate from the released contrast profiles.
