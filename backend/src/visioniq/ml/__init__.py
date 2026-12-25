"""Model adapters, registry and lifecycle (docs/model-registry.md; batch B7).

Pure: no database, no HTTP. Everything here imports **without** PyTorch, except
:mod:`visioniq.ml.rfdetr_adapter`, which imports its framework only when a model is loaded. The
API process never imports that module (tested), so it never loads detector weights.
"""
