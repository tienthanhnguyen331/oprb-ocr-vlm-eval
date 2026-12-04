"""Model registry. Imports are lazy so a missing optional dependency (paddle, tesseract,
...) only breaks the model that needs it.

Add a model:
  1. Subclass ``BaseRecognizer`` in a new file under src/models/.
  2. Add ``"<type>": ("<module>", "<ClassName>")`` to ``_REGISTRY``.
  3. Add an entry with ``type: <type>`` in configs/models.yaml.
"""
from __future__ import annotations

import importlib
from typing import Dict

from .base import BaseRecognizer

_REGISTRY: Dict[str, tuple] = {
    # OCR
    "tesseract": ("tesseract_ocr", "TesseractRecognizer"),
    "easyocr": ("easyocr_model", "EasyOCRRecognizer"),
    "paddleocr": ("paddleocr_model", "PaddleOCRRecognizer"),
    "doctr": ("doctr_model", "DocTRRecognizer"),
    # VLM
    "hf_vlm": ("hf_vlm", "HFVLMRecognizer"),
    "florence2": ("florence2", "Florence2Recognizer"),
    "got_ocr2": ("got_ocr2", "GOTOCR2Recognizer"),
}


def available_types():
    return sorted(_REGISTRY)


def build_model(name: str, cfg: Dict, device: str = "auto") -> BaseRecognizer:
    """Create a recognizer from its configs/models.yaml entry (not loaded yet)."""
    cfg = dict(cfg)
    mtype = cfg.pop("type", None)
    if mtype not in _REGISTRY:
        raise KeyError(f"Unknown model type '{mtype}' for '{name}'. Available: {available_types()}")
    module_name, cls_name = _REGISTRY[mtype]
    module = importlib.import_module(f"{__name__}.{module_name}")
    cls = getattr(module, cls_name)
    return cls(name=name, device=device, **cfg)


__all__ = ["BaseRecognizer", "build_model", "available_types"]
