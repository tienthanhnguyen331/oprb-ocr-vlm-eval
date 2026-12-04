"""Common interface for every OCR / VLM recognizer."""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from ..utils import get_device

# Aligned with the reference evaluation notebook so chat-VLM results are directly comparable.
DEFAULT_OCR_PROMPT = (
    "Transcribe all text visible on this document page in natural reading order. "
    "Return only the transcription, without introductory text or explanations. "
    "Do not describe the page, and do not invent text that you cannot read."
)


class BaseRecognizer(ABC):
    """Page-level text recognizer: one PIL image in, plain text out."""

    family: str = "unknown"  # "ocr" | "vlm"

    def __init__(self, name: str, device: str = "auto", family: Optional[str] = None,
                 params_m: Optional[float] = None, **kwargs: Any):
        self.name = name
        self.device = get_device(device)
        if family:
            self.family = family
        self.params_m = params_m
        self.cfg: Dict[str, Any] = {"family": self.family, "params_m": params_m, **kwargs}
        self._loaded = False
        self.last_gen_meta: Dict[str, Any] = {}

    # ---------------------------------------------------------------- lifecycle
    def load(self) -> None:
        if not self._loaded:
            self._load()
            self._loaded = True

    @abstractmethod
    def _load(self) -> None:
        """Load weights or engines (called once, before timing starts)."""

    @abstractmethod
    def predict(self, image: Image.Image) -> str:
        """Return the full-page transcription of ``image`` (RGB PIL image)."""

    def predict_batch(self, images: Sequence[Image.Image]) -> Sequence[Tuple[str, Dict[str, Any]]]:
        """Batch inference helper. Subclasses override for true GPU batching."""
        out = []
        for img in images:
            self.last_gen_meta = {}
            text = self.predict(img)
            out.append((text, dict(self.last_gen_meta)))
        return out

    def num_parameters(self) -> Optional[int]:
        """Parameter count. Subclasses count torch modules; else use ``params_m`` from config."""
        return int(self.params_m * 1e6) if self.params_m else None

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r}, device={self.device!r})"


# ------------------------------------------------------------------- helpers
_FENCE_RE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")


def clean_generated_text(text: str) -> str:
    """Strip artefacts that generative models often add (code fences, lead-in phrases)."""
    text = text.strip()
    text = _FENCE_RE.sub("", text).strip()
    text = re.sub(r"^(Sure[,!]?|Here is|Here's)[^\n]*:\s*\n", "", text, flags=re.IGNORECASE)
    return text.strip()


def boxes_to_text(items: Iterable[Tuple[Sequence, str]], line_tol: float = 0.5) -> str:
    """Turn (polygon, text) detections into reading-order text.

    Groups boxes into lines by vertical centre (tolerance = ``line_tol`` x median box
    height), sorts each line left to right, and sorts lines top to bottom.
    Note: this simple heuristic merges side-by-side columns into one line.
    """
    entries = []
    for poly, text in items:
        if not text or not str(text).strip():
            continue
        pts = np.asarray(poly, dtype=float).reshape(-1, 2)
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        entries.append((x0, y0, x1, y1, str(text).strip()))
    if not entries:
        return ""
    entries.sort(key=lambda e: ((e[1] + e[3]) / 2, e[0]))
    med_h = float(np.median([e[3] - e[1] for e in entries])) or 1.0

    lines, current = [], [entries[0]]
    cur_y = (entries[0][1] + entries[0][3]) / 2
    for e in entries[1:]:
        yc = (e[1] + e[3]) / 2
        if abs(yc - cur_y) <= line_tol * med_h:
            current.append(e)
            cur_y = float(np.mean([(c[1] + c[3]) / 2 for c in current]))
        else:
            lines.append(current)
            current, cur_y = [e], yc
    lines.append(current)
    return "\n".join(" ".join(c[4] for c in sorted(line, key=lambda c: c[0])) for line in lines)
