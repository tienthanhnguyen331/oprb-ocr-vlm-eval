"""EasyOCR (CRAFT detector + CRNN recognizer)."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from PIL import Image

from ..utils import count_parameters
from .base import BaseRecognizer, boxes_to_text


class EasyOCRRecognizer(BaseRecognizer):
    family = "ocr"

    def __init__(self, name: str, langs: Sequence[str] = ("en",), line_tol: float = 0.5, **kwargs):
        super().__init__(name, langs=list(langs), line_tol=line_tol, **kwargs)
        self.langs = list(langs)
        self.line_tol = line_tol

    def _load(self) -> None:
        import easyocr

        self.reader = easyocr.Reader(self.langs, gpu=self.device.startswith("cuda"), verbose=False)

    def predict(self, image: Image.Image) -> str:
        results = self.reader.readtext(np.asarray(image), detail=1, paragraph=False)
        return boxes_to_text(((bbox, text) for bbox, text, _conf in results), self.line_tol)

    def num_parameters(self) -> Optional[int]:
        n = count_parameters(getattr(self.reader, "detector", None),
                             getattr(self.reader, "recognizer", None)) if self._loaded else None
        return n or super().num_parameters()
