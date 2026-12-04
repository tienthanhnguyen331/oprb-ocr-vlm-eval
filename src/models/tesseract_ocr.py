"""Tesseract OCR (LSTM engine) through pytesseract.

Needs the Tesseract binary:
  * Windows: https://github.com/UB-Mannheim/tesseract/wiki (then set `tesseract_cmd`)
  * Ubuntu/Colab: apt-get install -y tesseract-ocr
"""
from __future__ import annotations

from typing import Optional

from PIL import Image

from .base import BaseRecognizer


class TesseractRecognizer(BaseRecognizer):
    family = "ocr"

    def __init__(self, name: str, lang: str = "eng", oem: int = 1, psm: int = 3,
                 tesseract_cmd: Optional[str] = None, **kwargs):
        super().__init__(name, lang=lang, oem=oem, psm=psm, tesseract_cmd=tesseract_cmd, **kwargs)
        self.lang, self.oem, self.psm = lang, oem, psm
        self.tesseract_cmd = tesseract_cmd

    def _load(self) -> None:
        import pytesseract

        if self.tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = self.tesseract_cmd
        self._pt = pytesseract
        self.cfg["tesseract_version"] = str(pytesseract.get_tesseract_version())

    def predict(self, image: Image.Image) -> str:
        return self._pt.image_to_string(
            image, lang=self.lang, config=f"--oem {self.oem} --psm {self.psm}"
        ).strip()
