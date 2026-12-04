"""PaddleOCR (PP-OCR detector + recognizer). Works with paddleocr 2.x and 3.x.

Install: pip install paddlepaddle-gpu (or paddlepaddle for CPU) paddleocr
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from .base import BaseRecognizer, boxes_to_text


class PaddleOCRRecognizer(BaseRecognizer):
    family = "ocr"

    def __init__(self, name: str, lang: str = "en", line_tol: float = 0.5,
                 init_kwargs: Optional[Dict] = None, **kwargs):
        super().__init__(name, lang=lang, line_tol=line_tol, init_kwargs=init_kwargs or {}, **kwargs)
        self.lang = lang
        self.line_tol = line_tol
        self.init_kwargs = init_kwargs or {}

    def _load(self) -> None:
        import logging
        import paddle
        import paddleocr
        from paddleocr import PaddleOCR

        self.major = int(str(paddleocr.__version__).split(".")[0])
        self.cfg["paddleocr_version"] = paddleocr.__version__
        want_gpu = self.device.startswith("cuda") and bool(paddle.is_compiled_with_cuda())

        def _make(use_gpu: bool):
            if self.major >= 3:
                kw = dict(lang=self.lang, use_doc_orientation_classify=False,
                          use_doc_unwarping=False, use_textline_orientation=False,
                          device="gpu" if use_gpu else "cpu")
            else:
                kw = dict(lang=self.lang, use_angle_cls=False, use_gpu=use_gpu, show_log=False)
            kw.update(self.init_kwargs)
            return PaddleOCR(**kw)

        if want_gpu:
            try:
                self.ocr = _make(True)
                self.cfg["actual_device"] = "cuda"
                return
            except Exception as exc:  # noqa: BLE001 - CUDA/cuDNN mismatch fallback
                logging.getLogger(__name__).warning(
                    "PaddleOCR GPU init failed (%s) -> falling back to CPU", exc
                )
        self.ocr = _make(False)
        self.cfg["actual_device"] = "cpu"

    def _detections(self, img_bgr: np.ndarray) -> List[Tuple]:
        if self.major >= 3:
            items = []
            for res in self.ocr.predict(img_bgr):
                items.extend(zip(res["rec_polys"], res["rec_texts"]))
            return items
        result = self.ocr.ocr(img_bgr, cls=False)
        lines = (result[0] if result else None) or []
        return [(line[0], line[1][0]) for line in lines]

    def predict(self, image: Image.Image) -> str:
        img_bgr = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])  # Paddle expects BGR
        return boxes_to_text(self._detections(img_bgr), self.line_tol)
