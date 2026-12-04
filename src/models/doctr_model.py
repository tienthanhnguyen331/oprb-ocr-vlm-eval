"""docTR (Mindee): two-stage detection + recognition with built-in layout ordering."""
from __future__ import annotations

from typing import Optional

import numpy as np
from PIL import Image

from ..utils import count_parameters
from .base import BaseRecognizer


class DocTRRecognizer(BaseRecognizer):
    family = "ocr"

    def __init__(self, name: str, det_arch: str = "db_resnet50", reco_arch: str = "crnn_vgg16_bn",
                 assume_straight_pages: bool = True, **kwargs):
        super().__init__(name, det_arch=det_arch, reco_arch=reco_arch,
                         assume_straight_pages=assume_straight_pages, **kwargs)
        self.det_arch, self.reco_arch = det_arch, reco_arch
        self.assume_straight_pages = assume_straight_pages

    def _load(self) -> None:
        from doctr.models import ocr_predictor

        self.model = ocr_predictor(det_arch=self.det_arch, reco_arch=self.reco_arch,
                                   pretrained=True, assume_straight_pages=self.assume_straight_pages)
        if self.device.startswith("cuda"):
            self.model = self.model.to(self.device)
        self.model.eval()

    def predict(self, image: Image.Image) -> str:
        import torch

        with torch.inference_mode():
            doc = self.model([np.asarray(image)])
        return doc.render().strip()

    def num_parameters(self) -> Optional[int]:
        return (count_parameters(self.model) if self._loaded else None) or super().num_parameters()
