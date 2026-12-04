"""GOT-OCR 2.0 (General OCR Theory), native transformers port ``stepfun-ai/GOT-OCR-2.0-hf``.

An end-to-end OCR model (~580M parameters), so it sits between classic OCR and VLMs.
Needs transformers >= 4.49.
"""
from __future__ import annotations

from typing import Dict, Optional

from PIL import Image

from ..utils import count_parameters, resolve_dtype
from .base import BaseRecognizer, clean_generated_text


class GOTOCR2Recognizer(BaseRecognizer):
    family = "vlm"

    def __init__(self, name: str, model_id: str = "stepfun-ai/GOT-OCR-2.0-hf",
                 dtype: str = "bfloat16", max_new_tokens: int = 4096,
                 processor_call_kwargs: Optional[Dict] = None, **kwargs):
        super().__init__(name, model_id=model_id, dtype=dtype, max_new_tokens=max_new_tokens,
                         processor_call_kwargs=processor_call_kwargs or {}, **kwargs)
        self.model_id = model_id
        self.dtype_name = dtype
        self.max_new_tokens = max_new_tokens
        # e.g. {"crop_to_patches": True, "max_patches": 6} for dense / high-res pages
        self.processor_call_kwargs = processor_call_kwargs or {}

    def _load(self) -> None:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.dtype = resolve_dtype(self.dtype_name, self.device)
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_id, torch_dtype=self.dtype
        ).to(self.device).eval()
        tok = getattr(self.processor, "tokenizer", None)
        if tok is not None:
            tok.padding_side = "left"

    def predict(self, image: Image.Image) -> str:
        text, meta = self.predict_batch([image])[0]
        self.last_gen_meta = meta
        return text

    def predict_batch(self, images):
        import torch

        inputs = self.processor(
            list(images), return_tensors="pt", padding=True, **self.processor_call_kwargs
        ).to(self.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        in_len = inputs["input_ids"].shape[1]
        tok = self.processor.tokenizer
        stop_ids = set()
        for val in (getattr(tok, "eos_token_id", None), getattr(tok, "pad_token_id", None)):
            if isinstance(val, (list, tuple, set)):
                stop_ids.update(int(x) for x in val if x is not None)
            elif val is not None:
                stop_ids.add(int(val))
        im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end_id, int) and im_end_id >= 0:
            stop_ids.add(im_end_id)

        gen_kwargs = dict(
            do_sample=False,
            tokenizer=tok,
            stop_strings="<|im_end|>",
            max_new_tokens=self.max_new_tokens,
        )
        eos_list = [x for x in (getattr(tok, "eos_token_id", None), im_end_id)
                    if isinstance(x, int) and x >= 0]
        if eos_list:
            gen_kwargs["eos_token_id"] = list(dict.fromkeys(eos_list))

        with torch.inference_mode():
            out = self.model.generate(**inputs, **gen_kwargs)
        gen = out[:, in_len:]
        results = []
        for row_ids in gen:
            ids_list = row_ids.tolist()
            n_tok = len(ids_list)
            for idx, tid in enumerate(ids_list):
                if tid in stop_ids:
                    n_tok = idx
                    break
            raw = self.processor.decode(row_ids[:n_tok], skip_special_tokens=True)
            if "<|im_end|>" in raw:
                raw = raw.split("<|im_end|>", 1)[0]
            meta = {"n_gen_tokens": int(n_tok), "truncated": int(n_tok) >= self.max_new_tokens}
            results.append((clean_generated_text(raw), meta))
        return results

    def num_parameters(self) -> Optional[int]:
        return (count_parameters(self.model) if self._loaded else None) or super().num_parameters()
