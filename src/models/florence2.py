"""Microsoft Florence-2 (task-prompted seq2seq VLM): ``<OCR>`` / ``<OCR_WITH_REGION>``.

Notes
* Input is resized to 768x768, so very dense pages lose detail.
* Output is limited to ~1024 tokens, so long pages may be cut off.
* ``microsoft/Florence-2-*`` uses remote code; if your transformers version breaks it,
  pin transformers (e.g. 4.45-4.49) or use a native-transformers port of the checkpoint.
"""
from __future__ import annotations

from typing import Optional

from PIL import Image

from ..utils import count_parameters, resolve_dtype
from .base import BaseRecognizer, boxes_to_text


class Florence2Recognizer(BaseRecognizer):
    family = "vlm"

    def __init__(self, name: str, model_id: str = "microsoft/Florence-2-base", task: str = "<OCR>",
                 dtype: str = "float16", max_new_tokens: int = 1024, num_beams: int = 3,
                 trust_remote_code: bool = True, **kwargs):
        super().__init__(name, model_id=model_id, task=task, dtype=dtype,
                         max_new_tokens=max_new_tokens, num_beams=num_beams,
                         trust_remote_code=trust_remote_code, **kwargs)
        self.model_id, self.task = model_id, task
        self.dtype_name = dtype
        self.max_new_tokens, self.num_beams = max_new_tokens, num_beams
        self.trust_remote_code = trust_remote_code

    def _load(self) -> None:
        from transformers import AutoModelForCausalLM, AutoProcessor

        self.dtype = resolve_dtype(self.dtype_name, self.device)
        self.processor = AutoProcessor.from_pretrained(self.model_id,
                                                       trust_remote_code=self.trust_remote_code)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id, torch_dtype=self.dtype, trust_remote_code=self.trust_remote_code
        ).to(self.device).eval()

    def predict(self, image: Image.Image) -> str:
        text, meta = self.predict_batch([image])[0]
        self.last_gen_meta = meta
        return text

    def predict_batch(self, images):
        import torch

        imgs = list(images)
        inputs = self.processor(
            text=[self.task] * len(imgs), images=imgs, return_tensors="pt", padding=True
        ).to(self.device)
        with torch.inference_mode():
            gen_kwargs = dict(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"].to(self.dtype),
                max_new_tokens=self.max_new_tokens,
                num_beams=self.num_beams,
                do_sample=False,
            )
            if "attention_mask" in inputs:
                gen_kwargs["attention_mask"] = inputs["attention_mask"]
            ids = self.model.generate(**gen_kwargs)
        eos_id = getattr(self.processor.tokenizer, "eos_token_id", None)
        pad_id = getattr(self.processor.tokenizer, "pad_token_id", None)
        results = []
        for row_ids, img in zip(ids, imgs):
            ids_list = row_ids.tolist()
            # Encoder-decoder: strip leading decoder_start_token (index 0) and slice before EOS/PAD
            end_idx = len(ids_list)
            for idx in range(1, len(ids_list)):
                tid = ids_list[idx]
                if (eos_id is not None and tid == eos_id) or (pad_id is not None and tid == pad_id):
                    end_idx = idx
                    break
            n_tok = max(0, end_idx - 1)
            # Keep through EOS (if present) without trailing <pad> tokens from batching
            keep_end = min(len(ids_list), end_idx + 1) if end_idx < len(ids_list) and ids_list[end_idx] == eos_id else end_idx
            raw = self.processor.batch_decode(row_ids[:keep_end].unsqueeze(0), skip_special_tokens=False)[0]
            parsed = self.processor.post_process_generation(raw, task=self.task, image_size=img.size)
            result = parsed.get(self.task, "")
            if isinstance(result, dict):
                labels = [
                    lbl.replace("</s>", "").replace("<s>", "").replace("<pad>", "")
                    for lbl in result.get("labels", [])
                ]
                text = boxes_to_text(zip(result.get("quad_boxes", []), labels))
            else:
                text = str(result).replace("</s>", "").replace("<s>", "").replace("<pad>", "").strip()
            meta = {"n_gen_tokens": int(n_tok), "truncated": int(n_tok) >= self.max_new_tokens - 2}
            results.append((text, meta))
        return results

    def num_parameters(self) -> Optional[int]:
        return (count_parameters(self.model) if self._loaded else None) or super().num_parameters()
