"""Generic chat-style Hugging Face VLM (Qwen2-VL, Qwen2.5-VL, SmolVLM, ...).

Uses ``AutoModelForImageTextToText`` + the processor's chat template, so most
instruction-tuned image-text-to-text checkpoints work without extra code.
"""
from __future__ import annotations

from typing import Dict, Optional

from PIL import Image

from ..utils import count_parameters, resolve_dtype
from .base import DEFAULT_OCR_PROMPT, BaseRecognizer, clean_generated_text


class HFVLMRecognizer(BaseRecognizer):
    family = "vlm"

    def __init__(self, name: str, model_id: str, prompt: str = DEFAULT_OCR_PROMPT,
                 dtype: str = "bfloat16", max_new_tokens: int = 2048,
                 processor_kwargs: Optional[Dict] = None, model_kwargs: Optional[Dict] = None,
                 attn_implementation: Optional[str] = None, **kwargs):
        super().__init__(name, model_id=model_id, prompt=prompt, dtype=dtype,
                         max_new_tokens=max_new_tokens, processor_kwargs=processor_kwargs or {},
                         model_kwargs=model_kwargs or {}, attn_implementation=attn_implementation,
                         **kwargs)
        self.model_id = model_id
        self.prompt = prompt
        self.dtype_name = dtype
        self.max_new_tokens = max_new_tokens
        self.processor_kwargs = processor_kwargs or {}
        self.model_kwargs = model_kwargs or {}
        self.attn_implementation = attn_implementation

    def _load(self) -> None:
        import torch  # noqa: F401
        from transformers import AutoProcessor

        try:
            from transformers import AutoModelForImageTextToText as AutoVLM
        except ImportError:  # older transformers
            from transformers import AutoModelForVision2Seq as AutoVLM

        self.dtype = resolve_dtype(self.dtype_name, self.device)
        self.processor = AutoProcessor.from_pretrained(self.model_id, **self.processor_kwargs)
        mkw = dict(self.model_kwargs)
        if self.attn_implementation:
            mkw["attn_implementation"] = self.attn_implementation
        self.model = AutoVLM.from_pretrained(self.model_id, torch_dtype=self.dtype, **mkw)
        self.model.to(self.device).eval()
        tok = getattr(self.processor, "tokenizer", None)
        if tok is not None:
            tok.padding_side = "left"
            if tok.pad_token_id is None and tok.eos_token_id is not None:
                tok.pad_token = tok.eos_token

    def _build_batch_inputs(self, images):
        messages = [{"role": "user", "content": [{"type": "image"},
                                                 {"type": "text", "text": self.prompt}]}]
        prompt_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        imgs = list(images)
        texts = [prompt_text] * len(imgs)
        # Idefics3Processor / SmolVLMProcessor requires nested [[img1], [img2]] for batching
        proc_cls = type(self.processor).__name__.lower()
        img_arg = [[im] for im in imgs] if ("idefics" in proc_cls or "smolvlm" in proc_cls) else imgs
        inputs = self.processor(
            text=texts, images=img_arg, padding=True, return_tensors="pt"
        ).to(self.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        return inputs

    def build_inputs(self, image: Image.Image):
        return self._build_batch_inputs([image])

    def predict(self, image: Image.Image) -> str:
        text, meta = self.predict_batch([image])[0]
        self.last_gen_meta = meta
        return text

    def predict_batch(self, images):
        import torch

        inputs = self._build_batch_inputs(images)
        in_len = inputs["input_ids"].shape[1]
        tok = getattr(self.processor, "tokenizer", None)
        stop_ids = set()
        for attr in ("eos_token_id", "pad_token_id"):
            val = getattr(tok, attr, None)
            if isinstance(val, (list, tuple, set)):
                stop_ids.update(int(x) for x in val if x is not None)
            elif val is not None:
                stop_ids.add(int(val))
        gen_eos = getattr(getattr(self.model, "generation_config", None), "eos_token_id", None)
        if isinstance(gen_eos, (list, tuple, set)):
            stop_ids.update(int(x) for x in gen_eos if x is not None)
        elif gen_eos is not None:
            stop_ids.add(int(gen_eos))

        with torch.inference_mode():
            out = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False
            )
        gen = out[:, in_len:]
        results = []
        for row_ids in gen:
            ids_list = row_ids.tolist()
            n_tok = len(ids_list)
            for idx, tid in enumerate(ids_list):
                if tid in stop_ids:
                    n_tok = idx
                    break
            raw = self.processor.decode(
                row_ids[:n_tok], skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            meta = {"n_gen_tokens": int(n_tok), "truncated": int(n_tok) >= self.max_new_tokens}
            results.append((clean_generated_text(raw), meta))
        return results

    def num_parameters(self) -> Optional[int]:
        return (count_parameters(self.model) if self._loaded else None) or super().num_parameters()
