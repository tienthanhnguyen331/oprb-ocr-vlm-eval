"""Offline batched vLLM evaluator for Qwen2/2.5-VL (and vLLM-supported VLMs) on Colab Pro L4/A100.

Produces the EXACT same predictions.jsonl + meta.json schema as scripts/run_eval.py,
writing locally and syncing checkpoints periodically to Google Drive (--sync_dir).

Example (Colab Pro L4):
  python scripts/run_vllm_eval.py --model qwen2.5-vl-3b \
      --manifest outputs/manifests/tier1.csv \
      --data_root /content/OPRB \
      --sync_dir /content/drive/MyDrive/OPRB_outputs
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import OPRBDataset  # noqa: E402
from src.evaluator import load_done_ids  # noqa: E402
from src.models.base import DEFAULT_OCR_PROMPT, clean_generated_text  # noqa: E402
from src.utils import (load_config, load_models_config, package_versions,  # noqa: E402
                       resolve_path, save_json, set_seed, setup_logging)

logger = logging.getLogger("run_vllm_eval")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Model key from configs/models.yaml (e.g. qwen2.5-vl-3b)")
    p.add_argument("--config", default=None)
    p.add_argument("--models_config", default=None)
    p.add_argument("--data_root", default=None)
    p.add_argument("--manifest", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--chunk_size", type=int, default=100, help="Images per vLLM offline batch")
    p.add_argument("--gpu_memory_utilization", type=float, default=0.88)
    p.add_argument("--max_model_len", type=int, default=4608)
    p.add_argument("--output_root", default=None)
    p.add_argument("--sync_dir", default=None, help="Remote dir (e.g. Drive) to copy checkpoints after each chunk")
    p.add_argument("--no_resume", action="store_true")
    return p.parse_args()


def main():
    setup_logging()
    args = parse_args()
    cfg = load_config(args.config)
    models_cfg = load_models_config(args.models_config)
    if args.model not in models_cfg:
        raise SystemExit(f"Unknown model '{args.model}'. Available: {list(models_cfg)}")
    mcfg = models_cfg[args.model]
    model_id = mcfg["model_id"]
    max_new_tokens = int(mcfg.get("max_new_tokens", 2048))
    prompt = mcfg.get("prompt", DEFAULT_OCR_PROMPT)
    proc_kw = mcfg.get("processor_kwargs", {})

    set_seed(cfg.get("eval", {}).get("sample_seed", 42))
    dataset = OPRBDataset.from_config(
        cfg["data"],
        root_override=args.data_root,
        limit=args.limit,
        manifest=args.manifest,
    )

    out_dir = resolve_path(args.output_root or cfg["output"]["root"]) / "predictions" / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_file = out_dir / "predictions.jsonl"
    sync_dir = (Path(args.sync_dir) / "predictions" / args.model) if args.sync_dir else None

    if not args.no_resume and sync_dir and not pred_file.exists():
        remote = sync_dir / "predictions.jsonl"
        if remote.exists():
            shutil.copy2(remote, pred_file)
            logger.info("Restored checkpoint from %s", remote)
    if args.no_resume and pred_file.exists():
        pred_file.unlink()

    done = load_done_ids(pred_file) if not args.no_resume else set()
    todo = [s for s in dataset if s.sample_id not in done]
    logger.info("[%s | vLLM] %d done, %d to run", args.model, len(done), len(todo))
    if not todo:
        return

    import torch
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(model_id, **proc_kw)
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    formatted_prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    llm_kwargs = dict(
        model=model_id,
        dtype="bfloat16" if torch.cuda.get_device_capability()[0] >= 8 else "float16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        limit_mm_per_prompt={"image": 1},
    )
    if proc_kw:
        mm_kw = {k: v for k, v in proc_kw.items() if k in ("min_pixels", "max_pixels")}
        if mm_kw:
            llm_kwargs["mm_processor_kwargs"] = mm_kw

    llm = LLM(**llm_kwargs)
    load_time = time.perf_counter() - t0
    sampling_params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)

    n_ok = n_err = 0
    with open(pred_file, "a", encoding="utf-8") as f:
        pbar = tqdm(total=len(todo), desc=f"{args.model} (vLLM)", unit="img")
        for start in range(0, len(todo), args.chunk_size):
            chunk = todo[start : start + args.chunk_size]
            requests = []
            valid_samples = []
            for s in chunk:
                try:
                    img = dataset.load_image(s)
                    if img.width < 28 or img.height < 28:
                        raise ValueError(f"Degenerate image size {img.width}x{img.height}")
                    requests.append({"prompt": formatted_prompt, "multi_modal_data": {"image": img}})
                    valid_samples.append(s)
                except Exception as e:  # noqa: BLE001
                    rec = {
                        "sample_id": s.sample_id,
                        "subset": s.subset,
                        "occlusion_type": s.occlusion_type,
                        "occlusion_density": s.occlusion_density,
                        "prediction": "",
                        "time_s": None,
                        "error": f"{type(e).__name__}: {e}",
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n_err += 1

            if requests:
                try:
                    t_chunk = time.perf_counter()
                    outputs = llm.generate(requests, sampling_params=sampling_params, use_tqdm=False)
                    per_img_t = (time.perf_counter() - t_chunk) / len(outputs)
                    for s, out in zip(valid_samples, outputs):
                        gen0 = out.outputs[0]
                        n_tok = len(gen0.token_ids)
                        rec = {
                            "sample_id": s.sample_id,
                            "subset": s.subset,
                            "occlusion_type": s.occlusion_type,
                            "occlusion_density": s.occlusion_density,
                            "prediction": clean_generated_text(gen0.text),
                            "time_s": per_img_t,
                            "n_gen_tokens": int(n_tok),
                            "truncated": int(n_tok) >= max_new_tokens,
                            "engine": "vllm",
                        }
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        n_ok += 1
                except Exception as chunk_exc:  # noqa: BLE001
                    logger.warning("vLLM chunk failed (%s); falling back item-by-item", chunk_exc)
                    for s, req in zip(valid_samples, requests):
                        try:
                            t1 = time.perf_counter()
                            out = llm.generate([req], sampling_params=sampling_params, use_tqdm=False)[0]
                            gen0 = out.outputs[0]
                            n_tok = len(gen0.token_ids)
                            rec = {
                                "sample_id": s.sample_id,
                                "subset": s.subset,
                                "occlusion_type": s.occlusion_type,
                                "occlusion_density": s.occlusion_density,
                                "prediction": clean_generated_text(gen0.text),
                                "time_s": time.perf_counter() - t1,
                                "n_gen_tokens": int(n_tok),
                                "truncated": int(n_tok) >= max_new_tokens,
                                "engine": "vllm",
                            }
                            n_ok += 1
                        except Exception as e:  # noqa: BLE001
                            rec = {
                                "sample_id": s.sample_id,
                                "subset": s.subset,
                                "occlusion_type": s.occlusion_type,
                                "occlusion_density": s.occlusion_density,
                                "prediction": "",
                                "time_s": None,
                                "error": f"{type(e).__name__}: {e}",
                            }
                            n_err += 1
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            pbar.update(len(chunk))

            if sync_dir:
                sync_dir.mkdir(parents=True, exist_ok=True)
                tmp = sync_dir / ".predictions.jsonl.tmp"
                shutil.copy2(pred_file, tmp)
                tmp.replace(sync_dir / "predictions.jsonl")
        pbar.close()

    meta = {
        "model": args.model,
        "engine": "vllm",
        "config": mcfg,
        "num_parameters": None,
        "load_time_s": load_time,
        "peak_gpu_memory_mb": None,
        "n_samples_total": len(dataset),
        "n_run_this_session": n_ok,
        "n_errors_this_session": n_err,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "hardware": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "versions": package_versions("torch", "transformers", "vllm"),
    }
    save_json(meta, out_dir / "meta.json")
    if sync_dir:
        sync_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_dir / "meta.json", sync_dir / "meta.json")
    logger.info("[%s | vLLM] Finished: ok=%d err=%d", args.model, n_ok, n_err)


if __name__ == "__main__":
    main()
