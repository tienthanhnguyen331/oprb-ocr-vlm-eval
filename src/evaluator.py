"""Runs a recognizer over the dataset, timing each image, and writes predictions.jsonl.

Output: <out_dir>/predictions.jsonl  one JSON line per image:
            {"sample_id", "subset", "occlusion_type", "prediction", "time_s", "error"?}
        <out_dir>/meta.json          model / hardware / run info
Runs can be resumed: images already in predictions.jsonl are skipped.
"""
from __future__ import annotations

import json
import logging
import platform
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Set

from tqdm import tqdm

from .dataset import OPRBDataset
from .models.base import BaseRecognizer
from .utils import cuda_synchronize, package_versions, save_json

logger = logging.getLogger(__name__)


def load_done_ids(pred_file: Path) -> Set[str]:
    done = set()
    if pred_file.exists():
        with open(pred_file, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # partially written last line
                if not rec.get("error"):
                    done.add(rec["sample_id"])
    return done


class Evaluator:
    def __init__(
        self,
        model: BaseRecognizer,
        dataset: OPRBDataset,
        out_dir: str | Path,
        warmup: int = 2,
        resume: bool = True,
        pred_filename: str = "predictions.jsonl",
        batch_size: int = 1,
        sync_dir: Optional[str | Path] = None,
        sync_every: int = 50,
    ):
        self.model = model
        self.dataset = dataset
        self.out_dir = Path(out_dir)
        self.warmup = warmup
        self.resume = resume
        self.pred_file = self.out_dir / pred_filename
        self.batch_size = max(1, int(batch_size))
        self.sync_dir = Path(sync_dir) if sync_dir else None
        self.sync_every = max(1, int(sync_every))

    def _sync_to_remote(self) -> None:
        if not self.sync_dir:
            return
        self.sync_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.sync_dir / f".{self.pred_file.name}.tmp"
        dst = self.sync_dir / self.pred_file.name
        shutil.copy2(self.pred_file, tmp)
        tmp.replace(dst)

    def run(self) -> Dict:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        # If resuming and a remote synced copy exists (e.g. Google Drive), pull it locally first
        if self.resume and self.sync_dir and not self.pred_file.exists():
            remote = self.sync_dir / self.pred_file.name
            if remote.exists():
                shutil.copy2(remote, self.pred_file)
                logger.info("[%s] Restored checkpoint from %s", self.model.name, remote)

        if not self.resume and self.pred_file.exists():
            self.pred_file.unlink()
        done = load_done_ids(self.pred_file) if self.resume else set()
        todo = [s for s in self.dataset if s.sample_id not in done]
        logger.info("[%s] %d done, %d to run (batch_size=%d)", self.model.name, len(done), len(todo), self.batch_size)

        meta_name = "meta.json" if self.pred_file.name == "predictions.jsonl" else f"meta.{self.pred_file.stem}.json"
        if not todo and (self.out_dir / meta_name).exists():
            from .utils import load_json
            logger.info("[%s] All samples already completed; skipping model load.", self.model.name)
            return load_json(self.out_dir / meta_name)

        t0 = time.perf_counter()
        self.model.load()
        load_time = time.perf_counter() - t0
        self._reset_peak_memory()

        # Warm-up (CUDA kernels, lazy init); not recorded
        for s in todo[: self.warmup]:
            try:
                self.model.predict(self.dataset.load_image(s))
            except Exception as e:  # noqa: BLE001
                logger.warning("Warm-up failed on %s: %s", s.sample_id, e)

        n_ok = n_err = 0
        since_sync = 0
        with open(self.pred_file, "a", encoding="utf-8") as f:
            pbar = tqdm(total=len(todo), desc=self.model.name, unit="img")
            for start in range(0, len(todo), self.batch_size):
                batch_samples = todo[start : start + self.batch_size]
                if self.batch_size == 1:
                    s = batch_samples[0]
                    rec = {
                        "sample_id": s.sample_id,
                        "subset": s.subset,
                        "occlusion_type": s.occlusion_type,
                        "occlusion_density": s.occlusion_density,
                    }
                    try:
                        image = self.dataset.load_image(s)
                        self.model.last_gen_meta = {}
                        cuda_synchronize()
                        t = time.perf_counter()
                        text = self.model.predict(image)
                        cuda_synchronize()
                        rec.update(prediction=text, time_s=time.perf_counter() - t)
                        if self.model.last_gen_meta:
                            rec.update(self.model.last_gen_meta)
                        n_ok += 1
                    except Exception as e:  # noqa: BLE001 - one bad image must not kill a long run
                        logger.exception("Failed on %s", s.sample_id)
                        rec.update(prediction="", time_s=None, error=f"{type(e).__name__}: {e}")
                        n_err += 1
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    pbar.update(1)
                    since_sync += 1
                else:
                    # Try batched inference; fall back item-by-item on OOM/error
                    try:
                        images = [self.dataset.load_image(s) for s in batch_samples]
                        cuda_synchronize()
                        t = time.perf_counter()
                        outputs = self.model.predict_batch(images)
                        cuda_synchronize()
                        per_img_t = (time.perf_counter() - t) / len(batch_samples)
                        for s, (text, meta) in zip(batch_samples, outputs):
                            rec = {
                                "sample_id": s.sample_id,
                                "subset": s.subset,
                                "occlusion_type": s.occlusion_type,
                                "occlusion_density": s.occlusion_density,
                                "prediction": text,
                                "time_s": per_img_t,
                                "batch_size": len(batch_samples),
                            }
                            if meta:
                                rec.update(meta)
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            n_ok += 1
                    except Exception as batch_exc:  # noqa: BLE001
                        logger.warning("Batch failed (%s); falling back to single-image", batch_exc)
                        try:
                            import torch
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        except ImportError:
                            pass
                        for s in batch_samples:
                            rec = {
                                "sample_id": s.sample_id,
                                "subset": s.subset,
                                "occlusion_type": s.occlusion_type,
                                "occlusion_density": s.occlusion_density,
                            }
                            try:
                                image = self.dataset.load_image(s)
                                self.model.last_gen_meta = {}
                                cuda_synchronize()
                                t = time.perf_counter()
                                text = self.model.predict(image)
                                cuda_synchronize()
                                rec.update(prediction=text, time_s=time.perf_counter() - t, batch_size=1)
                                if self.model.last_gen_meta:
                                    rec.update(self.model.last_gen_meta)
                                n_ok += 1
                            except Exception as e:  # noqa: BLE001
                                logger.exception("Failed on %s", s.sample_id)
                                rec.update(prediction="", time_s=None, error=f"{type(e).__name__}: {e}")
                                n_err += 1
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    pbar.update(len(batch_samples))
                    since_sync += len(batch_samples)

                if since_sync >= self.sync_every:
                    self._sync_to_remote()
                    since_sync = 0
            pbar.close()

        self._sync_to_remote()

        meta = {
            "model": self.model.name,
            "config": self.model.cfg,
            "num_parameters": self.model.num_parameters(),
            "load_time_s": load_time,
            "peak_gpu_memory_mb": self._peak_memory_mb(),
            "batch_size": self.batch_size,
            "pred_file": self.pred_file.name,
            "n_samples_total": len(self.dataset),
            "n_run_this_session": n_ok,
            "n_errors_this_session": n_err,
            "finished_at": datetime.now().isoformat(timespec="seconds"),
            "hardware": self._hardware(),
            "versions": package_versions("torch", "transformers", "easyocr", "python-doctr",
                                         "paddleocr", "pytesseract", "vllm"),
        }
        meta_name = "meta.json" if self.pred_file.name == "predictions.jsonl" else f"meta.{self.pred_file.stem}.json"
        save_json(meta, self.out_dir / meta_name)
        if self.sync_dir:
            self.sync_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.out_dir / meta_name, self.sync_dir / meta_name)
        return meta

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _reset_peak_memory():
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except ImportError:
            pass

    @staticmethod
    def _peak_memory_mb() -> Optional[float]:
        try:
            import torch

            if torch.cuda.is_available():
                return torch.cuda.max_memory_allocated() / 2**20
        except ImportError:
            pass
        return None

    @staticmethod
    def _hardware() -> Dict:
        info = {"platform": platform.platform(), "python": platform.python_version(),
                "cpu": platform.processor()}
        try:
            import torch

            if torch.cuda.is_available():
                info["gpu"] = torch.cuda.get_device_name(0)
        except ImportError:
            pass
        return info
