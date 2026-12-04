"""OPRB (Occluded Pages Restoration Benchmark) test-set loader.

Layout:  <root>/<split>/<subset>/{img, gt, annots}/<basename>.{jpg,txt}
Subsets: ``text`` (occlusions on text regions) and ``nontext`` (occlusions elsewhere).
"""
from __future__ import annotations

import logging
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence

from PIL import Image

logger = logging.getLogger(__name__)

DEFAULT_IGNORE_TOKEN_REGEX = r"^##LT\w+##$"  # DocBank placeholders (##LTFigure##, ##LTLine##)
_COL_SEP_RE = re.compile(r"\t| {2,}")        # gt/ uses tabs; annots/ uses 2+ spaces
_DENSITY_RE = re.compile(r"^(\d+)p(\d+)pct$")


# ------------------------------------------------------------------ annotation I/O
def _to_number(x: str):
    try:
        return float(x)
    except ValueError:
        return None


def parse_annotation_file(
    path: str | Path,
    ignore_token_regex: Optional[str] = DEFAULT_IGNORE_TOKEN_REGEX,
) -> List[Dict]:
    """Parse a DocBank/OPRB token file (one token per line, tab- or multi-space-separated).

    Returns a list of dicts: ``{"token": str, "coords": [float...], "extra": [str...]}``.
    ``coords`` holds the numeric columns that come right after the token (4–8 values
    depending on gt vs annots). ``extra`` holds the rest (font / layout label...).
    """
    ignore = re.compile(ignore_token_regex) if ignore_token_regex else None
    records: List[Dict] = []
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n\r")
            if not line.strip():
                continue
            parts = _COL_SEP_RE.split(line.strip())
            token = parts[0].strip()
            if not token or (ignore and ignore.match(token)):
                continue
            coords, extra = [], []
            for p in parts[1:]:
                p = p.strip()
                if not p:
                    continue
                v = _to_number(p)
                if v is not None and not extra:
                    coords.append(v)
                else:
                    extra.append(p)
            records.append({"token": token, "coords": coords, "extra": extra})
    return records


def parse_oprb_stem(stem: str) -> tuple[str, str]:
    """Extract (occlusion_type, occlusion_density) from OPRB filename stem.

    OPRB naming: ``{OcclusionType}__{density}__{batchId}.tar_...``
    (``Sim`` and ``Through_Stamp`` omit the density field -> ``"none"``).
    """
    if "__" not in stem:
        return "unknown", "none"
    parts = stem.split("__", 2)
    occ_type = parts[0] or "unknown"
    density = "none"
    if len(parts) >= 2:
        m = _DENSITY_RE.match(parts[1])
        if m:
            density = f"{m.group(1)}.{m.group(2)}%"
    return occ_type, density


# --------------------------------------------------------------------------- dataset
@dataclass
class Sample:
    sample_id: str                 # "<subset>/<basename>", unique across subsets
    subset: str                    # "text" | "nontext"
    image_path: Path
    gt_path: Optional[Path] = None
    annots_path: Optional[Path] = None
    occlusion_type: str = "unknown"
    occlusion_density: str = "none"
    meta: Dict = field(default_factory=dict)


class OPRBDataset:
    def __init__(
        self,
        root: str | Path,
        split: str = "test",
        subsets: Sequence[str] = ("text", "nontext"),
        image_dir: str = "img",
        gt_dir: str = "gt",
        annots_dir: Optional[str] = "annots",
        image_exts: Sequence[str] = (".jpg", ".jpeg", ".png"),
        occlusion_type_regex: Optional[str] = None,
        ignore_token_regex: Optional[str] = DEFAULT_IGNORE_TOKEN_REGEX,
        limit: Optional[int] = None,
        sample_seed: int = 42,
        manifest: Optional[str | Path] = None,
    ):
        self.root = Path(root)
        self.split = split
        self.subsets = list(subsets)
        self.image_dir, self.gt_dir, self.annots_dir = image_dir, gt_dir, annots_dir
        self.image_exts = {e.lower() for e in image_exts}
        self.occ_re = re.compile(occlusion_type_regex) if occlusion_type_regex else None
        self.ignore_token_regex = ignore_token_regex
        self.samples: List[Sample] = []
        for subset in self.subsets:
            subset_samples = self._scan_subset(subset)
            if manifest is None and limit is not None and limit < len(subset_samples):
                rng = random.Random(sample_seed)
                subset_samples = sorted(
                    rng.sample(subset_samples, limit), key=lambda s: s.sample_id
                )
            self.samples.extend(subset_samples)
        if manifest is not None:
            self.samples = self._filter_by_manifest(Path(manifest), limit=limit)
        logger.info(
            "OPRB %s: %d samples (%s)", split, len(self.samples),
            ", ".join(f"{k}={v}" for k, v in Counter(s.subset for s in self.samples).items()),
        )

    @classmethod
    def from_config(cls, data_cfg: Dict, root_override: Optional[str] = None,
                    subsets: Optional[Sequence[str]] = None, limit: Optional[int] = None,
                    sample_seed: int = 42, manifest: Optional[str | Path] = None) -> "OPRBDataset":
        from .utils import resolve_path

        return cls(
            root=resolve_path(root_override or data_cfg["root"]),
            split=data_cfg.get("split", "test"),
            subsets=subsets or data_cfg.get("subsets", ["text", "nontext"]),
            image_dir=data_cfg.get("image_dir", "img"),
            gt_dir=data_cfg.get("gt_dir", "gt"),
            annots_dir=data_cfg.get("annots_dir"),
            image_exts=data_cfg.get("image_exts", [".jpg", ".jpeg", ".png"]),
            occlusion_type_regex=data_cfg.get("occlusion_type_regex"),
            ignore_token_regex=data_cfg.get("ignore_token_regex", DEFAULT_IGNORE_TOKEN_REGEX),
            limit=limit,
            sample_seed=sample_seed,
            manifest=resolve_path(manifest) if manifest else None,
        )

    def _filter_by_manifest(self, manifest_path: Path, limit: Optional[int] = None) -> List[Sample]:
        import csv

        by_id = {s.sample_id: s for s in self.samples}
        selected: List[Sample] = []
        missing = 0
        with open(manifest_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                sid = row["sample_id"].strip()
                if sid in by_id:
                    selected.append(by_id[sid])
                else:
                    missing += 1
        if missing:
            logger.warning("Manifest %s: %d sample_ids not found in dataset", manifest_path, missing)
        if limit is not None and limit < len(selected):
            # Take evenly spaced samples so smoke tests span both text/nontext and occlusion types
            step = len(selected) / limit
            selected = [selected[int(i * step)] for i in range(limit)]
        return selected

    def shard(self, shard_id: int, num_shards: int) -> "OPRBDataset":
        """Return a shallow copy restricted to shard ``shard_id`` out of ``num_shards``."""
        if not (0 <= shard_id < num_shards):
            raise ValueError(f"Invalid shard {shard_id}/{num_shards}")
        clone = object.__new__(OPRBDataset)
        clone.__dict__.update(self.__dict__)
        clone.samples = self.samples[shard_id::num_shards]
        return clone

    # ---------------------------------------------------------------- scanning
    def _scan_subset(self, subset: str) -> List[Sample]:
        base = self.root / self.split / subset
        img_dir = base / self.image_dir
        if not img_dir.is_dir():
            raise FileNotFoundError(f"Image folder not found: {img_dir}")
        gt_dir = base / self.gt_dir
        an_dir = base / self.annots_dir if self.annots_dir else None
        out = []
        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in self.image_exts:
                continue
            stem = img_path.stem
            gt_path = gt_dir / f"{stem}.txt"
            an_path = an_dir / f"{stem}.txt" if an_dir else None
            occ_type, occ_density = self._occlusion_meta(stem)
            out.append(
                Sample(
                    sample_id=f"{subset}/{stem}",
                    subset=subset,
                    image_path=img_path,
                    gt_path=gt_path if gt_path.exists() else None,
                    annots_path=an_path if an_path and an_path.exists() else None,
                    occlusion_type=occ_type,
                    occlusion_density=occ_density,
                )
            )
        missing = sum(s.gt_path is None for s in out)
        if missing:
            logger.warning("[%s] %d/%d images have no ground-truth file", subset, missing, len(out))
        return out

    def _occlusion_meta(self, stem: str) -> tuple[str, str]:
        if self.occ_re:
            m = self.occ_re.search(stem)
            if m:
                _, density = parse_oprb_stem(stem)
                return (m.groupdict().get("type") or m.group(0)).lower(), density
            return "unknown", "none"
        return parse_oprb_stem(stem)

    # ----------------------------------------------------------------- access
    def __len__(self) -> int:
        return len(self.samples)

    def __iter__(self) -> Iterator[Sample]:
        return iter(self.samples)

    def __getitem__(self, idx: int) -> Sample:
        return self.samples[idx]

    def by_id(self) -> Dict[str, Sample]:
        return {s.sample_id: s for s in self.samples}

    @staticmethod
    def load_image(sample: Sample) -> Image.Image:
        with Image.open(sample.image_path) as im:
            return im.convert("RGB")

    def load_gt_records(self, sample: Sample) -> List[Dict]:
        if sample.gt_path is None:
            return []
        return parse_annotation_file(sample.gt_path, self.ignore_token_regex)

    def load_gt_tokens(self, sample: Sample) -> List[str]:
        return [r["token"] for r in self.load_gt_records(sample)]

    def load_gt_text(self, sample: Sample) -> str:
        """Reference text = GT tokens joined by spaces in file (reading) order."""
        return " ".join(self.load_gt_tokens(sample))

    def load_annots_tokens(self, sample: Sample) -> Optional[List[str]]:
        if sample.annots_path is None:
            return None
        return [r["token"] for r in parse_annotation_file(sample.annots_path, self.ignore_token_regex)]
