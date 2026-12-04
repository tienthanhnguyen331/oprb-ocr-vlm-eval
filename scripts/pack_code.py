"""Bundle lightweight project code + manifests into outputs/project_code.zip for Kaggle/Colab."""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "project_code.zip"
INCLUDE_DIRS = ("configs", "src", "scripts", "outputs/manifests")
SKIP_PARTS = {"__pycache__", ".pytest_cache"}


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for rel_dir in INCLUDE_DIRS:
            d = ROOT / rel_dir
            if not d.exists():
                continue
            for p in sorted(d.rglob("*")):
                if p.is_dir() or any(part in SKIP_PARTS for part in p.parts):
                    continue
                z.write(p, p.relative_to(ROOT))
                count += 1
    print(f"Packed {count} files -> {OUT} ({OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
