import shutil
import tarfile
from pathlib import Path
from huggingface_hub import hf_hub_download
from tqdm import tqdm

REPO_ID = "kpurkayastha/OPRB"
DATA_ROOT = Path("data/OPRB")

def extract_flat(archive_path: str, destination: Path, allowed_suffix: str) -> int:
    destination.mkdir(parents=True, exist_ok=True)
    count = 0
    with tarfile.open(archive_path, mode="r:gz") as archive:
        for member in tqdm(archive, desc=f"Extract {destination.parent.name}/{destination.name}"):
            if not member.isfile() or not member.name.lower().endswith(allowed_suffix):
                continue
            target = destination / Path(member.name).name
            if not target.exists():
                stream = archive.extractfile(member)
                if stream is None:
                    continue
                with stream, target.open("wb") as out:
                    shutil.copyfileobj(stream, out)
            count += 1
    return count

for subset in ("text", "nontext"):  # nếu chỉ muốn test nhẹ trước trên máy nhà, sửa thành ("nontext",)
    for kind, suffix in (("img", ".jpg"), ("gt", ".txt"), ("annots", ".txt")):
        repo_path = f"test/{subset}/{kind}.tar.gz"
        print("Downloading:", repo_path)
        tar_path = hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            filename=repo_path,
            cache_dir="data/.hf_cache",  # lưu file nén vào ổ D để tránh đầy ổ C; giải nén xong xóa được
        )
        n = extract_flat(tar_path, DATA_ROOT / "test" / subset / kind, suffix)
        print(f"-> {subset}/{kind}: {n} files")