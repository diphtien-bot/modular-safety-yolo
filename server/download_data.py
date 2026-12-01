"""
download_data.py - CHAY TREN SERVER. Tai bo du lieu tu Hugging Face, giai nen, tao data.yaml (duong dan tuyet doi).

  hf auth login        (token quyen READ la du)
  python server/download_data.py --repo-id <ten-tai-khoan>/modular-safety-yolo --root ./datasets/modular_safety
"""
import argparse
import os
import shutil
import zipfile

from huggingface_hub import snapshot_download

NAMES = ["Fire Extinguisher", "Flammable Foam Board", "Portable Fan",
         "Foot Support Object", "Spotter", "Object On Steps"]


def prepare(repo_id, root, revision=None, force=False):
    root = os.path.abspath(root)
    yaml_path = os.path.join(root, "data.yaml")
    if os.path.exists(yaml_path) and not force:
        print(f"Da co san: {yaml_path}")
        return yaml_path
    cache = os.path.join(root, "_hf")
    snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=cache, revision=revision)
    for sp in ("train", "val", "test"):
        zp = os.path.join(cache, f"{sp}.zip")
        print(f"Giai nen {zp} ...")
        with zipfile.ZipFile(zp) as z:
            z.extractall(root)
    for f in ("split_manifest.csv", "split_groups.csv", "REPORT.md", "report.json"):
        if os.path.exists(os.path.join(cache, f)):
            shutil.copy2(os.path.join(cache, f), os.path.join(root, f))
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"path: {root}\ntrain: images/train\nval: images/val\ntest: images/test\n\n")
        f.write(f"nc: {len(NAMES)}\nnames:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    for sp in ("train", "val", "test"):
        print(f"  {sp}: {len(os.listdir(os.path.join(root, 'images', sp)))} anh")
    print(f"data.yaml: {yaml_path}")
    return yaml_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--root", default="./datasets/modular_safety")
    ap.add_argument("--revision", default=None, help="Commit/tag tren HF de co dinh phien ban du lieu")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    prepare(a.repo_id, a.root, a.revision, a.force)
