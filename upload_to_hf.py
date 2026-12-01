"""
upload_to_hf.py - CHAY TREN MAY CA NHAN. Day bo du lieu da dong goi len Hugging Face (repo dataset PRIVATE).

Chuan bi (1 lan):
  pip install -U huggingface_hub
  hf auth login            (ban cu: huggingface-cli login)  -> dan token quyen WRITE

Vi du:
  python upload_to_hf.py --folder "...\\1. Data\\6. YOLO_SceneSplit\\_hf_upload" --repo-id <ten-tai-khoan>/modular-safety-yolo
"""
import argparse
import os

from huggingface_hub import HfApi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True, help="Thu muc _hf_upload do prepare_dataset.py --zip tao ra")
    ap.add_argument("--repo-id", required=True, help="vd: myname/modular-safety-yolo")
    ap.add_argument("--public", action="store_true", help="Mac dinh PRIVATE. Chi bat neu duoc phep cong khai du lieu")
    ap.add_argument("--message", default="Upload scene-level split")
    args = ap.parse_args()

    files = sorted(os.listdir(args.folder))
    print("Se upload:", files)
    api = HfApi()
    api.create_repo(args.repo_id, repo_type="dataset", private=not args.public, exist_ok=True)

    try:
        # Co the tiep tuc neu bi ngat mang (huggingface_hub >= 0.25)
        api.upload_large_folder(repo_id=args.repo_id, repo_type="dataset", folder_path=args.folder)
    except (AttributeError, TypeError):
        api.upload_folder(repo_id=args.repo_id, repo_type="dataset", folder_path=args.folder,
                          commit_message=args.message)
    print(f"Xong: https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
