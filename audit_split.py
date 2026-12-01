"""
audit_split.py - Kiem tra ro ri cua MOT bo du lieu YOLO bat ky (cu hoac moi).

Do 3 thu:
  (1) Anh trung MD5 giua cac tap.
  (2) Khoang cach dHash 256-bit nho nhat tu moi anh val/test toi tap train
      (<= 10 bit ~ cung 1 khung hinh; <= 20 bit ~ cung canh, nguoi/vat chi xe dich nhe).
  (3) So NGAY QUAY / CLIP xuat hien dong thoi o train va val/test (doc tu ten file).

Ho tro 2 kieu thu muc:  <root>/images/<split>   hoac   <root>/<split>/images

Vi du (so sanh bo cu voi bo moi):
  python audit_split.py --root "...\\1. Data\\5. YOLO_Dataset_StrictClean"
  python audit_split.py --root "...\\1. Data\\6. YOLO_SceneSplit"
"""
import argparse
import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from common import IMG_EXTS, image_signature, min_dist_to

RE_SESS = re.compile(r"[A-Za-z]-(\d{6})_([A-Za-z]+\d+)_([A-Za-z]-\d+)_(\d+)_\d+")


def find_split_dir(root, sp):
    for d in (os.path.join(root, "images", sp), os.path.join(root, sp, "images")):
        if os.path.isdir(d):
            return d
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    files = {}
    for sp in ("train", "val", "test"):
        d = find_split_dir(args.root, sp)
        if d:
            files[sp] = [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.lower().endswith(IMG_EXTS)]
    print({k: len(v) for k, v in files.items()})

    sig = {}
    allp = [p for v in files.values() for p in v]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(image_signature, allp, chunksize=16):
            sig[r[0]] = r

    md5 = {sp: {sig[p][1] for p in v if sig[p][1]} for sp, v in files.items()}
    H = {sp: np.stack([sig[p][2] for p in v if sig[p][2] is not None]) for sp, v in files.items()}

    def keys(sp, level):
        out = set()
        for p in files[sp]:
            m = RE_SESS.search(os.path.basename(p))
            if m:
                out.add(m.group(1) if level == "date" else "_".join(m.groups()))
        return out

    print("\n=========== KET QUA ===========")
    for sp in ("val", "test"):
        if sp not in files or "train" not in files:
            continue
        d, _ = min_dist_to(H[sp], H["train"])
        print(f"\n[{sp}] {len(files[sp])} anh")
        print(f"  Trung MD5 voi train          : {len(md5[sp] & md5['train'])}")
        print(f"  dHash toi train  trung vi={np.median(d):.0f}  P5={np.percentile(d, 5):.0f}  "
              f"<=10bit: {(d <= 10).mean() * 100:.1f}%   <=20bit: {(d <= 20).mean() * 100:.1f}%")
        hist = Counter(min(int(x) // 5 * 5, 60) for x in d)
        print("  Phan bo khoang cach (bit): " + "  ".join(f"{k}-{k + 4}:{hist[k]}" for k in sorted(hist)))
        print(f"  Ngay quay xuat hien ca o train: {sorted(keys(sp, 'date') & keys('train', 'date'))}")
        print(f"  So clip xuat hien ca o train  : {len(keys(sp, 'clip') & keys('train', 'clip'))}")


if __name__ == "__main__":
    main()
