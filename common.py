"""
common.py - Ham dung chung cho prepare_dataset.py va audit_split.py
"""
import hashlib
import os
import re
import sys

import numpy as np
from PIL import Image

# Tranh loi in tieng Viet/Han tren console Windows (cp949/cp1252)
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

CLASS_NAMES = [
    "Fire Extinguisher",      # 0
    "Flammable Foam Board",   # 1
    "Portable Fan",           # 2
    "Foot Support Object",    # 3
    "Spotter",                # 4
    "Object On Steps",        # 5
]
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

# H-220829_D31_Y-39_001_0002  ->  ngay quay 220829, camera D31, kich ban Y-39, clip 001, frame 0002
RE_CCTV = re.compile(r"^[A-Za-z]-(\d{6})_([A-Za-z]+\d+)_([A-Za-z]-\d+)_(\d+)_(\d+)$")
# 012_사다리(정상)_2,3_v2  -> frame 012 cua video "사다리(정상)_2,3_v2"
RE_VIDEO = re.compile(r"^(\d+)_(.+)$")


def parse_name(branch, stem):
    """Tra ve dict: source, session (phien quay), clip (doan video), frame (so thu tu)."""
    m = RE_CCTV.match(stem)
    if m:
        date, cam, scen, clip, frame = m.groups()
        return {
            "source": "cctv",
            # Phien = NGAY QUAY (dung chung cho moi nhanh & moi camera trong ngay do):
            # cung ngay -> cung hien truong, cung nguoi, cung bo tri vat the.
            "session": f"date_{date}",
            "clip": f"{date}_{cam}_{scen}_{clip}",
            "frame": int(frame),
        }
    m = RE_VIDEO.match(stem)
    if m:
        idx, tag = m.groups()
        tag = tag.replace("비디오 프레임 추출기", "").replace("사디리", "사다리")
        tag = re.sub(r"\s+", "", tag)
        return {"source": "video", "session": f"video_{tag}", "clip": f"video_{tag}", "frame": int(idx)}
    if stem.isdigit():
        # 001.png ... (3 chu so) va 01.png ... (2 chu so) la 2 chuoi frame khac nhau
        key = f"{branch}_num{len(stem)}"
        return {"source": "numeric", "session": f"numeric_{key}", "clip": f"numeric_{key}", "frame": int(stem)}
    return {"source": "other", "session": f"other_{branch}_{stem}", "clip": f"other_{branch}_{stem}", "frame": 0}


def md5_file(path, block=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def dhash_bits(img, size=16):
    """dHash size x size (mac dinh 256 bit) -> mang uint8 dong goi (size*size/8 byte)."""
    g = img.convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    diff = a[:, 1:] > a[:, :-1]
    return np.packbits(diff.flatten())


def image_signature(path):
    """Chay trong process con: md5 + dHash + kich thuoc anh."""
    try:
        md5 = md5_file(path)
        with Image.open(path) as im:
            w, h = im.size
            if im.format == "JPEG":
                im.draft("L", (max(1, w // 8), max(1, h // 8)))  # giai ma nhanh
            bits = dhash_bits(im)
        return path, md5, bits, w, h, None
    except Exception as e:  # anh hong
        return path, None, None, 0, 0, repr(e)


_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def iter_close_pairs(H, thr, chunk=128):
    """Tim moi cap (i<j) co khoang cach Hamming <= thr. H: (N, nbytes) uint8."""
    n = len(H)
    for s in range(0, n, chunk):
        x = H[s:s + chunk, None, :] ^ H[None, s:, :]
        d = _POP[x].sum(-1, dtype=np.uint16)
        ii, jj = np.nonzero(d <= thr)
        for a, b in zip(ii, jj):
            i, j = s + a, s + b
            if i < j:
                yield int(i), int(j), int(d[a, b])


def min_dist_to(Q, R, chunk=128):
    """Voi moi hang cua Q, khoang cach Hamming nho nhat toi tap R. Tra ve (dist, idx)."""
    out_d = np.full(len(Q), 10 ** 6, dtype=np.int32)
    out_i = np.full(len(Q), -1, dtype=np.int64)
    if len(R) == 0:
        return out_d, out_i
    for s in range(0, len(Q), chunk):
        x = Q[s:s + chunk, None, :] ^ R[None, :, :]
        d = _POP[x].sum(-1, dtype=np.int32)
        out_d[s:s + chunk] = d.min(1)
        out_i[s:s + chunk] = d.argmin(1)
    return out_d, out_i


class UnionFind:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        root = x
        while self.p[root] != root:
            root = self.p[root]
        while self.p[x] != root:
            self.p[x], x = root, self.p[x]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                ra, rb = rb, ra
            self.p[ra] = rb


def read_yolo_labels(path):
    boxes = []
    if not os.path.exists(path):
        return boxes
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) < 5:
                continue
            c = int(float(p[0]))
            x, y, w, h = map(float, p[1:5])
            boxes.append((c, x, y, w, h))
    return boxes


def iou_xywh(a, b):
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def merge_boxes(box_lists, iou_thr=0.5):
    """Gop nhan tu nhieu ban sao cua cung 1 anh; bo hop trung (cung class, IoU > iou_thr)."""
    merged = []
    for boxes in box_lists:
        for b in boxes:
            if any(m[0] == b[0] and iou_xywh(m[1:], b[1:]) > iou_thr for m in merged):
                continue
            merged.append(b)
    return merged
