"""
prepare_dataset.py  -  CHAY TREN MAY CA NHAN (Windows)

Tao bo du lieu YOLO chia theo PHIEN QUAY (session/scene-level split) de chong ro ri,
roi dong goi (zip) de upload len Hugging Face.

Cac buoc:
  1. Quet "2. Clean/<nhanh>/images|labels", doc ten file -> ngay quay / clip / frame.
  2. Tinh MD5 + dHash 256-bit cho moi anh.
  3. Gop anh trung lap (ke ca khac ten, khac nhanh - vd Ladder2 vs Ladder3) thanh 1 anh,
     HOP NHAT nhan cua cac ban sao (bo hop trung IoU > 0.5).
  4. Nhom: moi NGAY QUAY la 1 nhom (tat ca nhanh/camera trong ngay do di cung 1 tap).
     Anh gan nhu giong het nhau o 2 nhom khac nhau -> gop 2 nhom.
     Class nao co < 3 nhom (khong du cho train/val/test) -> ha xuong muc CLIP cho rieng cac
     phien chua class do, va GHI RO trong bao cao (ket qua class do se lac quan hon).
  5. Phan bo nhom vao train/val/test (tim ngau nhien nhieu lan, giu ty le tung class gan 70/15/15,
     moi class phai co mat o ca 3 tap).
  6. Xuat anh (resize canh dai <= 1280, JPEG q95), nhan, data.yaml, manifest, bao cao, zip.
  7. Kiem tra ro ri: khoang cach dHash nho nhat tu moi anh val/test toi tap train.

Vi du:
  python prepare_dataset.py ^
      --clean-root "C:\\Users\\user\\Desktop\\Interactive platform project\\1. Data\\2. Clean" ^
      --out "C:\\Users\\user\\Desktop\\Interactive platform project\\1. Data\\6. YOLO_SceneSplit" ^
      --zip
"""
import argparse
import csv
import json
import os
import random
import shutil
import sys
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

from common import (CLASS_NAMES, IMG_EXTS, UnionFind, image_signature, iter_close_pairs,
                    merge_boxes, min_dist_to, parse_name, read_yolo_labels)

SPLITS = ("train", "val", "test")


# ----------------------------------------------------------------------------- 1. quet du lieu
def scan(clean_root):
    items = []
    for root, dirs, files in os.walk(clean_root):
        if os.path.basename(root).lower() != "images":
            continue
        branch_dir = os.path.dirname(root)
        branch = os.path.basename(branch_dir)
        lbl_dir = os.path.join(branch_dir, "labels")
        for f in sorted(files):
            stem, ext = os.path.splitext(f)
            if ext.lower() not in IMG_EXTS:
                continue
            lbl = os.path.join(lbl_dir, stem + ".txt")
            if not os.path.exists(lbl):
                continue
            meta = parse_name(branch, stem)
            items.append({
                "branch": branch,
                "stem": stem,
                "img": os.path.join(root, f),
                "lbl": lbl,
                "rel": os.path.relpath(os.path.join(root, f), clean_root),
                **meta,
            })
    return items


# ----------------------------------------------------------------------------- 2. hash
def compute_signatures(items, workers):
    paths = [it["img"] for it in items]
    res = {}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, r in enumerate(ex.map(image_signature, paths, chunksize=16)):
            res[r[0]] = r
            if (k + 1) % 500 == 0:
                print(f"   ... {k + 1}/{len(paths)} anh ({time.time() - t0:.0f}s)")
    good = []
    for it in items:
        _, md5, bits, w, h, err = res[it["img"]]
        if err:
            print(f"   [BO QUA] anh loi: {it['rel']} -> {err}")
            continue
        it.update(md5=md5, bits=bits, w=w, h=h)
        good.append(it)
    return good


# ----------------------------------------------------------------------------- 3. gop trung lap
def dedupe(items, dup_thr):
    """Gop anh trung MD5 hoac dHash <= dup_thr thanh 1 'sample', hop nhat nhan."""
    uf = UnionFind()
    by_md5 = {}
    for i, it in enumerate(items):
        uf.find(i)
        if it["md5"] in by_md5:
            uf.union(i, by_md5[it["md5"]])
        else:
            by_md5[it["md5"]] = i
    H = np.stack([it["bits"] for it in items])
    for i, j, _ in iter_close_pairs(H, dup_thr):
        # Chi gop anh gan-trung khi chung den tu NHANH khac nhau hoac CLIP khac nhau
        # (= cung 1 khung hinh bi xuat lai/doi ten). Cac frame tinh lien tiep trong cung clip
        # duoc giu lai (khong gay ro ri vi luon nam cung 1 nhom).
        if items[i]["branch"] != items[j]["branch"] or items[i]["clip"] != items[j]["clip"]:
            uf.union(i, j)

    clusters = defaultdict(list)
    for i in range(len(items)):
        clusters[uf.find(i)].append(i)

    samples = []
    n_cross_branch = 0
    for members in clusters.values():
        members.sort(key=lambda i: (items[i]["branch"], items[i]["stem"]))
        rep = items[members[0]]
        boxes = merge_boxes([read_yolo_labels(items[i]["lbl"]) for i in members])
        branches = sorted({items[i]["branch"] for i in members})
        if len(branches) > 1:
            n_cross_branch += 1
        samples.append({
            **rep,
            "members": [items[i] for i in members],
            "boxes": boxes,
            "branches": branches,
            # Neu ban sao nam o nhieu phien/clip -> rang buoc cac phien/clip do lai voi nhau
            "sessions": sorted({items[i]["session"] for i in members}),
            "clips": sorted({items[i]["clip"] for i in members}),
        })
    return samples, n_cross_branch


def apply_stride(samples, stride):
    if stride <= 1:
        return samples
    by_clip = defaultdict(list)
    for s in samples:
        by_clip[s["clip"]].append(s)
    out = []
    for clip, lst in by_clip.items():
        lst.sort(key=lambda s: s["frame"])
        out.extend(lst[::stride])
    return out


# ----------------------------------------------------------------------------- 4. nhom
def build_groups(samples, group_thr, min_groups):
    H = np.stack([s["bits"] for s in samples])
    print(f"   Tim cap anh gan giong (dHash <= {group_thr}/256)...")
    edges = [(i, j) for i, j, _ in iter_close_pairs(H, group_thr)]

    fine_sessions = set()   # cac phien bi ha xuong muc clip
    log = []
    def unit(s):
        # don vi cua 1 sample (moi ban sao 1 don vi): phien thuoc fine_sessions -> dung clip
        return {("C:" + m["clip"]) if m["session"] in fine_sessions else ("S:" + m["session"])
                for m in s["members"]}

    for it_round in range(5):
        uf = UnionFind()
        for idx, s in enumerate(samples):
            us = unit(s)
            for u in us:
                uf.union(f"I{idx}", u)
        for i, j in edges:
            uf.union(f"I{i}", f"I{j}")
        gid = [uf.find(f"I{idx}") for idx in range(len(samples))]

        # dem so nhom chua tung class
        groups_with = defaultdict(set)
        for idx, s in enumerate(samples):
            for b in s["boxes"]:
                groups_with[b[0]].add(gid[idx])
        bad = [c for c in groups_with if len(groups_with[c]) < min_groups]
        if not bad:
            break
        new_fine = set()
        for idx, s in enumerate(samples):
            if any(b[0] in bad for b in s["boxes"]):
                new_fine.update(s["sessions"])
        if new_fine <= fine_sessions:
            log.append(f"Class {[CLASS_NAMES[c] for c in bad]} van < {min_groups} nhom ngay ca o muc clip.")
            break
        log.append(f"Vong {it_round + 1}: class {[CLASS_NAMES[c] for c in bad]} chi co "
                   f"{[len(groups_with[c]) for c in bad]} nhom -> ha xuong muc CLIP cho cac phien "
                   f"{sorted(new_fine - fine_sessions)}")
        fine_sessions |= new_fine

    # dong goi nhom
    groups = defaultdict(lambda: {"idx": [], "box": Counter(), "img_cls": Counter(), "sessions": set(), "clips": set()})
    for idx, s in enumerate(samples):
        g = groups[gid[idx]]
        g["idx"].append(idx)
        g["sessions"].update(s["sessions"])
        g["clips"].update(s["clips"])
        for b in s["boxes"]:
            g["box"][b[0]] += 1
        for c in {b[0] for b in s["boxes"]}:
            g["img_cls"][c] += 1
    groups = list(groups.values())
    for k, g in enumerate(groups):
        lvl = "clip" if any(se in fine_sessions for se in g["sessions"]) else "session"
        g["name"] = f"G{k:03d}[{lvl}]:" + "+".join(sorted(g["sessions"]))[:120]
        g["level"] = lvl
    return groups, fine_sessions, log


# ----------------------------------------------------------------------------- 5. phan bo
def assign_groups(groups, ratios, seed, iters, min_share=0.05):
    rng = random.Random(seed)
    classes = sorted({c for g in groups for c in g["box"]})
    tot_box = Counter()
    for g in groups:
        tot_box.update(g["box"])
    tot_img = sum(len(g["idx"]) for g in groups)
    gw = {c: [k for k, g in enumerate(groups) if g["box"][c] > 0] for c in classes}
    class_order = sorted(classes, key=lambda c: (len(gw[c]), tot_box[c]))

    def cost(assign):
        box = {s: Counter() for s in SPLITS}
        img = Counter()
        for k, s in assign.items():
            box[s].update(groups[k]["box"])
            img[s] += len(groups[k]["idx"])
        c_total = 0.0
        for c in classes:
            for s in SPLITS:
                share = box[s][c] / tot_box[c]
                if box[s][c] == 0:
                    c_total += 100.0          # class vang mat o 1 tap -> phat nang
                c_total += ((share - ratios[s]) / ratios[s]) ** 2   # sai lech TUONG DOI
                if s != "train" and share < min_share:              # tap val/test qua mong -> AP nhieu
                    c_total += (5.0 if s == "test" else 3.0) * (1 - share / min_share)
        i_total = sum(((img[s] / tot_img - ratios[s]) / ratios[s]) ** 2 for s in SPLITS)
        return c_total / len(classes) + i_total

    best, best_cost = None, 1e18
    for _ in range(iters):
        assign = {}
        # (a) dam bao moi class co it nhat 1 nhom o val va test (uu tien class it nhom nhat)
        for c in class_order:
            for s in ("test", "val"):
                if any(assign.get(k) == s for k in gw[c]):
                    continue
                free = [k for k in gw[c] if k not in assign]
                train_has = any(assign.get(k) == "train" for k in gw[c])
                if len(free) <= (0 if train_has else 1):
                    continue
                assign[rng.choice(free)] = s
        # (b) cac nhom con lai: gan tham lam theo do thieu hut
        rest = [k for k in range(len(groups)) if k not in assign]
        rng.shuffle(rest)
        rest.sort(key=lambda k: -len(groups[k]["idx"]) * rng.uniform(0.5, 1.5))
        box = {s: Counter() for s in SPLITS}
        img = Counter()
        for k, s in assign.items():
            box[s].update(groups[k]["box"])
            img[s] += len(groups[k]["idx"])
        for k in rest:
            g = groups[k]
            best_s, best_sc = None, -1e18
            for s in SPLITS:
                defs = [(tot_box[c] * ratios[s] - box[s][c]) / (tot_box[c] * ratios[s]) for c in g["box"]]
                d_cls = sum(defs) / len(defs) if defs else 0.0
                d_img = (tot_img * ratios[s] - img[s]) / (tot_img * ratios[s])
                sc = 0.7 * d_cls + 0.3 * d_img + rng.uniform(-0.05, 0.05)
                if sc > best_sc:
                    best_s, best_sc = s, sc
            assign[k] = best_s
            box[best_s].update(g["box"])
            img[best_s] += len(g["idx"])
        cst = cost(assign)
        if cst < best_cost:
            best, best_cost = dict(assign), cst
    return best, best_cost


# ----------------------------------------------------------------------------- 6. xuat
def export_sample(s, split, out_root, max_side, quality):
    # Giu ten goc neu la ASCII an toan (de con doc duoc ngay quay/clip), nguoc lai dung md5
    stem = s["stem"]
    safe = stem.isascii() and all(ch.isalnum() or ch in "-_" for ch in stem)
    name = f"{s['branch']}__{stem if safe else 'v' + s['md5'][:12]}"
    dst_img = os.path.join(out_root, "images", split, name + ".jpg")
    dst_lbl = os.path.join(out_root, "labels", split, name + ".txt")
    src = s["img"]
    if max_side <= 0 and src.lower().endswith((".jpg", ".jpeg")):
        shutil.copy2(src, dst_img)
    else:
        with Image.open(src) as im:
            im = im.convert("RGB")
            if max_side > 0 and max(im.size) > max_side:
                r = max_side / max(im.size)
                im = im.resize((round(im.size[0] * r), round(im.size[1] * r)), Image.LANCZOS)
            im.save(dst_img, "JPEG", quality=quality, optimize=True)
    with open(dst_lbl, "w", encoding="utf-8") as f:
        for c, x, y, w, h in s["boxes"]:
            f.write(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")
    return name


def write_yaml(out_root):
    with open(os.path.join(out_root, "data.yaml"), "w", encoding="utf-8") as f:
        f.write("# 'path' se duoc ghi lai thanh duong dan tuyet doi boi server/download_data.py\n")
        f.write(f"path: {out_root.replace(os.sep, '/')}\n")
        f.write("train: images/train\nval: images/val\ntest: images/test\n\n")
        f.write(f"nc: {len(CLASS_NAMES)}\nnames:\n")
        for i, n in enumerate(CLASS_NAMES):
            f.write(f"  {i}: {n}\n")


def make_zips(out_root):
    zdir = os.path.join(out_root, "_hf_upload")
    os.makedirs(zdir, exist_ok=True)
    for sp in SPLITS:
        zp = os.path.join(zdir, f"{sp}.zip")
        with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
            for kind in ("images", "labels"):
                d = os.path.join(out_root, kind, sp)
                for f in sorted(os.listdir(d)):
                    z.write(os.path.join(d, f), arcname=f"{kind}/{sp}/{f}")
        print(f"   {zp}  ({os.path.getsize(zp) / 1e9:.2f} GB)")
    for f in ("data.yaml", "split_manifest.csv", "split_groups.csv", "REPORT.md", "report.json"):
        shutil.copy2(os.path.join(out_root, f), os.path.join(zdir, f))
    shutil.copy2(os.path.join(out_root, "REPORT.md"), os.path.join(zdir, "README.md"))
    return zdir


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clean-root", required=True, help='Thu muc "1. Data/2. Clean"')
    ap.add_argument("--out", required=True, help="Thu muc dau ra (se bi XOA va tao lai)")
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.7, 0.15, 0.15], metavar=("TRAIN", "VAL", "TEST"),
                    help="Mac dinh 70/15/15: test lon hon 10%% de AP on dinh khi chia theo phien")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--iters", type=int, default=3000, help="So lan thu phan bo nhom")
    ap.add_argument("--dup-thr", type=int, default=3, help="dHash <= nguong nay (tren 256 bit) = cung 1 anh")
    ap.add_argument("--group-thr", type=int, default=6, help="dHash <= nguong nay -> 2 nhom bi gop lam 1")
    ap.add_argument("--min-groups", type=int, default=3, help="So nhom toi thieu moi class (train/val/test)")
    ap.add_argument("--min-share", type=float, default=0.05,
                    help="Moi class nen co >= ty le nay so box o val va o test (phat neu thap hon)")
    ap.add_argument("--stride", type=int, default=1, help="Giu 1/N frame trong moi clip (giam du thua)")
    ap.add_argument("--max-side", type=int, default=1280, help="Resize canh dai (0 = giu nguyen)")
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--zip", action="store_true", help="Dong goi train/val/test.zip de upload Hugging Face")
    args = ap.parse_args()
    ratios = dict(zip(SPLITS, args.ratios))

    print("1) Quet du lieu...")
    items = scan(args.clean_root)
    print(f"   {len(items)} cap anh-nhan tu {len({i['branch'] for i in items})} nhanh")
    if not items:
        sys.exit("Khong tim thay anh. Kiem tra --clean-root")

    print("2) Tinh MD5 + dHash...")
    items = compute_signatures(items, args.workers)

    print("3) Gop anh trung lap...")
    samples, n_cross = dedupe(items, args.dup_thr)
    print(f"   {len(items)} anh -> {len(samples)} anh duy nhat "
          f"(bo {len(items) - len(samples)} ban sao; {n_cross} anh trung giua 2 nhanh khac nhau -> da hop nhat nhan)")
    samples = apply_stride(samples, args.stride)
    if args.stride > 1:
        print(f"   Sau stride={args.stride}: {len(samples)} anh")

    print("4) Tao nhom theo phien quay...")
    groups, fine_sessions, glog = build_groups(samples, args.group_thr, args.min_groups)
    for line in glog:
        print("   " + line)
    print(f"   {len(groups)} nhom doc lap")

    print("5) Phan bo nhom vao train/val/test...")
    assign, cst = assign_groups(groups, ratios, args.seed, args.iters, args.min_share)
    split_of = {}
    for k, s in assign.items():
        for idx in groups[k]["idx"]:
            split_of[idx] = s

    print("6) Xuat du lieu...")
    if os.path.exists(args.out):
        shutil.rmtree(args.out)
    for kind in ("images", "labels"):
        for sp in SPLITS:
            os.makedirs(os.path.join(args.out, kind, sp), exist_ok=True)
    names = {}
    for k, s in enumerate(samples):
        names[k] = export_sample(s, split_of[k], args.out, args.max_side, args.quality)
        if (k + 1) % 1000 == 0:
            print(f"   ... {k + 1}/{len(samples)}")
    write_yaml(args.out)

    # manifest
    gname = {idx: groups[k]["name"] for k in range(len(groups)) for idx in groups[k]["idx"]}
    with open(os.path.join(args.out, "split_manifest.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["file", "split", "group", "session", "clip", "frame", "n_boxes", "classes", "md5", "original_files"])
        for k, s in enumerate(samples):
            w.writerow([names[k], split_of[k], gname[k], "|".join(s["sessions"]), "|".join(s["clips"]),
                        s["frame"], len(s["boxes"]), " ".join(str(c) for c in sorted({b[0] for b in s["boxes"]})),
                        s["md5"], " | ".join(m["rel"] for m in s["members"])])
    with open(os.path.join(args.out, "split_groups.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["group", "split", "level", "n_images"] + [f"box_{n}" for n in CLASS_NAMES] + ["sessions"])
        for k, g in sorted(enumerate(groups), key=lambda x: (assign[x[0]], x[1]["name"])):
            w.writerow([g["name"], assign[k], g["level"], len(g["idx"])] + [g["box"][c] for c in range(len(CLASS_NAMES))]
                       + [" ".join(sorted(g["sessions"]))])

    print("7) Kiem tra ro ri (dHash) val/test -> train...")
    H = np.stack([s["bits"] for s in samples])
    idx_by = {sp: np.array([k for k in range(len(samples)) if split_of[k] == sp]) for sp in SPLITS}
    leak = {}
    for sp in ("val", "test"):
        d, _ = min_dist_to(H[idx_by[sp]], H[idx_by["train"]])
        leak[sp] = {
            "median": float(np.median(d)), "p05": float(np.percentile(d, 5)),
            "pct_le_10": float((d <= 10).mean() * 100), "pct_le_20": float((d <= 20).mean() * 100),
        }

    # thong ke
    stat = {sp: {"images": 0, "groups": 0, "box": Counter(), "img_cls": Counter()} for sp in SPLITS}
    for k, g in enumerate(groups):
        st = stat[assign[k]]
        st["groups"] += 1
        st["images"] += len(g["idx"])
        st["box"].update(g["box"])
        st["img_cls"].update(g["img_cls"])
    tot_box = Counter()
    for sp in SPLITS:
        tot_box.update(stat[sp]["box"])
    tot_img = len(samples)

    clip_box = Counter()
    for g in groups:
        if g["level"] == "clip":
            clip_box.update(g["box"])
    clip_level_classes = sorted(c for c in clip_box if clip_box[c] > 0)
    lines = []
    lines.append("# Bao cao chia du lieu (scene/session-level split)\n")
    lines.append(f"- Tao luc: {time.strftime('%Y-%m-%d %H:%M')}  |  seed={args.seed}  |  ty le muc tieu "
                 f"{args.ratios}  |  dup_thr={args.dup_thr}  group_thr={args.group_thr}  stride={args.stride}")
    lines.append(f"- Anh goc co nhan: {len(items)}  ->  anh duy nhat sau khi gop trung lap: {len(samples)}  "
                 f"({n_cross} anh trung giua cac nhanh, nhan da duoc hop nhat)")
    lines.append(f"- So nhom doc lap: {len(groups)}  (1 nhom = 1 ngay quay, tru cac phien bi ha xuong muc clip)\n")
    lines.append("## So luong anh / nhom\n")
    lines.append("| Tap | Anh | % | Nhom |\n|---|---|---|---|")
    for sp in SPLITS:
        lines.append(f"| {sp} | {stat[sp]['images']} | {stat[sp]['images'] / tot_img * 100:.1f}% | {stat[sp]['groups']} |")
    lines.append("\n## So hop (box) theo class\n")
    lines.append("| Class | Train | Val | Test | Muc chia |\n|---|---|---|---|---|")
    for c in range(len(CLASS_NAMES)):
        if tot_box[c] == 0:
            continue
        cells = [f"{stat[sp]['box'][c]} ({stat[sp]['box'][c] / tot_box[c] * 100:.0f}%)" for sp in SPLITS]
        pc = clip_box[c] / tot_box[c] * 100
        lvl = f"**clip cho {pc:.0f}% box** (lac quan)" if pc > 0 else "ngay quay"
        lines.append(f"| {c}: {CLASS_NAMES[c]} | " + " | ".join(cells) + f" | {lvl} |")
    lines.append("\n## Kiem tra ro ri: khoang cach dHash (256 bit) nho nhat toi tap train\n")
    lines.append("Cang lon cang tot. <= 10 bit gan nhu la cung 1 khung hinh.\n")
    lines.append("| Tap | Trung vi | P5 | % anh <= 10 bit | % anh <= 20 bit |\n|---|---|---|---|---|")
    for sp in ("val", "test"):
        L = leak[sp]
        lines.append(f"| {sp} | {L['median']:.0f} | {L['p05']:.0f} | {L['pct_le_10']:.1f}% | {L['pct_le_20']:.1f}% |")
    if glog:
        lines.append("\n## Canh bao\n")
        for l in glog:
            lines.append(f"- {l}")
        lines.append("- Cac class chia o muc clip: cac clip lien tiep trong cung 1 ngay van rat giong nhau, "
                     "nen AP cua class do tren test se **cao hon thuc te**. Can thu them du lieu o ngay/hien truong khac.")
    lines.append("\n## Nhom theo tung tap\n")
    for sp in SPLITS:
        lines.append(f"**{sp}**: " + ", ".join(sorted({" ".join(sorted(groups[k]['sessions']))[:60]
                                                         for k in assign if assign[k] == sp})))
        lines.append("")
    report = "\n".join(lines)
    with open(os.path.join(args.out, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write(report)
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump({
            "args": vars(args), "n_raw": len(items), "n_unique": len(samples), "n_groups": len(groups),
            "split": {sp: {"images": stat[sp]["images"], "groups": stat[sp]["groups"],
                           "boxes": {CLASS_NAMES[c]: stat[sp]["box"][c] for c in range(len(CLASS_NAMES))}}
                      for sp in SPLITS},
            "leakage": leak, "clip_level_classes": [CLASS_NAMES[c] for c in clip_level_classes], "log": glog,
        }, f, ensure_ascii=False, indent=2)
    print("\n" + report)

    if args.zip:
        print("\n8) Dong goi zip...")
        zdir = make_zips(args.out)
        print(f"   San sang upload: {zdir}")
    print("\nXONG.")


if __name__ == "__main__":
    main()
