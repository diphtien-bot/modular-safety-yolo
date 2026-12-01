"""
train_baselines.py - CHAY TREN SERVER. Train nhieu baseline YOLO voi CUNG cau hinh,
chon best.pt theo VAL, roi danh gia tren TEST (tap chua tung thay). Xuat bang tong hop.

  python server/train_baselines.py --repo-id <ten-tai-khoan>/modular-safety-yolo \
      --models yolov8n.pt yolo11n.pt yolo26n.pt --epochs 100 --device 0

Ket qua: <project>/summary.csv (moi model 1 dong, val + test) va <project>/per_class_test.csv
"""
import argparse
import csv
import json
import os
import sys
import time

from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from download_data import NAMES, prepare  # noqa: E402


def metrics_row(m):
    b = m.box
    return {"P": b.mp, "R": b.mr, "mAP50": b.map50, "mAP50-95": b.map,
            "inf_ms": m.speed.get("inference", float("nan"))}


def per_class(m):
    b = m.box
    out = {}
    for k, c in enumerate(b.ap_class_index):
        out[NAMES[int(c)]] = {"AP50": float(b.ap50[k]), "AP50-95": float(b.ap[k])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", help="Repo dataset tren Hugging Face (bo qua neu da co --data)")
    ap.add_argument("--data", help="data.yaml co san (neu khong dung --repo-id)")
    ap.add_argument("--root", default="./datasets/modular_safety")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--models", nargs="+", default=["yolov8n.pt", "yolo11n.pt", "yolo26n.pt"])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--project", default="runs/baseline_scene_split")
    ap.add_argument("--resume-skip", action="store_true", help="Bo qua model da co ket qua test")
    args = ap.parse_args()

    data = args.data or prepare(args.repo_id, args.root, args.revision)
    project = os.path.abspath(args.project)
    os.makedirs(project, exist_ok=True)
    summary_path = os.path.join(project, "summary.csv")
    results = {}
    if os.path.exists(os.path.join(project, "results.json")):
        results = json.load(open(os.path.join(project, "results.json")))

    for w in args.models:
        name = os.path.splitext(os.path.basename(w))[0]
        if args.resume_skip and name in results:
            print(f"[skip] {name}")
            continue
        print(f"\n================ {name} ================")
        t0 = time.time()
        model = YOLO(w)
        # Cau hinh MAC DINH cua Ultralytics cho moi baseline (so sanh cong bang).
        # Luu y: copy_paste chi co tac dung voi nhan segmentation -> khong dung.
        model.train(data=data, epochs=args.epochs, patience=args.patience, imgsz=args.imgsz,
                    batch=args.batch, device=args.device, workers=args.workers, seed=args.seed,
                    deterministic=True, project=project, name=name, exist_ok=True, plots=True)
        train_h = (time.time() - t0) / 3600
        best = os.path.join(project, name, "weights", "best.pt")
        bm = YOLO(best)
        row = {"model": name, "train_hours": round(train_h, 2)}
        try:
            from ultralytics.utils.torch_utils import get_flops, get_num_params
            row.update(params_M=round(get_num_params(bm.model) / 1e6, 2),
                       GFLOPs=round(get_flops(bm.model, args.imgsz), 1))
        except Exception:
            pass
        rec = {}
        for split in ("val", "test"):
            m = bm.val(data=data, split=split, imgsz=args.imgsz, batch=args.batch, device=args.device,
                       project=project, name=f"{name}_eval_{split}", exist_ok=True, plots=True)
            for k, v in metrics_row(m).items():
                row[f"{split}_{k}"] = round(float(v), 4)
            rec[split] = per_class(m)
        results[name] = {"row": row, "per_class": rec}
        json.dump(results, open(os.path.join(project, "results.json"), "w"), indent=2)

        # ghi lai bang tong hop sau MOI model (an toan neu bi ngat giua chung)
        rows = [r["row"] for r in results.values()]
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(summary_path, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=keys)
            wr.writeheader()
            wr.writerows(rows)
        with open(os.path.join(project, "per_class_test.csv"), "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["model", "class", "AP50", "AP50-95"])
            for mname, r in results.items():
                for cname, v in r["per_class"]["test"].items():
                    wr.writerow([mname, cname, round(v["AP50"], 4), round(v["AP50-95"], 4)])
        print(json.dumps(row, indent=1))

    print(f"\nBang tong hop: {summary_path}")


if __name__ == "__main__":
    main()
