# Modular Safety – Baseline YOLO với chia dữ liệu theo phiên quay (chống rò rỉ)

## 1. Vì sao mAP các lần train trước gần 100%

Kiểm tra từ thư mục `1. Data/2. Clean`, code trong `2. Code` và các run `yolo11n_baseline-2…6`:

| # | Nguyên nhân | Bằng chứng |
|---|---|---|
| 1 | **Ảnh là các frame liên tiếp của rất ít video.** Mỗi nhánh chỉ có 12–23 clip, mỗi clip ~40–280 frame gần như liên tục, và chỉ đến từ **2–8 ngày quay**. | Ví dụ: `Ventilation` có 1.600 ảnh nhưng chỉ 3 ngày quay (220824: 23, 220923: 1.047, 221011: 530). `Cutter2_FlammableFoamBoard` gần như chỉ từ **1 ngày** (220829: 295 ảnh, 221018: 2 ảnh). |
| 2 | **Nhóm theo clip là chưa đủ.** Code cũ (`Dataprocess3/6`, `build_group_split`) nhóm theo `H-220829_D31_Y-39_001`, nên clip `_001` vào train và `_002` (quay tiếp ngay sau, cùng camera, cùng người, cùng vị trí bình chữa cháy) vào val. Với mô hình thì đó gần như là cùng một ảnh. | `val_batch0_labels.jpg` của run-6: 15/16 ảnh là cùng một cảnh `Stepladder2 … H-220913_E15`. mAP50 = **0,94 ngay sau epoch 1**, đây là dấu hiệu rõ của rò rỉ. |
| 3 | **Cắt cứng một clip ra 70/20/10** cho Foam Board (`Dataprocess6`, nhóm > 50% box class 1), và **chuyển 15 frame cuối từ Val sang Test** (`Dataprocess5`). | Các frame liền kề nằm ở cả 3 tập. |
| 4 | **Cùng một ảnh nằm ở hai nhánh nhưng khác tên** (`Ladder2_Spotter` ↔ `Ladder3_Spotter`). MD5 không bắt được vì file được xuất lại. Ngoài ra, nhóm ảnh tên số theo khối `//50` làm hai ảnh giống nhau rơi vào hai nhóm khác nhau. | `Ladder2/001_비디오…_1,3_v1.png` = `Ladder3/001.png` (cùng 3.207.198 byte). `Ladder2/30.png` và `Ladder3/30.png` có nhãn trùng đến 6 chữ số thập phân. |
| 5 | **Bộ lọc dHash 8×8 (ngưỡng ≤ 5/64 bit) quá lỏng.** Nó chỉ loại các ảnh gần như y hệt; các frame cùng cảnh, người hơi di chuyển, vẫn lọt qua. | |
| 6 | **Con số báo cáo là của VAL, không phải TEST.** `train.py` dùng `yaml_path` chưa định nghĩa và thiếu `import os`, nên bước đánh giá trên test chưa từng chạy được. | |

Ngoài ra còn một vấn đề về **nhãn chưa đầy đủ**: mỗi nhánh chỉ gán nhãn class mục tiêu của nó. Ví dụ, ảnh của nhánh *ObjectOnSteps* (cùng ngày 220913, cùng camera E15 với *FootSupportObject*) có thể chứa vật kê chân nhưng không được gán nhãn. Trong confusion matrix, cột *background* có 58% là dự đoán *Foot Support Object*, rất có thể là do các vật thể thật nhưng thiếu nhãn. Điều này làm mAP **giảm** sai lệch chứ không làm tăng, nhưng nên ghi chú trong báo cáo và bổ sung nhãn chéo sau.

## 2. Cách khắc phục trong bộ code này

`prepare_dataset.py` (chạy trên máy cá nhân):

1. **Đơn vị chia là NGÀY QUAY**, dùng chung cho mọi nhánh và mọi camera (`H-220913_E15…` và `H-220913_E17…` đi cùng nhau). Video điện thoại (tên tiếng Hàn) được nhóm theo từng video (`사다리(정상)_2,3_v2`, …). Chuỗi ảnh tên số được nhóm theo nhánh và số chữ số.
2. **Gộp ảnh trùng** (MD5 và dHash 256-bit ≤ 3 bit) giữa các nhánh hoặc clip khác nhau thành 1 ảnh, đồng thời **hợp nhất nhãn** của các bản sao (bỏ hộp trùng IoU > 0,5).
3. Hai nhóm có ảnh gần giống nhau (dHash ≤ 6 bit) sẽ **bị ép đi cùng một tập**.
4. Class nào có ít hơn 3 nhóm (không đủ cho train/val/test, ví dụ Foam Board chỉ có 1 ngày) thì **chỉ riêng các ngày đó** bị hạ xuống chia theo clip. Việc này được **ghi rõ trong `REPORT.md`** để bạn ghi chú khi báo cáo, vì AP của class đó sẽ lạc quan hơn thực tế.
5. Phân bổ nhóm vào train/val/test bằng tìm kiếm ngẫu nhiên có ràng buộc: mọi class đều phải có mặt ở cả 3 tập, tỷ lệ box mỗi class gần 70/15/15.
   *Tỷ lệ mặc định đổi từ 7:2:1 sang 70/15/15.* Khi chia theo ngày quay, 10% test thường nhỏ hơn cả một ngày, khiến AP rất nhiễu. Có thể đổi bằng `--ratios 0.7 0.2 0.1`.
6. Xuất ảnh JPEG với cạnh dài ≤ 1280 px (huấn luyện ở 640 nên không mất thông tin; dung lượng giảm khoảng 5–8 lần so với PNG 3 MB). Sinh `data.yaml`, `split_manifest.csv` (ánh xạ về file gốc), `split_groups.csv`, `REPORT.md` và zip theo từng tập.
7. **Tự kiểm tra rò rỉ**: tính khoảng cách dHash nhỏ nhất từ mỗi ảnh val/test tới train.

`audit_split.py` chạy cùng phép kiểm tra đó trên **bất kỳ** bộ dữ liệu nào. Hãy chạy nó trên bộ cũ (`5. YOLO_Dataset_StrictClean`) và bộ mới để có bảng "trước/sau" cho báo cáo.

## 3. Quy trình

```
[Máy cá nhân]                         [Hugging Face, private]           [Server lab]
2. Clean ──prepare_dataset.py──► 6. YOLO_SceneSplit/_hf_upload ──upload_to_hf.py──► dataset repo
                                                                                    │
GitHub (chỉ code) ◄── git push ─── 2. Code/v2_scene_split                           │
       │                                                                            ▼
       └──────────── git clone ──────────────────────────────► server/train_baselines.py (tự tải data)
```

Dữ liệu **không** đưa lên GitHub vì nặng nhiều GB, quá quota LFS. GitHub chỉ chứa code, còn dữ liệu nằm trên Hugging Face (repo dataset **private**).

### Bước A – Máy cá nhân (Windows, VSCode terminal)

```bat
cd "C:\Users\user\Desktop\Interactive platform project\2. Code\v2_scene_split"
pip install -U numpy pillow huggingface_hub

python prepare_dataset.py ^
  --clean-root "C:\Users\user\Desktop\Interactive platform project\1. Data\2. Clean" ^
  --out "C:\Users\user\Desktop\Interactive platform project\1. Data\6. YOLO_SceneSplit" ^
  --zip

:: (tuỳ chọn) so sánh rò rỉ bộ cũ và bộ mới
python audit_split.py --root "C:\Users\user\Desktop\Interactive platform project\1. Data\5. YOLO_Dataset_StrictClean"
python audit_split.py --root "C:\Users\user\Desktop\Interactive platform project\1. Data\6. YOLO_SceneSplit"

:: Đăng nhập Hugging Face (token quyền WRITE: https://huggingface.co/settings/tokens)
hf auth login
python upload_to_hf.py ^
  --folder "C:\Users\user\Desktop\Interactive platform project\1. Data\6. YOLO_SceneSplit\_hf_upload" ^
  --repo-id <tai-khoan-HF>/modular-safety-yolo
```

Hãy đọc `6. YOLO_SceneSplit\REPORT.md` trước khi upload: xem tỷ lệ từng class và phần *Cảnh báo*.

### Bước B – Đưa code lên GitHub (private repo)

```bat
cd "C:\Users\user\Desktop\Interactive platform project\2. Code\v2_scene_split"
git init && git add . && git commit -m "scene-level split + baselines"
git branch -M main
git remote add origin https://github.com/<tai-khoan>/modular-safety-yolo.git
git push -u origin main
```

### Bước C – Server (VSCode Remote-SSH)

```bash
git clone https://github.com/<tai-khoan>/modular-safety-yolo.git && cd modular-safety-yolo
pip install -r server/requirements.txt
hf auth login            # token quyền READ
nohup python server/train_baselines.py --repo-id <tai-khoan-HF>/modular-safety-yolo \
      --models yolov8n.pt yolo11n.pt yolo26n.pt --epochs 100 --device 0 > train.log 2>&1 &
tail -f train.log
```

Kết quả nằm ở `runs/baseline_scene_split/summary.csv` (P, R, mAP50, mAP50-95 trên **val và test**, params, GFLOPs, thời gian suy luận) và `per_class_test.csv`. Trong báo cáo, dùng **cột test**. Muốn thêm bản cỡ s thì thêm `yolov8s.pt yolo11s.pt yolo26s.pt` vào `--models`; với model đã chạy xong, dùng `--resume-skip` để bỏ qua.

## 4. Kỳ vọng và giới hạn (nên ghi trong báo cáo)

* mAP trên test **sẽ giảm rõ rệt** so với 0,98. Đó mới là con số trung thực về khả năng tổng quát sang ngày quay hoặc hiện trường mới.
* **Flammable Foam Board** chỉ có 1 ngày quay. Vì không thể chia theo ngày, class này được chia theo clip, nên AP của nó vẫn lạc quan. **Portable Fan** có 3 ngày với kích thước rất lệch (23 / 530 / 1.047 ảnh), nên một tập sẽ rất nhỏ. Giải pháp dài hạn: thu thêm dữ liệu ở ngày hoặc công trường khác.
* Muốn ước lượng ổn định hơn: chạy `prepare_dataset.py` với 3 `--seed` khác nhau (mỗi seed cho một cách chia nhóm khác), train lại, rồi báo cáo trung bình ± độ lệch chuẩn.
* Nên bổ sung nhãn chéo cho các ảnh cùng ngày và cùng camera (xem mục 1).

## 5. Các file

| File | Chạy ở | Chức năng |
|---|---|---|
| `common.py` | – | Đọc tên file → ngày/clip/frame, MD5, dHash, union-find, gộp nhãn |
| `prepare_dataset.py` | PC | Tạo bộ chia theo ngày quay, xuất, zip, báo cáo |
| `audit_split.py` | PC | Đo rò rỉ của một bộ dữ liệu YOLO bất kỳ |
| `upload_to_hf.py` | PC | Đẩy `_hf_upload/` lên HF (private) |
| `server/download_data.py` | Server | Tải từ HF, giải nén, tạo `data.yaml` |
| `server/train_baselines.py` | Server | Train nhiều baseline cùng cấu hình, đánh giá test, xuất bảng |
