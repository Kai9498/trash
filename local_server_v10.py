import io
import os
import subprocess
import numpy as np
import torch
import uvicorn
import supervision as sv
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, ImageOps
from rfdetr import RFDETRMedium

# ================= 設定區 =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 優先載入 Colab 定案主力 checkpoint_best_total.pth，找不到才退回 ema
TOTAL_PATH = os.path.join(BASE_DIR, "checkpoint_best_total.pth")
EMA_PATH = os.path.join(BASE_DIR, "checkpoint_best_ema.pth")
MODEL_PATH = TOTAL_PATH if os.path.exists(TOTAL_PATH) else EMA_PATH

NGROK_DOMAIN = "https://vaporizer-lucid-said.ngrok-free.dev"
CLASS_NAMES = ["aluminum can", "glass bottle", "plastic bag", "plastic bottle"]
PORT = 8000

# 切片參數（對齊 Colab 定案；若本機純 CPU 覺得 4K 圖跑太慢，可把 TILE_SIZE 改為 960）
TILE_SIZE = 640
OVERLAP = 160
# ==========================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"找不到模型檔！請確認 checkpoint_best_total.pth 或 checkpoint_best_ema.pth 與本程式放在同一個資料夾：{BASE_DIR}"
    )

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"正在載入 RF-DETR v10 模型：{os.path.basename(MODEL_PATH)}（裝置：{device}）...")
if os.path.basename(MODEL_PATH) != "checkpoint_best_total.pth":
    print("⚠️ 提醒：目前載入的是 checkpoint_best_ema.pth，建議從雲端硬碟補放 checkpoint_best_total.pth 以完全對齊 Colab 效果。")

model = RFDETRMedium(pretrain_weights=MODEL_PATH, device=device)
print("✅ 模型載入完成！")

app = FastAPI(title="RF-DETR v10 Local Trash Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_label(cls_id: int) -> str:
    cn = getattr(model, "class_names", None)
    if isinstance(cn, dict) and cls_id in cn:
        return str(cn[cls_id])
    if isinstance(cn, (list, tuple)) and 0 <= cls_id < len(cn):
        return str(cn[cls_id])
    if 0 <= cls_id < len(CLASS_NAMES):
        return CLASS_NAMES[cls_id]
    if 1 <= cls_id <= len(CLASS_NAMES):
        return CLASS_NAMES[cls_id - 1]
    return f"class_{cls_id}"


def predict_sliced(
    image: Image.Image,
    threshold: float = 0.50,
    tile_size: int = TILE_SIZE,
    overlap: int = OVERLAP,
    edge_margin: int = 8,
    iou_thresh: float = 0.35,
    ios_thresh: float = 0.55,
    edge_iou: float = 0.15,
    edge_ios: float = 0.30,
    min_side_ratio: float = 0.014,  # 4K 圖約 54 px，過濾碎石／極小反光點；若飛更高可調小到 0.010
):
    w, h = image.size
    min_side_px = max(w, h) * min_side_ratio
    step = tile_size - overlap
    xs = sorted(set(list(range(0, max(1, w - tile_size + 1), step)) + [max(0, w - tile_size)]))
    ys = sorted(set(list(range(0, max(1, h - tile_size + 1), step)) + [max(0, h - tile_size)]))

    print(f"  ↳ 啟用空拍切片模式：{len(xs) * len(ys)} 塊 ({tile_size}x{tile_size}, overlap={overlap})...")
    all_xyxy, all_conf, all_cls, all_is_edge = [], [], [], []

    for y in ys:
        for x in xs:
            x_end, y_end = min(x + tile_size, w), min(y + tile_size, h)
            tw, th = x_end - x, y_end - y
            crop = image.crop((x, y, x_end, y_end))
            det = model.predict(crop, threshold=threshold).with_nms(threshold=0.45, class_agnostic=True)
            if len(det) == 0:
                continue

            boxes = det.xyxy.astype(np.float32).copy()
            for bx1, by1, bx2, by2 in boxes:
                touch_internal = (
                    (x > 0 and bx1 <= edge_margin)
                    or (y > 0 and by1 <= edge_margin)
                    or (x_end < w and bx2 >= tw - edge_margin)
                    or (y_end < h and by2 >= th - edge_margin)
                )
                all_is_edge.append(bool(touch_internal))

            boxes[:, [0, 2]] += x
            boxes[:, [1, 3]] += y
            all_xyxy.append(boxes)
            all_conf.append(det.confidence.astype(np.float32))
            all_cls.append(det.class_id.astype(int))

    if not all_xyxy:
        return sv.Detections.empty()

    merged_boxes = np.vstack(all_xyxy)
    merged_scores = np.concatenate(all_conf)
    merged_cls = np.concatenate(all_cls)
    merged_edge = np.array(all_is_edge, dtype=bool)

    # 先濾除極小碎點誤報（不影響正常瓶罐）
    bw = merged_boxes[:, 2] - merged_boxes[:, 0]
    bh = merged_boxes[:, 3] - merged_boxes[:, 1]
    valid_size = np.maximum(bw, bh) >= min_side_px
    merged_boxes = merged_boxes[valid_size]
    merged_scores = merged_scores[valid_size]
    merged_cls = merged_cls[valid_size]
    merged_edge = merged_edge[valid_size]

    if len(merged_scores) == 0:
        return sv.Detections.empty()

    # 完整框優先，其次依信心度由高到低排序
    order = sorted(
        range(len(merged_scores)),
        key=lambda i: (not merged_edge[i], float(merged_scores[i])),
        reverse=True,
    )

    kept = []
    for i in order:
        b = merged_boxes[i]
        area_b = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
        suppressed = False
        for k in kept:
            kb = merged_boxes[k]
            same_cls = merged_cls[i] == merged_cls[k]

            # 計算實際重疊
            ix1, iy1 = max(b[0], kb[0]), max(b[1], kb[1])
            ix2, iy2 = min(b[2], kb[2]), min(b[3], kb[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)

            # 同類別且其中一個是切邊框時，外擴 12px 檢查是否為同一物體被切成兩半
            if inter <= 0 and same_cls and (merged_edge[i] or merged_edge[k]):
                pad = 12.0
                if not (b[2] + pad < kb[0] or b[0] - pad > kb[2] or b[3] + pad < kb[1] or b[1] - pad > kb[3]):
                    suppressed = True
                    break
                continue

            if inter <= 0:
                continue

            area_k = max(0.0, (kb[2] - kb[0]) * (kb[3] - kb[1]))
            iou = inter / (area_b + area_k - inter + 1e-6)
            ios = inter / (min(area_b, area_k) + 1e-6)

            if merged_edge[i]:
                if iou >= edge_iou or ios >= edge_ios:
                    suppressed = True
                    break
            elif same_cls:
                if iou >= 0.25 or ios >= 0.45:
                    suppressed = True
                    break
            else:
                if iou >= iou_thresh or ios >= ios_thresh:
                    suppressed = True
                    break
        if not suppressed:
            kept.append(i)

    print(f"  ↳ 切片合併前 {len(merged_scores)} 框 → 去重後 {len(kept)} 框")
    return sv.Detections(
        xyxy=merged_boxes[kept],
        confidence=merged_scores[kept],
        class_id=merged_cls[kept],
    )


def smart_infer(image: Image.Image, threshold: float = 0.50):
    w, h = image.size
    full_det = model.predict(image, threshold=threshold).with_nms(threshold=0.5, class_agnostic=True)

    # 大圖 (>=1200px) 且物體偏小 (中位數邊長佔比 < 12%) 或全圖未抓到目標時，自動啟用切片
    if len(full_det) > 0:
        bw = (full_det.xyxy[:, 2] - full_det.xyxy[:, 0]) / w
        bh = (full_det.xyxy[:, 3] - full_det.xyxy[:, 1]) / h
        side_ratio = float(np.median(np.maximum(bw, bh)))
        use_slice = max(w, h) >= 1200 and side_ratio < 0.12
    else:
        use_slice = max(w, h) >= 1200

    if use_slice:
        return predict_sliced(image, threshold=threshold), "sliced"
    return full_det, "full"


@app.get("/")
def serve_frontend():
    return FileResponse(os.path.join(BASE_DIR, "index.html"))


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model": f"RFDETRMedium-v10 ({os.path.basename(MODEL_PATH)})",
        "device": device,
        "classes": CLASS_NAMES,
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    threshold: float = Form(0.50),
):
    image_bytes = await file.read()
    # 自動修正手機直拍照片的 EXIF 旋轉方向
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
    w, h = image.size

    print(f"\n📸 收到圖片：{file.filename} ({w}x{h}) | threshold={threshold}")
    detections, infer_mode = smart_infer(image, threshold=threshold)

    results = []
    if len(detections) > 0:
        order = np.argsort(-detections.confidence)
        for idx in order:
            box = detections.xyxy[idx]
            conf = float(detections.confidence[idx])
            label = get_label(int(detections.class_id[idx]))
            x1, y1, x2, y2 = [float(v) for v in box]
            results.append({
                "class": label,
                "confidence": round(conf, 4),
                "bbox": [x1, y1, x2, y2],
                "bbox_norm": [x1 / w, y1 / h, x2 / w, y2 / h],
            })

    print(f"✅ 辨識完成（模式：{infer_mode}），共偵測 {len(results)} 件")
    return {
        "image_size": {"width": w, "height": h},
        "mode": infer_mode,
        "count": len(results),
        "detections": results,
    }


if __name__ == "__main__":
    subprocess.Popen(
    ["ngrok", "http", f"--url={NGROK_DOMAIN}", str(PORT)],
    creationflags=subprocess.CREATE_NEW_CONSOLE if os.name == "nt" else 0,
)
    print(f"\n🚀 本機伺服器已上線：{NGROK_DOMAIN}")
    print("💡 只要不關掉這個視窗，手機跟網頁就能一直連線使用！\n")

    uvicorn.run(app, host="0.0.0.0", port=PORT)