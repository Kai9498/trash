import io
import os
import subprocess
from typing import Optional
import numpy as np
import torch
import uvicorn
import supervision as sv
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, ImageOps, ExifTags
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

# 材質危害與清理急迫度權重
CLASS_WEIGHTS = {
    "plastic bag": 1.5,     # 最易隨風入海、危害海洋生物
    "glass bottle": 1.3,    # 易碎、具割傷風險
    "plastic bottle": 1.0,  # 體積大、難分解
    "aluminum can": 0.8,    # 較重不易飄散、具回收價值
}
# ==========================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"找不到模型檔！請確認 checkpoint_best_total.pth 或 checkpoint_best_ema.pth 與本程式放在同一個資料夾：{BASE_DIR}"
    )

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"正在載入 RF-DETR v10 模型：{os.path.basename(MODEL_PATH)}（裝置：{device}）...")
if os.path.basename(MODEL_PATH) != "checkpoint_best_total.pth":
    print("⚠️ 提醒：目前載入的是 checkpoint_best_ema.pth，建議補放 checkpoint_best_total.pth 以完全對齊 Colab 效果。")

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


def _to_float(val) -> float:
    if isinstance(val, tuple) and len(val) == 2:
        return float(val[0]) / float(val[1]) if val[1] else 0.0
    return float(val)


def _dms_to_deg(dms, ref: str) -> Optional[float]:
    if not dms or len(dms) != 3:
        return None
    deg = _to_float(dms[0]) + _to_float(dms[1]) / 60.0 + _to_float(dms[2]) / 3600.0
    if str(ref).upper() in ("S", "W"):
        deg = -deg
    return round(deg, 6)


def extract_exif_gps(raw_image: Image.Image) -> dict:
    """從原始照片 EXIF 擷取 GPS 經緯度與海拔高度（需在轉正與 convert 之前呼叫）"""
    try:
        exif = raw_image.getexif()
        if not exif:
            return {"has_gps": False, "lat": None, "lng": None, "alt": None, "source": "none"}

        gps_ifd = None
        if hasattr(exif, "get_ifd"):
            gps_ifd = exif.get_ifd(ExifTags.IFD.GPSInfo)
        if not gps_ifd:
            gps_ifd = exif.get(34853)
        if not isinstance(gps_ifd, dict) or not gps_ifd:
            return {"has_gps": False, "lat": None, "lng": None, "alt": None, "source": "none"}

        gps_data = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps_ifd.items()}
        lat = _dms_to_deg(gps_data.get("GPSLatitude"), gps_data.get("GPSLatitudeRef", "N"))
        lng = _dms_to_deg(gps_data.get("GPSLongitude"), gps_data.get("GPSLongitudeRef", "E"))

        alt = None
        if "GPSAltitude" in gps_data:
            alt = round(_to_float(gps_data["GPSAltitude"]), 2)
            if gps_data.get("GPSAltitudeRef") in (1, b"\x01"):
                alt = -alt

        if lat is not None and lng is not None:
            return {"has_gps": True, "lat": lat, "lng": lng, "alt": alt, "source": "exif"}
    except Exception as e:
        print(f"  ↳ EXIF GPS 解析略過：{e}")

    return {"has_gps": False, "lat": None, "lng": None, "alt": None, "source": "none"}


def analyze_density_and_priority(
    results: list,
    img_w: int,
    img_h: int,
    eval_threshold: float = 0.50,
    grid_cols: int = 4,
    grid_rows: int = 3,
) -> dict:
    """自動判斷近拍／中距／空拍模式，並依物品數量、種類權重與聚集度計算優先等級"""
    valid = [r for r in results if r["confidence"] >= eval_threshold]
    total_count = len(valid)

    if total_count == 0:
        return {
            "eval_threshold": eval_threshold,
            "distance_mode": "unknown",
            "distance_label": "無目標",
            "median_side_pct": 0.0,
            "valid_count": 0,
            "distinct_classes": 0,
            "high_risk_count": 0,
            "weighted_score": 0.0,
            "area_ratio_pct": 0.0,
            "cluster_bonus": 0.0,
            "diversity_bonus": 0.0,
            "max_cell_count": 0,
            "hotspots": [],
            "grid_counts": [[0] * grid_cols for _ in range(grid_rows)],
            "priority_score": 0.0,
            "priority_level": "P0",
            "priority_label": "無需處理",
            "color": "gray",
            "recommendation": "未偵測到有效垃圾目標，維持常規巡檢即可。",
        }

    # 1. 判斷拍攝距離模式（依單一物件最長邊佔畫面的中位數比例）
    side_ratios = [
        max((r["bbox"][2] - r["bbox"][0]) / img_w, (r["bbox"][3] - r["bbox"][1]) / img_h)
        for r in valid
    ]
    median_side = float(np.median(side_ratios))
    if median_side >= 0.22:
        distance_mode, distance_label = "closeup", "近拍特寫"
    elif median_side >= 0.12:
        distance_mode, distance_label = "mid", "中距平拍"
    else:
        distance_mode, distance_label = "aerial", "空拍遠距"

    # 2. 材質危害加權與種類統計
    weighted_score = sum(CLASS_WEIGHTS.get(r["class"], 1.0) for r in valid)
    distinct_classes = len(set(r["class"] for r in valid))
    high_risk_count = sum(1 for r in valid if r["class"] in ("plastic bag", "glass bottle"))
    diversity_bonus = 1.0 if (distinct_classes >= 3 and total_count >= 4) else 0.0

    # 3. 不重複聯集面積佔比與 4x3 空間網格聚集度
    mask_size = 200
    mask = np.zeros((mask_size, mask_size), dtype=bool)
    grid_counts = [[0] * grid_cols for _ in range(grid_rows)]

    for r in valid:
        x1, y1, x2, y2 = r["bbox"]
        mx1 = max(0, min(mask_size - 1, int(x1 / img_w * mask_size)))
        mx2 = max(mx1 + 1, min(mask_size, int(np.ceil(x2 / img_w * mask_size))))
        my1 = max(0, min(mask_size - 1, int(y1 / img_h * mask_size)))
        my2 = max(my1 + 1, min(mask_size, int(np.ceil(y2 / img_h * mask_size))))
        mask[my1:my2, mx1:mx2] = True

        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        col = min(grid_cols - 1, max(0, int(cx / img_w * grid_cols)))
        row = min(grid_rows - 1, max(0, int(cy / img_h * grid_rows)))
        grid_counts[row][col] += 1

    area_ratio_pct = float(mask.mean()) * 100.0
    hotspots = []
    max_cell_count = 0
    for r_idx in range(grid_rows):
        for c_idx in range(grid_cols):
            cnt = grid_counts[r_idx][c_idx]
            if cnt > max_cell_count:
                max_cell_count = cnt
            if cnt >= 3:
                hotspots.append({"row": r_idx, "col": c_idx, "count": cnt})

    # 4. 依拍攝模式套用不同面積與聚集加權
    if distance_mode == "closeup":
        # 近拍不採計面積與聚集，避免單一近物佔滿畫面造成誤判
        area_score = 0.0
        cluster_bonus = 0.0
    elif distance_mode == "mid":
        area_score = min(area_ratio_pct * 0.15, 2.0) if total_count >= 3 else 0.0
        cluster_bonus = min((max_cell_count - 2) * 1.0, 3.0) if max_cell_count >= 4 else 0.0
    else:
        area_score = min(area_ratio_pct * 1.2, 6.0) if total_count >= 3 else 0.0
        cluster_bonus = min((max_cell_count - 2) * 1.5, 6.0) if max_cell_count >= 3 else 0.0

    priority_score = round(weighted_score + area_score + cluster_bonus + diversity_bonus, 2)

    # 5. 依距離模式與數量保護判定優先等級
    if distance_mode == "closeup":
        if total_count >= 7 and priority_score >= 10.0:
            level, label, color = "P1", "高優先", "red"
            rec = f"近拍範圍內聚集 {total_count} 件垃圾（含 {high_risk_count} 件高危品項），建議立即清理。"
        elif total_count >= 3 and priority_score >= 5.0:
            level, label, color = "P2", "中優先", "yellow"
            rec = f"近拍偵測到 {total_count} 件垃圾（{distinct_classes} 類），建議列入清理排程。"
        else:
            level, label, color = "P3", "低優先", "green"
            rec = f"近拍僅見零星 {total_count} 件垃圾（已排除近距面積誤差），順手清理即可。"
    elif distance_mode == "mid":
        if total_count >= 6 and priority_score >= 11.0:
            level, label, color = "P1", "高優先", "red"
            rec = f"中距視野含 {total_count} 件垃圾且分布密集，建議優先派員處理。"
        elif total_count >= 3 and priority_score >= 5.0:
            level, label, color = "P2", "中優先", "yellow"
            rec = f"具一定污染量（{total_count} 件 / {distinct_classes} 類），建議列入定期清理。"
        else:
            level, label, color = "P3", "低優先", "green"
            rec = "屬零星散落垃圾，維持常規巡檢即可。"
    else:
        if priority_score >= 12.0 or max_cell_count >= 5:
            level, label, color = "P1", "高優先", "red"
            rec = "空拍區域垃圾量大或形成明顯堆疊熱區，建議優先派遣人力與清運車輛處理。"
        elif priority_score >= 5.0 or max_cell_count >= 3:
            level, label, color = "P2", "中優先", "yellow"
            rec = "空拍區域具一定污染量或局部聚集，建議列入近期清理排程。"
        else:
            level, label, color = "P3", "低優先", "green"
            rec = "空拍區域僅有零星散落垃圾，維持常規巡檢即可。"

    return {
        "eval_threshold": eval_threshold,
        "distance_mode": distance_mode,
        "distance_label": distance_label,
        "median_side_pct": round(median_side * 100.0, 1),
        "valid_count": total_count,
        "distinct_classes": distinct_classes,
        "high_risk_count": high_risk_count,
        "weighted_score": round(weighted_score, 2),
        "area_ratio_pct": round(area_ratio_pct, 2),
        "cluster_bonus": round(cluster_bonus, 2),
        "diversity_bonus": round(diversity_bonus, 2),
        "max_cell_count": max_cell_count,
        "hotspots": hotspots,
        "grid_counts": grid_counts,
        "priority_score": priority_score,
        "priority_level": level,
        "priority_label": label,
        "color": color,
        "recommendation": rec,
    }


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
    min_side_ratio: float = 0.014,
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

    # 濾除極小碎點誤報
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

            ix1, iy1 = max(b[0], kb[0]), max(b[1], kb[1])
            ix2, iy2 = min(b[2], kb[2]), min(b[3], kb[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)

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
        "features": ["slicing", "exif_gps", "density_priority"],
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    threshold: float = Form(0.50),
    priority_threshold: float = Form(0.50),
    lat: Optional[float] = Form(None),
    lng: Optional[float] = Form(None),
    alt: Optional[float] = Form(None),
    gps_source: Optional[str] = Form(None),
):
    image_bytes = await file.read()
    raw_image = Image.open(io.BytesIO(image_bytes))

    # 1. 優先採用前端傳入的定位（EXIF / 手機 GPS / 地圖手動點選），否則嘗試從後端讀照片 EXIF
    if lat is not None and lng is not None:
        location = {
            "has_gps": True,
            "lat": round(float(lat), 6),
            "lng": round(float(lng), 6),
            "alt": round(float(alt), 2) if alt is not None else None,
            "source": gps_source or "client",
        }
    else:
        location = extract_exif_gps(raw_image)

    # 2. 自動修正手機直拍照片的 EXIF 旋轉方向並推論
    image = ImageOps.exif_transpose(raw_image).convert("RGB")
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

    # 3. 計算垃圾密集度與優先處理等級
    eval_th = max(float(threshold), float(priority_threshold))
    density_analysis = analyze_density_and_priority(results, w, h, eval_threshold=eval_th)

    gps_log = f"({location['lat']}, {location['lng']}) [{location['source']}]" if location["has_gps"] else "無座標"
    print(
        f"✅ 辨識完成（模式：{infer_mode}）| 偵測 {len(results)} 件 | "
        f"優先度：{density_analysis['priority_level']} {density_analysis['priority_label']} "
        f"({density_analysis['priority_score']}分, 面積 {density_analysis['area_ratio_pct']}%) | 定位：{gps_log}"
    )

    return {
        "image_size": {"width": w, "height": h},
        "mode": infer_mode,
        "count": len(results),
        "detections": results,
        "location": location,
        "density_analysis": density_analysis,
    }


if __name__ == "__main__":
    subprocess.Popen(
        ["ngrok", "http", f"--url={NGROK_DOMAIN}", str(PORT)],
        creationflags=subprocess.CREATE_NEW_CONSOLE if os.name == "nt" else 0,
    )
    print(f"\n🚀 本機伺服器已上線：{NGROK_DOMAIN}")
    print("💡 只要不關掉這個視窗，手機跟網頁就能一直連線使用！\n")

    uvicorn.run(app, host="0.0.0.0", port=PORT)