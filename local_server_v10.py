import io
import os
import torch
import uvicorn
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps
from pyngrok import ngrok
from rfdetr import RFDETRMedium
from fastapi.responses import FileResponse

# ================= 設定區 =================
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoint_best_ema.pth")
NGROK_AUTHTOKEN = "3O1IfMvuSeFcWgiv19lR8xRAyyL_pqYsnFcan9sxXsyzv32G"  # ← 換成你的 ngrok Authtoken
NGROK_DOMAIN = "https://vaporizer-lucid-said.ngrok-free.dev"
CLASS_NAMES = ["aluminum can", "glass bottle", "plastic bag", "plastic bottle"]
PORT = 8000
# ==========================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"找不到模型檔：{MODEL_PATH}，請確認 checkpoint_best_ema.pth 與本程式放在同一個資料夾！")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"正在載入 RF-DETR v10 模型（使用裝置：{device}）...")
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

@app.get("/")
def serve_frontend():
    return FileResponse(os.path.join(BASE_DIR, "index.html"))
@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model": "RFDETRMedium-v10",
        "device": device,
        "classes": CLASS_NAMES
    }

@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    threshold: float = Form(0.3)
):
    image_bytes = await file.read()
    # 自動修正手機直拍照片的 EXIF 旋轉方向
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
    w, h = image.size

    detections = model.predict(image, threshold=threshold)

    results = []
    for box, conf, cls_id in zip(detections.xyxy, detections.confidence, detections.class_id):
        cls_idx = int(cls_id)
        if hasattr(model, "class_names") and model.class_names and cls_idx in model.class_names:
            label = model.class_names[cls_idx]
        elif 0 <= cls_idx < len(CLASS_NAMES):
            label = CLASS_NAMES[cls_idx]
        elif 1 <= cls_idx <= len(CLASS_NAMES):
            label = CLASS_NAMES[cls_idx - 1]
        else:
            label = f"class_{cls_idx}"

        x1, y1, x2, y2 = [float(v) for v in box]
        results.append({
            "class": label,
            "confidence": round(float(conf), 4),
            "bbox": [x1, y1, x2, y2],
            "bbox_norm": [x1 / w, y1 / h, x2 / w, y2 / h]
        })

    return {
        "image_size": {"width": w, "height": h},
        "count": len(results),
        "detections": results
    }

if __name__ == "__main__":
    import subprocess
    subprocess.Popen(["ngrok", "http", f"--url={NGROK_DOMAIN}", str(PORT)])
    print(f"\n🚀 本機伺服器已上線：{NGROK_DOMAIN}")
    print("💡 只要不關掉這個視窗，手機跟網頁就能一直連線使用！\n")

    uvicorn.run(app, host="0.0.0.0", port=PORT)