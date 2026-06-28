from pathlib import Path
from fastapi import FastAPI, File, UploadFile, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

import numpy as np
from PIL import Image, ImageOps
import json
import io
import tensorflow as tf

app = FastAPI(title="Potato Leaf Disease Detection")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent

app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

MODEL_PATH = BASE_DIR / "model" / "potato_leaf_model_1.keras"
CLASS_NAMES_PATH = BASE_DIR / "class_names.json"
MIN_CONFIDENCE_THRESHOLD = 98.0

with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
    class_names = json.load(f)

model = tf.keras.models.load_model(MODEL_PATH, compile=False)

MODEL_INPUT_SHAPE = model.input_shape[1:3]
print(f"Model input size: {MODEL_INPUT_SHAPE}")
print(f"Class names: {class_names}")


# =========================================================
# Function: Predict Image
# =========================================================
def predict_image(image: Image.Image):
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")
    image = image.resize(MODEL_INPUT_SHAPE)

    img_array = tf.keras.preprocessing.image.img_to_array(image)
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array, verbose=0)
    scores = np.squeeze(predictions)

    predicted_index = int(np.argmax(scores))
    confidence = round(float(np.max(scores) * 100), 2)

    if predicted_index >= len(class_names):
        raise ValueError(
            f"Model output classes = {len(scores)}, but class_names = {len(class_names)}"
        )

    predicted_class = class_names[predicted_index]

    return predicted_class, confidence


def get_leaf_image_metrics(image: Image.Image) -> dict:
    """Return heuristic metrics for deciding whether an image is likely a potato leaf photo."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)

    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)

    # Vegetation-like pixels (green-yellow/brown spectrum with some saturation).
    max_rgb = np.max(rgb, axis=2).astype(np.float32)
    min_rgb = np.min(rgb, axis=2).astype(np.float32)
    delta = max_rgb - min_rgb

    hue = np.zeros_like(max_rgb, dtype=np.float32)
    non_zero = delta > 0

    r_max = (max_rgb == r) & non_zero
    g_max = (max_rgb == g) & non_zero
    b_max = (max_rgb == b) & non_zero

    hue[r_max] = (60 * ((g[r_max] - b[r_max]) / delta[r_max]) + 360) % 360
    hue[g_max] = 60 * (((b[g_max] - r[g_max]) / delta[g_max]) + 2)
    hue[b_max] = 60 * (((r[b_max] - g[b_max]) / delta[b_max]) + 4)

    saturation = np.where(max_rgb == 0, 0, (delta / max_rgb) * 255)
    value = max_rgb

    # Vegetation-colored pixels include green / yellow-green / brown leaf tones.
    vegetation_mask = (
        (hue >= 15) & (hue <= 140)
        & (saturation >= 35)
        & (value >= 30)
    )

    h, w, _ = rgb.shape
    y1, y2 = int(h * 0.2), int(h * 0.8)
    x1, x2 = int(w * 0.2), int(w * 0.8)
    center_mask = vegetation_mask[y1:y2, x1:x2]

    vegetation_ratio = float(np.mean(vegetation_mask))
    center_vegetation_ratio = float(np.mean(center_mask)) if center_mask.size else 0.0

    # Basic skin-color heuristic (helps reject portraits/stadium crowd images).
    skin_mask = (
        (r > 95) & (g > 40) & (b > 20)
        & ((np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)) > 15)
        & (np.abs(r - g) > 15)
        & (r > g) & (r > b)
    )
    skin_ratio = float(np.mean(skin_mask))

    def largest_connected_ratio(mask: np.ndarray) -> float:
        mask = mask.astype(np.uint8)
        visited = np.zeros(mask.shape, dtype=bool)
        rows, cols = mask.shape
        max_area = 0

        for row in range(rows):
            for col in range(cols):
                if mask[row, col] and not visited[row, col]:
                    area = 0
                    stack = [(row, col)]
                    visited[row, col] = True

                    while stack:
                        r0, c0 = stack.pop()
                        area += 1

                        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                            nr, nc = r0 + dr, c0 + dc
                            if 0 <= nr < rows and 0 <= nc < cols:
                                if mask[nr, nc] and not visited[nr, nc]:
                                    visited[nr, nc] = True
                                    stack.append((nr, nc))

                    if area > max_area:
                        max_area = area
                        if max_area >= rows * cols * 0.10:
                            return float(max_area) / float(rows * cols)

        return float(max_area) / float(rows * cols)

    large_region_ratio = largest_connected_ratio(vegetation_mask)

    score = (0.50 * vegetation_ratio) + (0.30 * center_vegetation_ratio) + (0.20 * large_region_ratio)
    score = score - (0.25 * skin_ratio)
    score = round(max(0.0, min(1.0, score)), 4)

    return {
        "leaf_score": score,
        "vegetation_ratio": round(vegetation_ratio, 4),
        "center_vegetation_ratio": round(center_vegetation_ratio, 4),
        "large_region_ratio": round(large_region_ratio, 4),
        "skin_ratio": round(skin_ratio, 4),
    }


# =========================================================
# Function: Confidence Status
# =========================================================
def get_confidence_status(confidence: float) -> str:
    if confidence >= 90:
        return "Very Confident"

    if confidence >= 80:
        return "Good Confidence"

    if confidence >= 70:
        return "Acceptable Confidence"

    return "Low Confidence - Please upload a clearer potato leaf image"


# =========================================================
# Function: Run Prediction
# =========================================================
async def run_prediction(file: UploadFile):
    allowed_types = ["image/jpeg", "image/jpg", "image/png", "image/webp"]

    if file.content_type not in allowed_types:
        return {
            "ok": False,
            "prediction": None,
            "confidence": None,
            "status": None,
            "error": "Only JPG, JPEG, PNG, or WEBP images are allowed.",
            "uploaded_filename": file.filename,
        }

    contents = await file.read()

    if not contents:
        return {
            "ok": False,
            "prediction": None,
            "confidence": None,
            "status": None,
            "error": "The uploaded file is empty.",
            "uploaded_filename": file.filename,
        }

    try:
        image_obj = Image.open(io.BytesIO(contents))
        metrics = get_leaf_image_metrics(image_obj)
        leaf_score = metrics["leaf_score"]
        vegetation_ratio = metrics["vegetation_ratio"]
        center_vegetation_ratio = metrics["center_vegetation_ratio"]
        large_region_ratio = metrics.get("large_region_ratio", 0.0)
        skin_ratio = metrics["skin_ratio"]

        # Enhanced guardrail for out-of-scope images.
        is_out_of_scope = (
            leaf_score < 0.35
            or vegetation_ratio < 0.24
            or center_vegetation_ratio < 0.18
            or large_region_ratio < 0.05
            or (skin_ratio > 0.12 and vegetation_ratio < 0.45)
        )

        prediction, confidence = predict_image(image_obj)

        if is_out_of_scope or confidence < MIN_CONFIDENCE_THRESHOLD:
            error_message = (
                "Confidence is below 98%. This image is not accepted for reliable potato leaf detection. "
                "Please upload a clearer potato leaf image."
            )
            return {
                "ok": False,
                "prediction": None,
                "confidence": None,
                "status": "Out of Scope",
                "error": error_message,
                "uploaded_filename": file.filename,
                "leaf_score": leaf_score,
                "vegetation_ratio": vegetation_ratio,
                "center_vegetation_ratio": center_vegetation_ratio,
                "large_region_ratio": large_region_ratio,
                "skin_ratio": skin_ratio,
            }

        status = get_confidence_status(confidence)

        return {
            "ok": True,
            "prediction": prediction,
            "confidence": confidence,
            "status": status,
            "uploaded_filename": file.filename,
            "leaf_score": leaf_score,
            "vegetation_ratio": vegetation_ratio,
            "center_vegetation_ratio": center_vegetation_ratio,
            "skin_ratio": skin_ratio,
        }

    except Exception as exc:
        return {
            "ok": False,
            "prediction": None,
            "confidence": None,
            "status": None,
            "error": f"Error: {str(exc)}",
            "uploaded_filename": file.filename,
            "leaf_score": None,
            "vegetation_ratio": None,
            "center_vegetation_ratio": None,
            "skin_ratio": None,
        }


# =========================================================
# Routes
# =========================================================
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )


@app.post("/predict", response_class=HTMLResponse)
async def predict(request: Request, file: UploadFile = File(...)):
    result = await run_prediction(file)

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={**result}
    )


@app.post("/predict-json")
async def predict_json(file: UploadFile = File(...)):
    result = await run_prediction(file)
    return JSONResponse(result)