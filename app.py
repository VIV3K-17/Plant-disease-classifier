from flask import Flask, render_template, request, url_for, abort
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import tensorflow as tf
import numpy as np
import os
import uuid

app = Flask(__name__)

# ===== App config =====
app.config["UPLOAD_FOLDER"] = os.path.join("static", "uploads")
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10MB
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# ===== Model & labels =====
MODEL_PATH = os.path.join("model", "plant_disease_model.h5")
model = load_model(MODEL_PATH)

LABELS_PATH = os.path.join("model", "labels.txt")
if os.path.exists(LABELS_PATH):
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        class_labels = [line.strip() for line in f if line.strip()]
else:
    DATASET_DIR = os.path.join("Dataset_1")
    if os.path.isdir(DATASET_DIR):
        class_labels = sorted(os.listdir(DATASET_DIR))
    else:
        class_labels = []

# ===== Helper to normalize label names =====
def normalize_label(name: str) -> str:
    """
    Make label names consistent:
    - collapse multiple underscores,
    - lowercase everything.
    E.g. "Tomato__Tomato_YellowLeaf__Curl_Virus"
         -> "tomato_tomato_yellowleaf_curl_virus"
    """
    while "__" in name:
        name = name.replace("__", "_")
    return name.strip().lower()

# ===== Per-disease precautions / preventions =====
# Keys are NORMALIZED (use the form you get after normalize_label)
DISEASE_INFO = {

    # ---------------------------------------------------
    # PEPPER
    # ---------------------------------------------------

    "pepper_bell_bacterial_spot": {
        "precautions": [
            "Avoid overhead watering to reduce splash-based spread.",
            "Remove leaves with water-soaked lesions immediately.",
            "Sanitize pruning tools before and after use."
        ],
        "preventions": [
            "Use disease-free seeds or transplants.",
            "Apply copper-based bactericides when disease pressure is high.",
            "Rotate peppers and tomatoes for at least 2–3 years.",
            "Maintain airflow using proper plant spacing."
        ],
        "doc_url": "https://extension.umn.edu/disease-management/bacterial-spot-tomato-and-pepper"
    },

    "pepper_bell_healthy": {
        "precautions": [
            "Avoid wetting the foliage unnecessarily.",
            "Keep soil well-drained and nutrient-balanced.",
            "Monitor plants weekly for signs of disease."
        ],
        "preventions": [
            "Maintain proper watering and feeding schedule.",
            "Keep the area weed-free.",
            "Space plants properly to avoid humidity buildup."
        ],
        "doc_url": "https://extension.umn.edu/vegetables/growing-peppers"
    },

    # ---------------------------------------------------
    # POTATO
    # ---------------------------------------------------

    "potato_early_blight": {
        "precautions": [
            "Monitor lower leaves for target-like brown lesions.",
            "Remove infected leaves early to slow spread.",
            "Avoid watering foliage, especially in the evening."
        ],
        "preventions": [
            "Use resistant potato varieties when available.",
            "Rotate potatoes for at least 3 seasons.",
            "Improve soil health using compost.",
            "Use recommended fungicides (chlorothalonil, mancozeb) when needed."
        ],
        "doc_url": "https://ipm.cahnr.uconn.edu/early-blight-and-late-blight-of-potato/"
    },

    "potato_healthy": {
        "precautions": [
            "Avoid waterlogging and maintain soil drainage.",
            "Inspect leaves weekly for early signs of blight or pests."
        ],
        "preventions": [
            "Use certified seed potatoes.",
            "Maintain a proper fertilization schedule.",
            "Practice yearly crop rotation."
        ],
        "doc_url": "https://extension.umn.edu/vegetables/growing-potatoes"
    },

    "potato_late_blight": {
        "precautions": [
            "Remove leaves with water-soaked or brown lesions.",
            "Do not leave foliage wet for long hours.",
            "Avoid overcrowding plants."
        ],
        "preventions": [
            "Use resistant varieties when available.",
            "Use copper-based fungicides preventively in high-risk climates.",
            "Destroy infected debris after harvest."
        ],
        "doc_url": "https://extension.umn.edu/disease-management/late-blight"
    },

    # ---------------------------------------------------
    # TOMATO
    # ---------------------------------------------------

    "tomato_target_spot": {
        "precautions": [
            "Remove infected leaves showing target-like brown spots.",
            "Avoid wetting foliage.",
            "Improve ventilation to reduce humidity."
        ],
        "preventions": [
            "Use drip irrigation instead of sprinklers.",
            "Apply recommended fungicides during high humidity.",
            "Ensure proper spacing between plants."
        ],
        "doc_url": "https://plantvillage.psu.edu/topics/tomato/infos"
    },

    "tomato_tomato_mosaic_virus": {
        "precautions": [
            "Avoid handling healthy plants after touching infected ones.",
            "Disinfect hands, tools, and gloves regularly.",
            "Remove infected plants immediately."
        ],
        "preventions": [
            "Plant certified virus-free seeds.",
            "Control aphids and other insect vectors.",
            "Avoid smoking near plants (virus can spread from tobacco)."
        ],
        "doc_url": "https://extension.umn.edu/disease-management/tobacco-mosaic-virus-tmv"
    },

    "tomato_tomato_yellowleaf_curl_virus": {
        "precautions": [
            "Remove plants showing yellow curling leaves.",
            "Monitor and reduce whitefly populations.",
            "Avoid touching infected plants then touching healthy ones."
        ],
        "preventions": [
            "Use insect-proof nets for nurseries.",
            "Apply insecticidal soap or neem oil to control whiteflies.",
            "Grow resistant/tolerant varieties."
        ],
        "doc_url": "https://extension.umn.edu/disease-management/tomato-yellow-leaf-curl-virus"
    },

    "tomato_bacterial_spot": {
        "precautions": [
            "Remove leaves with small dark water-soaked spots.",
            "Avoid overhead irrigation.",
            "Avoid working with plants when foliage is wet."
        ],
        "preventions": [
            "Use certified disease-free seed.",
            "Apply copper-based bactericides early in the season.",
            "Practice strict crop rotation."
        ],
        "doc_url": "https://extension.umn.edu/disease-management/bacterial-spot-tomato-and-pepper"
    },

    "tomato_early_blight": {
        "precautions": [
            "Remove lower leaves showing dark concentric rings.",
            "Keep foliage as dry as possible.",
            "Decrease plant crowding."
        ],
        "preventions": [
            "Rotate tomato crops annually.",
            "Mulch soil to prevent soil splash.",
            "Use preventive fungicides in high-risk conditions."
        ],
        "doc_url": "https://ipm.illinois.edu/diseases/tomato-early-blight"
    },

    "tomato_healthy": {
        "precautions": [
            "Maintain good spacing and airflow.",
            "Keep foliage dry as much as possible."
        ],
        "preventions": [
            "Use disease-resistant varieties.",
            "Maintain balanced watering and fertilizing.",
            "Monitor for pests weekly."
        ],
        "doc_url": "https://extension.umn.edu/vegetables/growing-tomatoes"
    },

    "tomato_late_blight": {
        "precautions": [
            "Remove leaves showing brown or water-soaked lesions.",
            "Avoid watering foliage late in the day.",
            "Do not overcrowd tomatoes."
        ],
        "preventions": [
            "Use copper fungicides preventively if blight is common in your area.",
            "Destroy infected debris and volunteer plants.",
            "Grow resistant varieties if available."
        ],
        "doc_url": "https://extension.umn.edu/disease-management/late-blight-tomato"
    },

    "tomato_leaf_mold": {
        "precautions": [
            "Improve airflow around plants and inside greenhouses.",
            "Remove leaves with velvety mold on the underside.",
            "Reduce humidity whenever possible."
        ],
        "preventions": [
            "Avoid overhead watering.",
            "Use resistant or tolerant varieties.",
            "Apply preventive fungicides if humidity stays high."
        ],
        "doc_url": "https://www.vegetables.cornell.edu/pest-management/disease-factsheets/tomato-leaf-mold/"
    },

    "tomato_septoria_leaf_spot": {
        "precautions": [
            "Remove leaves with tiny black-edged spots.",
            "Avoid handling wet plants.",
            "Keep foliage dry by watering at the base."
        ],
        "preventions": [
            "Mulch the soil to prevent soil splash.",
            "Use fungicides such as chlorothalonil if infection is severe.",
            "Rotate crops each season."
        ],
        "doc_url": "https://extension.umn.edu/disease-management/septoria-leaf-spot"
    },

    "tomato_spider_mites_two_spotted_spider_mite": {
        "precautions": [
            "Check underside of leaves for mites and webbing.",
            "Mist lightly to disrupt mites (they prefer dry heat).",
            "Remove heavily infested leaves."
        ],
        "preventions": [
            "Release natural predators like ladybugs or predatory mites.",
            "Apply neem oil or miticides if infestation increases.",
            "Maintain moderate humidity around the plants."
        ],
        "doc_url": "https://ipm.ucanr.edu/agriculture/tomato/two-spotted-spider-mite/"
    }

}


# ===== Helpers =====
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def prepare_image(img_path: str):
    img = image.load_img(img_path)
    if hasattr(img, "mode") and img.mode != "RGB":
        img = img.convert("RGB")

    img = img.resize((224, 224))
    arr = image.img_to_array(img)
    arr = np.expand_dims(arr, axis=0)
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    return arr

# ===== Routes =====
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        abort(400, description="No file part in the request.")

    file = request.files["file"]
    if file.filename == "":
        abort(400, description="No file selected.")

    if not allowed_file(file.filename):
        abort(400, description="Unsupported file type. Allowed: jpg, jpeg, png, webp")

    base = secure_filename(file.filename)
    name, ext = os.path.splitext(base)
    unique_name = f"{name}-{uuid.uuid4().hex[:8]}{ext.lower()}"

    save_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
    file.save(save_path)

    try:
        img_array = prepare_image(save_path)
        preds = model.predict(img_array)
        class_index = int(np.argmax(preds))
        confidence = float(np.max(preds))

        if class_labels and 0 <= class_index < len(class_labels):
            label = class_labels[class_index]
        else:
            label = f"Class {class_index}"
    except Exception as e:
        abort(500, description=f"Prediction failed: {e}")

    relative = os.path.join("uploads", unique_name).replace("\\", "/")
    img_url = url_for("static", filename=relative)

    # ===== NEW: look up precautions / preventions =====
    norm_label = normalize_label(label)
    disease_info = DISEASE_INFO.get(norm_label, {})

    precautions = disease_info.get("precautions", [])
    preventions = disease_info.get("preventions", [])
    doc_url = disease_info.get("doc_url")

    suggestions = []
    suggestions.extend([f"Precaution – {p}" for p in precautions])
    suggestions.extend([f"Prevention – {p}" for p in preventions])

    return render_template(
        "result.html",
        label=label,
        img_path=save_path,
        img_url=img_url,
        confidence=confidence,
        suggestions=suggestions,
        doc_url=doc_url,
    )

if __name__ == "__main__":
    app.run(debug=True)
