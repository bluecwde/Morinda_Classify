from flask import Flask, request, jsonify, render_template
import numpy as np 
import cv2
import base64
import os
import joblib
from skimage.feature import graycomatrix, graycoprops
from skimage.color import rgb2gray
from skimage import img_as_ubyte

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

IMAGE_SIZE = (128, 128)

# ─────────────────────────────────────────
# LOAD MODEL SVM PIPELINE (dari Colab)
# ─────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model', 'svm_pipeline.pkl')
svm_pipeline = None

if os.path.exists(MODEL_PATH):
    svm_pipeline = joblib.load(MODEL_PATH)
    print("✅ Model SVM pipeline berhasil dimuat!")
else:
    print("⚠️  svm_pipeline.pkl tidak ditemukan — menggunakan rule-based classifier sebagai fallback")

# Label sesuai Colab
LABEL_MAP = {
    "Belum Matang": {"cls": "mentah",  "color": "#2D6B42", "desc": "Buah masih hijau, keras, saturasi tinggi — belum siap panen"},
    "Setengah Matang": {"cls": "setengah", "color": "#C67C1A", "desc": "Buah dalam fase transisi kematangan — warna mulai berubah"},
    "Matang":       {"cls": "matang",  "color": "#5B8C2A", "desc": "Buah matang penuh, warna putih kekuningan — siap panen"},
    # fallback jika label berbeda
    "Mentah":       {"cls": "mentah",  "color": "#2D6B42", "desc": "Buah masih hijau, keras — belum siap panen"},
}

# ─────────────────────────────────────────
# FEATURE EXTRACTION (identik dengan Colab)
# ─────────────────────────────────────────

def normalize_brightness(img_rgb):
    img_hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_hsv[:, :, 2] = clahe.apply(img_hsv[:, :, 2])
    return cv2.cvtColor(img_hsv, cv2.COLOR_HSV2RGB)

def extract_hsv_features(img_rgb):
    img_hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    features = []
    for ch in range(3):
        channel = img_hsv[:, :, ch]
        features.append(float(np.mean(channel)))
        features.append(float(np.std(channel)))
    return features

def extract_glcm_features(img_rgb):
    gray = img_as_ubyte(rgb2gray(img_rgb))
    gray = np.clip(gray, 0, 255).astype(np.uint8)
    angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    glcm = graycomatrix(gray, distances=[1], angles=angles,
                        levels=256, symmetric=True, normed=True)
    props = ["contrast", "dissimilarity", "homogeneity",
             "energy", "correlation", "ASM"]
    features = []
    for prop in props:
        val = graycoprops(glcm, prop)
        features.append(float(val.mean()))
    return features

def extract_all_features(img_rgb):
    """Return (hsv_feats, glcm_feats) terpisah untuk display,
       dan combined list untuk prediksi model."""
    img_rgb = normalize_brightness(img_rgb)
    hsv_feats  = extract_hsv_features(img_rgb)
    glcm_feats = extract_glcm_features(img_rgb)
    return hsv_feats, glcm_feats

def extract_glcm_matrices_for_display(img_rgb):
    img_norm = normalize_brightness(img_rgb)
    gray = img_as_ubyte(rgb2gray(img_norm))
    gray = np.clip(gray, 0, 255).astype(np.uint8)
    gray32 = np.clip((gray // 8).astype(np.uint8), 0, 31)
    matrices = {}
    angle_names = ['0°', '45°', '90°', '135°']
    angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    for name, angle in zip(angle_names, angles):
        glcm = graycomatrix(gray32, distances=[1], angles=[angle],
                            levels=32, symmetric=True, normed=True)
        mat = glcm[:, :, 0, 0]
        mat_norm = (mat / mat.max() * 255).astype(np.uint8) if mat.max() > 0 else mat.astype(np.uint8)
        matrices[name] = mat_norm.tolist()
    return matrices

# ─────────────────────────────────────────
# CLASSIFICATION — pakai model Colab jika ada
# ─────────────────────────────────────────

def classify_with_model(hsv_feats, glcm_feats):
    """Gunakan SVM pipeline dari Colab."""
    # LabelEncoder di Colab sort alphabetical:
    # 0 = Belum Matang, 1 = Matang, 2 = Setengah Matang
    DECODE = {
        0: "Belum Matang",
        1: "Matang",
        2: "Setengah Matang",
        "0": "Belum Matang",
        "1": "Matang",
        "2": "Setengah Matang",
        "Belum Matang": "Belum Matang",
        "Matang": "Matang",
        "Setengah Matang": "Setengah Matang",
    }

    features = np.array(hsv_feats + glcm_feats).reshape(1, -1)
    raw_pred = svm_pipeline.predict(features)[0]
    label = DECODE.get(raw_pred, DECODE.get(str(raw_pred), str(raw_pred)))

    proba_arr = svm_pipeline.predict_proba(features)[0]
    raw_classes = svm_pipeline.classes_
    # Decode semua class names
    proba = {}
    for raw_cls, p in zip(raw_classes, proba_arr):
        cls_name = DECODE.get(raw_cls, DECODE.get(str(raw_cls), str(raw_cls)))
        proba[cls_name] = round(float(p) * 100, 1)

    info = LABEL_MAP.get(label, {"cls": "mentah", "color": "#2D6B42", "desc": ""})
    conf = float(proba.get(label, 0))

    return {
        "label": label,
        "cls": info["cls"],
        "color": info["color"],
        "desc": info["desc"],
        "probabilities": proba,
        "confidence": conf,
        "color_score": 0,
        "texture_score": 0,
        "total_score": 0,
        "model_used": "SVM RBF Pipeline (trained — akurasi 82.11%)"
    }

def classify_rule_based(hsv_feats, glcm_feats):
    """Fallback jika model belum ada."""
    h_mean, h_std, s_mean, s_std, v_mean, v_std = hsv_feats
    contrast, dissimilarity, homogeneity, energy, correlation, asm = glcm_feats

    color_score = 0.0
    if h_mean < 25:   color_score -= 2.0
    elif h_mean < 40: color_score -= 1.0
    elif h_mean < 60: color_score += 0.5
    elif h_mean < 90: color_score += 1.5
    else:             color_score += 2.0

    if s_mean < 40:    color_score += 2.5
    elif s_mean < 80:  color_score += 1.5
    elif s_mean < 130: color_score += 0.0
    elif s_mean < 180: color_score -= 1.0
    else:              color_score -= 2.0

    if v_mean > 180:   color_score += 2.0
    elif v_mean > 140: color_score += 1.0
    elif v_mean > 100: color_score += 0.0
    elif v_mean > 70:  color_score -= 1.0
    else:              color_score -= 2.0

    texture_score = 0.0
    if homogeneity > 0.85:   texture_score += 1.5
    elif homogeneity > 0.75: texture_score += 0.8
    else:                    texture_score -= 1.0

    if contrast < 0.15:   texture_score += 1.0
    elif contrast < 0.35: texture_score += 0.3
    elif contrast < 0.6:  texture_score -= 0.3
    else:                 texture_score -= 1.0

    if energy > 0.08:   texture_score += 0.8
    elif energy > 0.04: texture_score += 0.3
    else:               texture_score -= 0.3

    total = (color_score * 0.7) + (texture_score * 0.3)

    if total >= 2.0:   label = "Matang"
    elif total >= 0.2: label = "Setengah Matang"
    else:              label = "Belum Matang"

    raw = {"Belum Matang": max(0,-total+1.5), "Setengah Matang": max(0,3-abs(total-1)), "Matang": max(0,total+1)}
    rt = sum(raw.values()) or 1
    proba = {k: round(v/rt*100,1) for k,v in raw.items()}

    info = LABEL_MAP.get(label, {"cls": "mentah", "color": "#2D6B42", "desc": ""})
    return {
        "label": label,
        "cls": info["cls"],
        "color": info["color"],
        "desc": info["desc"],
        "probabilities": proba,
        "confidence": proba.get(label, 0),
        "color_score": round(color_score, 3),
        "texture_score": round(texture_score, 3),
        "total_score": round(total, 3),
        "model_used": "Rule-based (fallback — letakkan svm_pipeline.pkl agar pakai model asli)"
    }

def generate_reasoning(hsv_feats, glcm_feats, label):
    h_mean, h_std, s_mean, s_std, v_mean, v_std = hsv_feats
    contrast, dissimilarity, homogeneity, energy, correlation, asm = glcm_feats
    reasons = []

    if s_mean < 60:
        reasons.append({"type":"color","icon":"🎨","title":"Saturasi Sangat Rendah",
            "text":f"Saturasi rata-rata {s_mean:.1f} (rendah) → warna cenderung putih/pucat. Ciri khas mengkudu matang."})
    elif s_mean < 120:
        reasons.append({"type":"color","icon":"🎨","title":"Saturasi Sedang",
            "text":f"Saturasi {s_mean:.1f} → warna transisi dari hijau ke putih, fase setengah matang."})
    else:
        reasons.append({"type":"color","icon":"🌿","title":"Saturasi Tinggi",
            "text":f"Saturasi {s_mean:.1f} (tinggi) → warna hijau pekat = buah masih mentah."})

    if v_mean > 160:
        reasons.append({"type":"color","icon":"☀️","title":"Kecerahan Tinggi",
            "text":f"Kecerahan (V) {v_mean:.1f} → permukaan terang = konsisten buah matang berwarna putih."})
    elif v_mean > 110:
        reasons.append({"type":"color","icon":"🌤️","title":"Kecerahan Sedang",
            "text":f"Kecerahan {v_mean:.1f} → rentang transisi = setengah matang."})
    else:
        reasons.append({"type":"color","icon":"🌑","title":"Kecerahan Rendah",
            "text":f"Kecerahan {v_mean:.1f} (gelap) = buah mentah berwarna hijau tua."})

    if h_mean < 35:
        reasons.append({"type":"color","icon":"🟢","title":"Hue Dominan Hijau",
            "text":f"Hue {h_mean:.1f} dalam rentang hijau (OpenCV 0-179) → kandungan klorofil tinggi, buah muda."})
    elif h_mean < 70:
        reasons.append({"type":"color","icon":"🟡","title":"Hue Kuning-Hijau",
            "text":f"Hue {h_mean:.1f} = kuning-kehijauan → fase transisi kematangan."})
    else:
        reasons.append({"type":"color","icon":"⚪","title":"Hue Terang",
            "text":f"Hue {h_mean:.1f} + saturasi rendah → warna hampir putih/krem = mengkudu matang."})

    if homogeneity > 0.8:
        reasons.append({"type":"texture","icon":"🔬","title":"Tekstur Halus (Homogeneity Tinggi)",
            "text":f"Homogeneity GLCM {homogeneity:.4f} (>0.80) → permukaan seragam dan halus = kulit buah melunak saat matang."})
    elif homogeneity > 0.65:
        reasons.append({"type":"texture","icon":"🔬","title":"Tekstur Sedang",
            "text":f"Homogeneity {homogeneity:.4f} → variasi tekstur sedang, permukaan belum sepenuhnya seragam."})
    else:
        reasons.append({"type":"texture","icon":"🔬","title":"Tekstur Kasar",
            "text":f"Homogeneity {homogeneity:.4f} rendah → banyak variasi piksel = permukaan keras dan berbenjol."})

    if contrast < 200:
        reasons.append({"type":"texture","icon":"📊","title":"Contrast GLCM",
            "text":f"Contrast {contrast:.2f} → {'perbedaan intensitas sedang-tinggi antar piksel tetangga.' if contrast > 50 else 'perbedaan intensitas antar piksel kecil = tekstur seragam.'}"})

    if energy > 0.07:
        reasons.append({"type":"texture","icon":"⚡","title":"Energy GLCM Tinggi",
            "text":f"Energy {energy:.4f} → distribusi intensitas piksel teratur dan repetitif = permukaan seragam."})
    else:
        reasons.append({"type":"texture","icon":"⚡","title":"Energy GLCM Rendah",
            "text":f"Energy {energy:.4f} (rendah) → distribusi piksel tidak beraturan = tekstur bervariasi."})

    return reasons

# ─────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    try:
        img_bytes = file.read()
        nparr = np.frombuffer(img_bytes, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            return jsonify({'error': 'Invalid image file'}), 400

        img_rgb = cv2.cvtColor(cv2.resize(img_bgr, IMAGE_SIZE), cv2.COLOR_BGR2RGB)

        # Extract features
        hsv_feats, glcm_feats = extract_all_features(img_rgb)
        h_mean, h_std, s_mean, s_std, v_mean, v_std = hsv_feats
        contrast, dissimilarity, homogeneity, energy, correlation, asm = glcm_feats

        # Classify — pakai model Colab jika tersedia
        if svm_pipeline is not None:
            result = classify_with_model(hsv_feats, glcm_feats)
        else:
            result = classify_rule_based(hsv_feats, glcm_feats)

        reasons = generate_reasoning(hsv_feats, glcm_feats, result["label"])
        glcm_matrices = extract_glcm_matrices_for_display(img_rgb)

        # Processed image (CLAHE)
        img_normalized = normalize_brightness(img_rgb)
        img_norm_bgr = cv2.cvtColor(img_normalized, cv2.COLOR_RGB2BGR)
        _, buffer = cv2.imencode('.jpg', img_norm_bgr)
        img_b64 = base64.b64encode(buffer).decode('utf-8')

        # Grayscale image
        gray = img_as_ubyte(rgb2gray(img_normalized))
        gray_bgr = cv2.cvtColor(np.clip(gray, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        _, gray_buffer = cv2.imencode('.jpg', gray_bgr)
        gray_b64 = base64.b64encode(gray_buffer).decode('utf-8')

        # Build prediction dict untuk frontend (sesuaikan key)
        prediction_out = {
            "label": result["label"],
            "color": result.get("color", "#2D6B42"),
            "color_score": result.get("color_score", 0),
            "texture_score": result.get("texture_score", 0),
            "total_score": result.get("total_score", 0),
            "probabilities": result["probabilities"],
            "model_used": result.get("model_used", ""),
        }

        return jsonify({
            'success': True,
            'prediction': prediction_out,
            'features': {
                'hsv': {
                    'H_mean': round(h_mean, 3), 'H_std': round(h_std, 3),
                    'S_mean': round(s_mean, 3), 'S_std': round(s_std, 3),
                    'V_mean': round(v_mean, 3), 'V_std': round(v_std, 3),
                },
                'glcm': {
                    'contrast': round(contrast, 6), 'dissimilarity': round(dissimilarity, 6),
                    'homogeneity': round(homogeneity, 6), 'energy': round(energy, 6),
                    'correlation': round(correlation, 6), 'ASM': round(asm, 6),
                }
            },
            'reasoning': reasons,
            'processed_image': img_b64,
            'grayscale_image': gray_b64,
            'glcm_matrices': glcm_matrices
        })

    except Exception as e:
        import traceback
        return jsonify({'error': str(e), 'traceback': traceback.format_exc()}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)