import threading
import time

import av
import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image
from streamlit_webrtc import RTCConfiguration, WebRtcMode, webrtc_streamer
from transformers import pipeline

# ------------------------------------------------------------
# Streamlit configuration
# ------------------------------------------------------------
st.set_page_config(
    page_title="Real-Time Emotion Detector",
    page_icon="😊",
    layout="wide",
)

MODEL_NAME = "trpakov/vit-face-expression"
INFERENCE_EVERY_N_FRAMES = 3
MAX_FACES = 4
MIN_FACE_SIZE = 48

EMOTION_COLORS = {
    "angry": (60, 60, 230),
    "disgust": (80, 150, 80),
    "fear": (180, 80, 180),
    "happy": (40, 200, 80),
    "neutral": (180, 180, 180),
    "sad": (220, 130, 50),
    "surprise": (30, 190, 230),
}

EMOTION_NAMES = {
    "angry": "Marah",
    "disgust": "Jijik",
    "fear": "Takut",
    "happy": "Senang",
    "neutral": "Netral",
    "sad": "Sedih",
    "surprise": "Terkejut",
}


@st.cache_resource(show_spinner=False)
def load_models():
    """Load the pretrained facial-expression classifier and OpenCV face detector."""
    classifier = pipeline(
        task="image-classification",
        model=MODEL_NAME,
        device=-1,  # CPU
    )
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_detector = cv2.CascadeClassifier(cascade_path)
    if face_detector.empty():
        raise RuntimeError("OpenCV Haar Cascade face detector gagal dimuat.")
    return classifier, face_detector


def classify_face(classifier, face_bgr):
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(face_rgb)
    predictions = classifier(pil_image, top_k=1)
    if not predictions:
        return "neutral", 0.0
    result = predictions[0]
    return result["label"].lower(), float(result["score"])


def draw_label(frame, x, y, text, color):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.58
    thickness = 2
    (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)
    y1 = max(0, y - text_h - baseline - 10)
    cv2.rectangle(frame, (x, y1), (x + text_w + 12, y), color, -1)
    cv2.putText(
        frame,
        text,
        (x + 6, y - baseline - 5),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def make_video_callback(classifier, face_detector):
    state_lock = threading.Lock()
    state = {
        "frame_count": 0,
        "faces": [],
        "last_inference_time": 0.0,
        "fps": 0.0,
        "last_frame_time": time.time(),
    }
    inference_lock = threading.Lock()

    def video_frame_callback(frame: av.VideoFrame) -> av.VideoFrame:
        image = frame.to_ndarray(format="bgr24")
        # Keep processing reasonably light on CPU.
        height, width = image.shape[:2]
        if width > 800:
            new_height = int(height * (800 / width))
            image = cv2.resize(image, (800, new_height), interpolation=cv2.INTER_AREA)

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        with state_lock:
            state["frame_count"] += 1
            frame_count = state["frame_count"]

        if frame_count % INFERENCE_EVERY_N_FRAMES == 1:
            detected = face_detector.detectMultiScale(
                gray,
                scaleFactor=1.12,
                minNeighbors=5,
                minSize=(MIN_FACE_SIZE, MIN_FACE_SIZE),
                flags=cv2.CASCADE_SCALE_IMAGE,
            )
            detected = sorted(detected, key=lambda item: item[2] * item[3], reverse=True)[:MAX_FACES]
            current_faces = []

            # A lock prevents simultaneous calls to the model from competing threads.
            with inference_lock:
                for (x, y, w, h) in detected:
                    pad_x = int(w * 0.08)
                    pad_y = int(h * 0.08)
                    x1 = max(0, x - pad_x)
                    y1 = max(0, y - pad_y)
                    x2 = min(image.shape[1], x + w + pad_x)
                    y2 = min(image.shape[0], y + h + pad_y)
                    face_crop = image[y1:y2, x1:x2]
                    if face_crop.size == 0:
                        continue
                    try:
                        label, score = classify_face(classifier, face_crop)
                    except Exception:
                        label, score = "unknown", 0.0
                    current_faces.append({
                        "box": (int(x), int(y), int(w), int(h)),
                        "label": label,
                        "score": score,
                    })

            with state_lock:
                state["faces"] = current_faces
                state["last_inference_time"] = time.time()
        else:
            # Reuse the most recent predictions between inference frames.
            with state_lock:
                current_faces = list(state["faces"])

        for face in current_faces:
            x, y, w, h = face["box"]
            label = face["label"]
            score = face["score"]
            color = EMOTION_COLORS.get(label, (100, 100, 100))
            cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
            emotion_text = EMOTION_NAMES.get(label, label.title())
            draw_label(image, x, y, f"{emotion_text}  {score * 100:.1f}%", color)

        now = time.time()
        with state_lock:
            elapsed = now - state["last_frame_time"]
            if elapsed > 0:
                instantaneous_fps = 1.0 / elapsed
                state["fps"] = 0.85 * state["fps"] + 0.15 * instantaneous_fps if state["fps"] else instantaneous_fps
            state["last_frame_time"] = now
            fps = state["fps"]
            face_count = len(state["faces"])

        cv2.rectangle(image, (10, 10), (205, 43), (25, 25, 25), -1)
        cv2.putText(image, f"Faces: {face_count} | FPS: {fps:.1f}", (18, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return av.VideoFrame.from_ndarray(image, format="bgr24")

    return video_frame_callback


st.title("😊 Real-Time Emotion Detector")
st.write(
    "Deteksi ekspresi wajah secara langsung menggunakan webcam dan model AI pretrained. "
    "Aplikasi ini mengenali ekspresi visual, bukan memastikan kondisi emosi seseorang."
)

with st.expander("Tentang model dan kategori", expanded=False):
    st.markdown(
        "**Model:** `trpakov/vit-face-expression` (Vision Transformer, pretrained pada FER2013).  \n"
        "**Kategori:** Angry, Disgust, Fear, Happy, Sad, Surprise, dan Neutral.  \n"
        "Model memiliki akurasi uji sekitar 71% pada dataset FER2013; hasil di kondisi nyata dapat berbeda."
    )
    st.caption("Prediksi ekspresi wajah dapat keliru karena pencahayaan, pose, kamera, dan variasi individu. Jangan gunakan sebagai dasar penilaian psikologis atau keputusan penting.")

st.info("Izinkan akses kamera pada browser. Untuk kamera HP, buka aplikasi melalui alamat HTTPS yang dapat diakses dari HP.")

try:
    with st.spinner("Memuat model AI (pertama kali dapat memerlukan waktu beberapa menit)..."):
        classifier, face_detector = load_models()

    callback = make_video_callback(classifier, face_detector)
    webrtc_streamer(
        key="emotion-detector",
        mode=WebRtcMode.SENDRECV,
        video_frame_callback=callback,
        rtc_configuration=RTCConfiguration(
            {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
        ),
        media_stream_constraints={"video": {"facingMode": "user"}, "audio": False},
        async_processing=True,
    )
except Exception as exc:
    st.error(f"Gagal menjalankan aplikasi: {exc}")
    st.markdown(
        "Periksa koneksi internet saat pertama kali menjalankan aplikasi (untuk mengunduh model), "
        "lalu pastikan seluruh dependensi pada `requirements.txt` sudah terpasang."
    )

st.divider()
st.caption("Demo edukasi Computer Vision • Face detection: OpenCV Haar Cascade • Expression classification: ViT / FER2013")
