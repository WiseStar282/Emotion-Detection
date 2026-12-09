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
        cv2.putText(image, f"Wajah: {face_count} | FPS: {fps:.1f}", (18, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return av.VideoFrame.from_ndarray(image, format="bgr24")

    return video_frame_callback


st.title("😊 Deteksi Ekspresi Wajah Real-Time")
st.write(
    "Deteksi ekspresi wajah secara langsung menggunakan kamera dan model AI siap pakai. "
    "Aplikasi ini memperkirakan ekspresi yang terlihat, bukan memastikan perasaan seseorang."
)

with st.expander("Tentang model dan kategori", expanded=False):
    st.markdown(
        "**Model:** `trpakov/vit-face-expression` (Vision Transformer, pretrained pada FER2013).  \n"
        "**Kategori ekspresi:** Marah, Jijik, Takut, Bahagia, Sedih, Terkejut, dan Netral.  \n"
        "Label ditampilkan dalam Bahasa Indonesia. Hasil prediksi di kondisi nyata dapat berbeda dari hasil pengujian dataset."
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
        "Pastikan koneksi internet tersedia saat pertama kali menjalankan aplikasi untuk mengunduh model. "
        "Jika pesan error menyebut `CascadeClassifier`, ikuti langkah perbaikan OpenCV di bawah ini."
    )

st.divider()
st.caption("Demo edukasi Computer Vision • Deteksi wajah: OpenCV Haar Cascade • Klasifikasi ekspresi: ViT / FER2013")
