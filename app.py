import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np

# Judul aplikasi
st.title("Deteksi Kemasan Minuman (YOLOv8)")
st.write("Upload gambar untuk mendeteksi objek")

# Load model
@st.cache_resource
def load_model():
    return YOLO("best.pt")

model = load_model()

# Upload gambar
uploaded_file = st.file_uploader("Upload gambar", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Gambar Asli", use_container_width=True)

    if st.button("Mulai Deteksi"):
        with st.spinner("Sedang memproses..."):
            img_array = np.array(image)

            results = model(img_array, conf=0.1)

            result_img = results[0].plot()

            st.image(result_img, caption="Hasil Deteksi", use_container_width=True)
            st.success("Deteksi selesai!")