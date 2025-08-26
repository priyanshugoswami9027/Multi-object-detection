import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile
from src.detect_and_track_advanced import detect_objects

# Streamlit Page Settings
st.set_page_config(page_title="🔥 Real-Time Multi-Object Detection", page_icon="🚀", layout="wide")

st.markdown("<h1 style='text-align: center; color: #FF4B4B;'>🚀 Real-Time Multi-Object Detection WebApp 🔥</h1>", unsafe_allow_html=True)
st.sidebar.image("static/logo.png", use_column_width=True)
st.sidebar.title("Settings ⚙️")

option = st.sidebar.selectbox(
    'Select Input Mode:',
    ('Use Webcam', 'Upload Image', 'Upload Video')
)

confidence = st.sidebar.slider("Detection Confidence Threshold", 0.3, 1.0, 0.5)

# Webcam Detection
if option == 'Use Webcam':
    st.info('Webcam live detection started...')
    run = st.checkbox('Start Webcam')
    FRAME_WINDOW = st.image([])

    cap = cv2.VideoCapture(0)

    while run:
        ret, frame = cap.read()
        if not ret:
            st.error("Failed to capture image")
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result_frame, count = detect_objects(frame)
        FRAME_WINDOW.image(result_frame)
        st.sidebar.write(f"🎯 Objects Detected: {count}")

    cap.release()

# Image Upload Detection
elif option == 'Upload Image':
    uploaded_file = st.sidebar.file_uploader("Choose an image...", type=['jpg', 'jpeg', 'png'])
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption='Uploaded Image', use_column_width=True)
        frame = np.array(image)
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        result_frame, count = detect_objects(frame)

        st.image(result_frame, caption=f"Detected {count} Objects", use_column_width=True)
        st.success(f"🎯 Total Objects Detected: {count}")

# Video Upload Detection
elif option == 'Upload Video':
    uploaded_video = st.sidebar.file_uploader("Upload a video...", type=['mp4', 'avi', 'mov'])
    if uploaded_video is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_video.read())

        cap = cv2.VideoCapture(tfile.name)
        stframe = st.empty()

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        progress_bar = st.progress(0)

        current_frame = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result_frame, count = detect_objects(frame)
            stframe.image(result_frame, channels="RGB")

            current_frame += 1
            progress_bar.progress(min(current_frame/total_frames, 1.0))

        cap.release()
        st.success("🎥 Video Processing Complete!")
