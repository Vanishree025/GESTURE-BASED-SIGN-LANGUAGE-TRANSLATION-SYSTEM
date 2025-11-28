import streamlit as st
import numpy as np
import cv2
from cvzone.HandTrackingModule import HandDetector
from keras.models import load_model
import pyttsx3
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
import tempfile
import base64
import os
import time
from collections import deque, Counter

# -----------------------------
# TEXT-TO-SPEECH ENGINE
# -----------------------------
engine = pyttsx3.init()
engine.setProperty('rate', 150)

# -----------------------------
# SMOOTHER CLASS
# -----------------------------
class Smoother:
    def __init__(self, smooth_window=8):
        self.recent = deque(maxlen=smooth_window)
        self.sentence = ""

    def update(self, label):
        self.recent.append(label)
        most_common = Counter(self.recent).most_common(1)[0][0]

        if most_common == "Space":
            self.sentence += " "
        elif most_common == "Backspace":
            self.sentence = self.sentence[:-1]
        else:
            self.sentence += most_common

        return self.sentence

# -----------------------------
# LOAD MODEL
# -----------------------------
model = load_model("cnn8grps_rad1_model.h5")
detector = HandDetector(maxHands=1)
smoother = Smoother()

st.set_page_config(page_title="Sign Language Interface", layout="wide")

# DARK MODE
dark_css = """
<style>
body {
    background-color: #0D1117;
    color: white;
}
</style>
"""
st.markdown(dark_css, unsafe_allow_html=True)

st.title("🤟 Sign Language to Text + Speech Interface")

col1, col2 = st.columns(2)

FRAME_WINDOW = col1.image([])
SKELETON_WINDOW = col2.image([])

run_button = st.checkbox("Start Camera")
clear_button = st.button("Clear Sentence")
tts_button = st.button("Speak Sentence")
save_pdf_button = st.button("Save as PDF")

sentence_box = st.empty()

if clear_button:
    smoother.sentence = ""

cap = cv2.VideoCapture(0)

while run_button:
    success, frame = cap.read()
    if not success:
        st.write("Camera not accessible")
        break

    frame = cv2.flip(frame, 1)

    hands = detector.findHands(frame, draw=False)
    skeleton_img = np.ones((400,400,3), dtype=np.uint8)*255

    if hands:
        hand = hands[0]
        lmList = hand["lmList"]
        bbox = hand["bbox"]
        x, y, w, h = bbox

        # Draw skeleton
        for i in range(21):
            cv2.circle(skeleton_img, (lmList[i][0], lmList[i][1]), 3, (0,0,255), -1)

        # Prepare model input
        img = cv2.resize(skeleton_img, (400,400))
        img = img.reshape(1,400,400,3)
        prediction = model.predict(img)
        idx = int(np.argmax(prediction))

        # Convert to rough letter (you can replace with your mapping)
        alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        if idx < len(alphabet):
            predicted_letter = alphabet[idx]
        else:
            predicted_letter = "?"

        sentence = smoother.update(predicted_letter)
        sentence_box.markdown(f"### Sentence: **{sentence}**")

    FRAME_WINDOW.image(frame, channels="BGR")
    SKELETON_WINDOW.image(skeleton_img, channels="BGR")

    if tts_button:
        engine.say(smoother.sentence)
        engine.runAndWait()

    if save_pdf_button:
        pdf_path = "output.pdf"
        c = canvas.Canvas(pdf_path, pagesize=letter)
        c.setFont("Helvetica", 14)
        c.drawString(100, 750, "Recognized Sentence:")
        c.drawString(100, 720, smoother.sentence)
        c.save()

        with open(pdf_path, "rb") as f:
            pdf_bytes = f.read()
        b64 = base64.b64encode(pdf_bytes).decode()
        href = f'<a href="data:application/pdf;base64,{b64}" download="sentence.pdf">📄 Download PDF</a>'
        st.markdown(href, unsafe_allow_html=True)

cap.release()
