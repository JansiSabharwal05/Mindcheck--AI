# ============================================================
# MINDCHECK — FINAL MULTIMODAL (CHAT + VOICE)
# ============================================================

import os
import numpy as np
import librosa
import joblib
import gradio as gr
import speech_recognition as sr_rec

from transformers import pipeline
from chat_engine import chat_step, init_chat_state

# ============================================================
# 1) LOAD MODELS
# ============================================================

print("⏳ Loading models...")

BASE_DIR = os.path.dirname(__file__)

AUDIO_MODEL_PATH = os.path.join(BASE_DIR, "../data/audio_processed/audio_model.pkl")
LABEL_ENCODER_PATH = os.path.join(BASE_DIR, "../data/audio_processed/label_encoder.pkl")

audio_model = joblib.load(AUDIO_MODEL_PATH)
label_encoder = joblib.load(LABEL_ENCODER_PATH)

emotion_model = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base"
)

print("✅ Models loaded")

# ============================================================
# 2) AUDIO FUNCTIONS
# ============================================================

def extract_features(signal, sr):
    mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=13)
    return np.mean(mfcc.T, axis=0)

def transcribe_audio(audio_path):
    recognizer = sr_rec.Recognizer()
    with sr_rec.AudioFile(audio_path) as source:
        audio_data = recognizer.record(source)

    try:
        return recognizer.recognize_google(audio_data)
    except:
        return ""

def analyze_audio_emotion(audio_path):
    signal, sr = librosa.load(audio_path, duration=2.5, offset=0.6)
    features = extract_features(signal, sr).reshape(1, -1)
    pred = audio_model.predict(features)
    return label_encoder.inverse_transform(pred)[0]

# ============================================================
# 3) SMART EMOTION FIX (IMPORTANT)
# ============================================================

def combine_emotion(audio_emotion, text):
    if not text:
        return audio_emotion

    text_emotion = emotion_model(text)[0]["label"]

    # prioritize meaning over tone
    if text_emotion in ["sadness", "anger", "fear"]:
        return text_emotion

    return audio_emotion

# ============================================================
# 4) CHAT FUNCTIONS
# ============================================================

def text_chat(state, history, user_msg):
    state, history, _ = chat_step(state, history, user_msg)
    return state, history, ""

def voice_to_chat(state, history, audio_path):
    if audio_path is None:
        return state, history

    try:
        text = transcribe_audio(audio_path)

        if not text:
            history.append({
                "role": "assistant",
                "content": "I couldn’t understand the audio clearly. Try again."
            })
            return state, history

        audio_emotion = analyze_audio_emotion(audio_path)
        final_emotion = combine_emotion(audio_emotion, text)

        enriched_text = f"{text} (emotion: {final_emotion})"

        state, history, _ = chat_step(state, history, enriched_text)

        return state, history

    except Exception as e:
        history.append({
            "role": "assistant",
            "content": f"Audio error: {str(e)}"
        })
        return state, history

# ============================================================
# 5) UI
# ============================================================

with gr.Blocks(title="MindCheck — AI Assistant") as demo:

    gr.Markdown("## 🧠 MindCheck — Talk or Speak")

    init_s, init_m = init_chat_state()

    state_var = gr.State(init_s)

    chat = gr.Chatbot(value=init_m, height=500, type="messages")

    with gr.Row():
        text_input = gr.Textbox(placeholder="Type your thoughts...", scale=4)
        send_btn = gr.Button("Send", scale=1)

    audio_input = gr.Audio(
        sources=["microphone"],
        type="filepath",
        label="🎤 Speak"
    )

    voice_btn = gr.Button("Send Voice")

    # TEXT
    send_btn.click(
        text_chat,
        [state_var, chat, text_input],
        [state_var, chat, text_input]
    )

    text_input.submit(
        text_chat,
        [state_var, chat, text_input],
        [state_var, chat, text_input]
    )

    # VOICE
    voice_btn.click(
        voice_to_chat,
        [state_var, chat, audio_input],
        [state_var, chat]
    )

# ============================================================
# 6) RUN
# ============================================================

if __name__ == "__main__":
    demo.queue()
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)