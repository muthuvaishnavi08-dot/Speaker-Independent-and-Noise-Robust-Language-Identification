import os
import tempfile
import numpy as np
import pandas as pd
import streamlit as st
import noisereduce as nr
from pydub import AudioSegment, effects
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio

st.set_page_config(page_title="Audio Language Detector", page_icon="🎙️")

LANG_NAMES = {
    "en": "English", "hi": "Hindi", "kn": "Kannada", "ta": "Tamil",
    "te": "Telugu", "ml": "Malayalam", "mr": "Marathi", "bn": "Bengali",
    "gu": "Gujarati", "pa": "Punjabi", "ur": "Urdu", "es": "Spanish",
    "fr": "French", "de": "German", "ja": "Japanese", "zh": "Chinese",
    "ko": "Korean", "ar": "Arabic", "ru": "Russian", "pt": "Portuguese",
    "it": "Italian",
}

@st.cache_resource
def load_model():
    # "base" is fast; use "small" for better accuracy on Indian languages
    return WhisperModel("base", compute_type="int8")

def preprocess_audio(uploaded_file, reduce_noise):
    """Convert to 16 kHz mono, normalize volume, optionally reduce noise."""
    ext = os.path.splitext(uploaded_file.name)[1] or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as f:
        f.write(uploaded_file.getvalue())
        raw_path = f.name

    audio = AudioSegment.from_file(raw_path)
    audio = audio.set_frame_rate(16000).set_channels(1)
    audio = effects.normalize(audio)

    if reduce_noise:
        samples = np.array(audio.get_array_of_samples()).astype(np.float32)
        cleaned = nr.reduce_noise(y=samples, sr=16000)
        audio = audio._spawn(cleaned.astype(np.int16).tobytes())

    clean_path = raw_path + "_clean.wav"
    audio.export(clean_path, format="wav")
    os.remove(raw_path)
    return clean_path

def detect_language(clean_path):
    """Run Whisper's language identification on the cleaned audio."""
    model = load_model()
    wave = decode_audio(clean_path, sampling_rate=16000)
    lang, prob, all_probs = model.detect_language(wave)
    top5 = sorted(all_probs, key=lambda x: x[1], reverse=True)[:5]
    return lang, prob, top5

def main():
    st.title("🎙️ Audio Language Detector")
    reduce_noise = st.sidebar.checkbox("Reduce background noise", value=False)

    audio_file = st.file_uploader(
        "Upload an audio file", type=["mp3", "wav", "m4a", "ogg", "flac"]
    )
    if not audio_file:
        st.info("Upload an audio file to detect its language.")
        return

    st.audio(audio_file)

    if st.button("Detect language", type="primary"):
        try:
            with st.spinner("Step 1/2: Preprocessing audio..."):
                clean_path = preprocess_audio(audio_file, reduce_noise)
            with st.spinner("Step 2/2: Detecting language..."):
                lang, prob, top5 = detect_language(clean_path)
            os.remove(clean_path)

            name = LANG_NAMES.get(lang, lang)
            st.success(f"Detected language: **{name}** ({lang})")
            st.metric("Confidence", f"{prob * 100:.1f}%")

            df = pd.DataFrame(
                {"Language": [LANG_NAMES.get(l, l) for l, _ in top5],
                 "Probability": [p for _, p in top5]}
            ).set_index("Language")
            st.bar_chart(df)
        except Exception as e:
            st.error(f"Something went wrong: {e}")

main()