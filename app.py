import streamlit as st
import numpy as np
import librosa
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import plotly.express as px

# -------------------------------
# Load trained model
# -------------------------------
MODEL_PATH = "models/voice_emotion_model.h5"
model = load_model(MODEL_PATH)

# Emotion labels with emojis
emotion_labels = ['neutral','calm','happy','sad','angry','fearful','disgust','surprised']
emotion_emojis = ['😐','😌','😄','😢','😠','😨','🤢','😲']

MAX_LEN = 173  # Same as training
N_MFCC = 40    # Number of MFCCs per frame

# -------------------------------
# Feature extraction (exact 80 features)
# -------------------------------
def extract_features(audio, sr, max_len=MAX_LEN):
    """
    Extract MFCC + Delta MFCC features to match training (80 features per timestep)
    """
    # MFCCs
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC).T  # (timesteps, 40)
    # Delta MFCCs
    delta_mfccs = librosa.feature.delta(mfccs.T).T                     # (timesteps, 40)
    # Concatenate to get 80 features
    features = np.concatenate([mfccs, delta_mfccs], axis=1)          # (timesteps, 80)
    
    # Pad/truncate to max_len
    features_padded = pad_sequences([features], maxlen=max_len, dtype='float32', padding='post', truncating='post')
    return features_padded[0]

# -------------------------------
# Predict emotion
# -------------------------------
def predict_emotion(file_path):
    audio, sr = librosa.load(file_path, sr=None)
    features = extract_features(audio, sr)
    # LSTM expects shape (1, timesteps, features)
    features = np.expand_dims(features, axis=0)  # shape: (1, 173, 80)
    pred = model.predict(features, verbose=0)[0]
    predicted_index = np.argmax(pred)
    return emotion_labels[predicted_index], emotion_emojis[predicted_index], pred

# -------------------------------
# Streamlit app layout
# -------------------------------
st.set_page_config(page_title="🎤 Voice Emotion Recognition", layout="wide")
st.title("🎤 Voice Emotion Recognition")
st.markdown("Upload a `.wav` file and see the predicted emotion with emojis!")

uploaded_file = st.file_uploader("Choose a WAV file", type="wav")

if uploaded_file is not None:
    with open("temp.wav", "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    st.audio("temp.wav")
    st.markdown("---")
    
    with st.spinner("Analyzing emotion..."):
        emotion, emoji, probs = predict_emotion("temp.wav")
    
    # Display predicted emotion
    st.markdown(f"## Predicted Emotion: {emoji} **{emotion.upper()}**")
    
    # Probability bar chart
    fig = px.bar(
        x=[f"{e} {emo}" for e, emo in zip(emotion_labels, emotion_emojis)],
        y=probs,
        text=np.round(probs, 2),
        labels={"x":"Emotion","y":"Probability"},
        color=probs,
        color_continuous_scale="Viridis"
    )
    fig.update_layout(title_text="Emotion Probabilities", title_x=0.5)
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    st.markdown("**Instructions:** Upload a clear `.wav` file (~1-5 sec). The model uses the same 80 features as training for accurate predictions.")
