import numpy as np
import librosa
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -------------------------------
# 📂 Load trained model
# -------------------------------
MODEL_PATH = "models/voice_emotion_cnn_lstm_opt.h5"
model = load_model(MODEL_PATH)

# -------------------------------
# 🎭 Emotion labels
# -------------------------------
emotion_labels = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']

# -------------------------------
# 🎵 Feature extraction for one chunk
# -------------------------------
def extract_features_chunk(audio, sr, n_mfcc=40, max_len=173):
    # MFCC
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc).T
    # Chroma
    chroma = librosa.feature.chroma_stft(y=audio, sr=sr).T
    # Spectral contrast
    contrast = librosa.feature.spectral_contrast(y=audio, sr=sr).T
    # Tonnetz
    tonnetz = librosa.feature.tonnetz(y=librosa.effects.harmonic(audio), sr=sr).T
    # Concatenate features
    features = np.concatenate([mfccs, chroma, contrast, tonnetz], axis=1)
    # Pad to max_len
    features_padded = pad_sequences([features], maxlen=max_len, dtype='float32', padding='post', truncating='post')
    return features_padded[0]

# -------------------------------
# 🎯 Predict function with chunking
# -------------------------------
def predict_emotion(file_path, chunk_duration=1.0, hop_duration=0.5):
    audio, sr = librosa.load(file_path, sr=None)
    chunk_length = int(chunk_duration * sr)
    hop_length = int(hop_duration * sr)
    
    predictions = []
    
    # Split audio into overlapping chunks
    for start in range(0, len(audio) - chunk_length + 1, hop_length):
        chunk = audio[start:start+chunk_length]
        features = extract_features_chunk(chunk, sr)
        features = np.expand_dims(features, axis=0)  # shape: (1, max_len, feature_dim)
        pred = model.predict(features, verbose=0)
        predictions.append(pred[0])
    
    # Average predictions across chunks
    avg_pred = np.mean(predictions, axis=0)
    predicted_index = np.argmax(avg_pred)
    predicted_emotion = emotion_labels[predicted_index]
    
    print(f"Predicted Emotion: {predicted_emotion}")
    return predicted_emotion

# -------------------------------
# 📝 Test example
# -------------------------------
if __name__ == "__main__":
    test_file = r"C:\Users\sumit_zhvqwxt\OneDrive\Desktop\DATA\Actor_05\03-01-03-01-01-01-05.wav"
    predict_emotion(test_file)
