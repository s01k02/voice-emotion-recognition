import os
import numpy as np
import librosa
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tqdm import tqdm

# -------------------------------
# 📂 Dataset path
# -------------------------------
DATA_PATH = "C:/Users/sumit_zhvqwxt/OneDrive/Desktop/DATA"

# -------------------------------
# 🎭 Emotion mapping (RAVDESS)
# -------------------------------
emotion_map = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised'
}

# -------------------------------
# 🎵 Audio augmentation
# -------------------------------
def augment_audio(audio, sr):
    # 1️⃣ Small random time shift
    shift = np.random.randint(sr // 20)
    audio = np.roll(audio, shift)

    # 2️⃣ Small random noise
    noise = np.random.randn(len(audio))
    audio = audio + 0.0015 * noise

    # 3️⃣ Small pitch shift
    n_steps = np.random.uniform(-1, 1)
    audio = librosa.effects.pitch_shift(y=audio, sr=sr, n_steps=n_steps)
    return audio

# -------------------------------
# 🎵 Feature extraction (MFCC + Chroma + Contrast + Tonnetz)
# -------------------------------
def extract_features(file_path, n_mfcc=40, max_len=173, augment=False):
    audio, sr = librosa.load(file_path, res_type='kaiser_fast')
    if augment:
        audio = augment_audio(audio, sr)

    # MFCC
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    mfccs = mfccs.T  # shape: (timesteps, n_mfcc)

    # Chroma
    chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
    chroma = chroma.T

    # Spectral contrast
    contrast = librosa.feature.spectral_contrast(y=audio, sr=sr)
    contrast = contrast.T

    # Tonnetz
    tonnetz = librosa.feature.tonnetz(y=librosa.effects.harmonic(audio), sr=sr)
    tonnetz = tonnetz.T

    # Concatenate all features
    features = np.concatenate([mfccs, chroma, contrast, tonnetz], axis=1)

    # Pad/truncate to max_len
    features_padded = pad_sequences([features], maxlen=max_len, dtype='float32', padding='post', truncating='post')
    return features_padded[0]

# -------------------------------
# 🧩 Load dataset
# -------------------------------
features, labels = [], []

print("🎧 Extracting features with optimized augmentation...")
for dirpath, dirnames, filenames in os.walk(DATA_PATH):
    for file in tqdm(filenames):
        if file.endswith(".wav"):
            try:
                emotion = emotion_map[file.split("-")[2]]
                file_path = os.path.join(dirpath, file)
                mfccs = extract_features(file_path, augment=True)
                features.append(mfccs)
                labels.append(emotion)
            except Exception as e:
                print(f"Skipping {file}: {e}")
                continue

# -------------------------------
# 🧮 Convert to arrays
# -------------------------------
X = np.array(features)
y = np.array(labels)

# -------------------------------
# 🎯 Encode labels
# -------------------------------
le = LabelEncoder()
y = to_categorical(le.fit_transform(y))

# -------------------------------
# ✂️ Train-test split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -------------------------------
# ✅ CNN-LSTM model (simpler)
# -------------------------------
model = Sequential([
    Conv1D(32, kernel_size=5, activation='relu', input_shape=(X_train.shape[1], X_train.shape[2])),
    MaxPooling1D(pool_size=2),
    BatchNormalization(),

    Conv1D(64, kernel_size=5, activation='relu'),
    MaxPooling1D(pool_size=2),
    BatchNormalization(),

    LSTM(128),
    Dropout(0.3),

    Dense(64, activation='relu'),
    Dropout(0.3),

    Dense(y.shape[1], activation='softmax')
])

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
model.summary()

# -------------------------------
# 🚀 Train
# -------------------------------
from tensorflow.keras.callbacks import EarlyStopping
early_stop = EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True)

history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=60,
    batch_size=32,
    callbacks=[early_stop]
)

# -------------------------------
# 💾 Save trained model
# -------------------------------
os.makedirs("models", exist_ok=True)
model.save("models/voice_emotion_cnn_lstm_opt.h5")
print("✅ Optimized CNN-LSTM trained and saved!")
