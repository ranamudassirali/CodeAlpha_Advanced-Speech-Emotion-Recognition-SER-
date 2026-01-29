import os
import librosa
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv1D, Flatten, Dropout, MaxPooling1D, LSTM, Reshape, Input
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# 1. DATA AUGMENTATION FUNCTIONS
def augment(data, sr):
    # Noise injection
    noise = np.random.randn(len(data))
    data_noise = data + 0.005 * noise
    # Pitch shifting
    data_pitch = librosa.effects.pitch_shift(data, sr=sr, n_steps=2)
    return [data, data_noise, data_pitch]

# 2. FEATURE EXTRACTION WITH AUGMENTATION
def load_advanced_data(data_path):
    X, y = [], []
    for actor in os.listdir(data_path):
        path = os.path.join(data_path, actor)
        if not os.path.isdir(path): continue
        
        for file in os.listdir(path):
            # SIRF .wav files ko process karein aur check karein ke name format sahi hai
            if file.endswith(".wav") and len(file.split('-')) >= 3:
                try:
                    emotion = int(file.split('-')[2])
                    audio, sr = librosa.load(os.path.join(path, file), res_type='kaiser_fast')
                    
                    # Original aur Augmented data
                    for versions in augment(audio, sr):
                        mfccs = np.mean(librosa.feature.mfcc(y=versions, sr=sr, n_mfcc=40).T, axis=0)
                        X.append(mfccs)
                        y.append(emotion)
                except Exception as e:
                    print(f"Skipping file {file} due to error: {e}")
            else:
                # System ya hidden files ko ignore karne ke liye
                continue
    return np.array(X), np.array(y)

# 3. ADVANCED HYBRID CNN-LSTM MODEL
def build_hybrid_model(input_shape, num_classes):
    model = Sequential([
        # Modern Keras mein Input layer pehle dena behtar hai
        Input(shape=(input_shape, 1)),
        
        # CNN Part: Features extract karne ke liye
        Conv1D(128, 5, activation='relu', padding='same'),
        MaxPooling1D(pool_size=5),
        Dropout(0.3),
        
        # Reshape Part: CNN (None, 8, 128) ko LSTM ke liye prepare karna
        # 8 * 128 = 1024 total units. Isay (8, 128) mein rakhein.
        Reshape((8, 128)), 
        
        # RNN Part: Time-based patterns ke liye
        LSTM(64),
        
        # Classification Part
        Dense(64, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

# Setup paths and run
DATA_PATH = "D:/My Project/Speech Emotion Recognition (SER)/RAVDESS"
X, y = load_advanced_data(DATA_PATH)
X = np.expand_dims(X, axis=2)
lb = LabelEncoder()
y = lb.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = build_hybrid_model(40, len(np.unique(y)))
model.fit(X_train, y_train, epochs=70, batch_size=32, validation_data=(X_test, y_test))
model.save("advanced_ser_model.h5")