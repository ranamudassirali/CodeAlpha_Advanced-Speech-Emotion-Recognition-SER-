import librosa
import numpy as np
import tensorflow as tf

# 1. Model Load karein
model = tf.keras.models.load_model("ser_model.h5")

# 2. Emotions List (RAVDESS standard order)
# Note: LabelEncoder ne inhein alphabetical order ya numerical order mein set kiya hota hai
emotions = ['Neutral', 'Calm', 'Happy', 'Sad', 'Angry', 'Fearful', 'Disgust', 'Surprised']

def predict_emotion(file_path):
    # Feature extraction
    audio, sr = librosa.load(file_path, res_type='kaiser_fast')
    mfccs = np.mean(librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40).T, axis=0)
    
    # Shape ko model ke mutabiq set karna (1, 40, 1)
    x = np.expand_dims(mfccs, axis=(0, 2))
    
    # Prediction
    predictions = model.predict(x)
    index = np.argmax(predictions)
    return emotions[index]

# 3. Test karein (Apne dataset se kisi bhi file ka path dein)
test_file = "D:/My Project/Speech Emotion Recognition (SER)/RAVDESS/Actor_01/03-01-05-01-01-01-01.wav"
result = predict_emotion(test_file)
print(f"\nPredicted Emotion: {result}")