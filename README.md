# 🎙️ Advanced Speech Emotion Recognition (SER) 

This project is part of the **CodeAlpha Internship (Task 2)**. It utilizes Deep Learning and Signal Processing to identify human emotions from speech audio files and live microphone input.

## 🚀 Key Features
- **Hybrid Architecture:** Combines 1D-CNN (for spatial feature extraction) and LSTM (for temporal sequence modeling).
- **Advanced Pre-processing:** Extracts 40 Mel-Frequency Cepstral Coefficients (MFCCs) to mimic human auditory perception.
- **Robust Training:** Implemented Data Augmentation (Noise Injection & Pitch Shifting) to increase model accuracy and handle real-world noise.
- **Dataset:** Trained on the **RAVDESS** (The Ryerson Audio-Visual Database of Emotional Speech and Song).

## 🧠 Model Architecture
The model uses a sequential flow:
1. **Input Layer:** Receives 40x1 MFCC vectors.
2. **Conv1D Layer:** Captures local patterns like pitch and intensity variations.
3. **MaxPooling:** Reduces dimensionality while preserving critical features.
4. **LSTM Layer:** Learns the temporal dependencies (the "tone" over time) of the speech. 
5. **Dense Layers:** Final classification into 8 emotional categories.

## 📁 Dataset Categories
The model classifies audio into:
- Neutral, Calm, Happy, Sad, Angry, Fearful, Disgust, Surprised.

## 🛠️ Tech Stack
- **Python** (Core Language)
- **TensorFlow/Keras** (Deep Learning)
- **Librosa** (Audio Processing)
- **Scikit-learn** (Data Splitting & Encoding)

## 🔧 Installation & Usage
1. Clone the repository:
   ```bash
   git clone [https://github.com/your-username/Speech-Emotion-Recognition.git](https://github.com/your-username/Speech-Emotion-Recognition.git)