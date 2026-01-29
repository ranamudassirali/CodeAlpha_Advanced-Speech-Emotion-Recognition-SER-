import customtkinter as ctk
import pyaudio
import numpy as np
import librosa
import tensorflow as tf
import threading

# 1. Model Load karein
model = tf.keras.models.load_model("advanced_ser_model.h5")
emotions = ['Neutral', 'Calm', 'Happy', 'Sad', 'Angry', 'Fearful', 'Disgust', 'Surprised']

class EmotionApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("CodeAlpha: Advanced Emotion AI")
        self.geometry("500x400")
        ctk.set_appearance_mode("dark")

        # UI Elements
        self.label = ctk.CTkLabel(self, text="Real-time Speech Emotion Recognition", font=("Arial", 20, "bold"))
        self.label.pack(pady=30)
        
        self.status_label = ctk.CTkLabel(self, text="Ready to Analyze...", font=("Arial", 16))
        self.status_label.pack(pady=10)

        self.result_box = ctk.CTkFrame(self, width=300, height=100, corner_radius=10)
        self.result_box.pack(pady=20)
        
        self.emotion_text = ctk.CTkLabel(self.result_box, text="---", font=("Arial", 32, "bold"), text_color="#3498db")
        self.emotion_text.pack(expand=True, pady=20)

        self.btn = ctk.CTkButton(self, text="Start Recording (3s)", command=self.start_thread, fg_color="#2ecc71", hover_color="#27ae60")
        self.btn.pack(pady=20)

    def start_thread(self):
        threading.Thread(target=self.record_and_predict, daemon=True).start()

    def record_and_predict(self):
        self.btn.configure(state="disabled", text="Listening...")
        self.emotion_text.configure(text="...", text_color="#f1c40f")
        
        # Audio Parameters
        CHUNK, RATE, SECONDS = 1024, 22050, 3
        p = pyaudio.PyAudio()
        stream = p.open(format=pyaudio.paInt16, channels=1, rate=RATE, input=True, frames_per_buffer=CHUNK)
        
        frames = []
        for _ in range(0, int(RATE / CHUNK * SECONDS)):
            frames.append(np.frombuffer(stream.read(CHUNK), dtype=np.int16))

        # Cleanup
        stream.stop_stream()
        stream.close()
        p.terminate()

        # Processing
        audio_data = np.hstack(frames).astype(np.float32) / 32768.0 # Normalize
        mfccs = np.mean(librosa.feature.mfcc(y=audio_data, sr=RATE, n_mfcc=40).T, axis=0)
        x = np.expand_dims(mfccs, axis=(0, 2))
        
        # Prediction
        pred = model.predict(x)
        idx = np.argmax(pred)
        res = emotions[idx]

        # Update UI
        self.emotion_text.configure(text=res, text_color="#e74c3c" if res == "Angry" else "#3498db")
        self.btn.configure(state="normal", text="Start Recording (3s)")

if __name__ == "__main__":
    app = EmotionApp()
    app.mainloop()