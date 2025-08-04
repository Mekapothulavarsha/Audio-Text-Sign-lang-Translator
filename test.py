import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
import speech_recognition as sr
from googletrans import Translator
from PIL import Image
import platform
import subprocess
import tempfile

# Load the trained sign language model
model = load_model("sign_language_model.h5")

# Configurations
img_size = (64, 64)
sequence_length = 5
base_dir = "Final"  # Folder with subfolders for each class

# Allowed labels
label_dict = {
    'angry': 0, 'bye': 1, 'crying': 2, 'dance': 3, 'Deciding': 4,
      'driving': 5, 'eating': 6, 'happy': 7, 'hii': 8, 'jumping': 9,
     'laughing': 10, 'learning': 11, 'Planning': 12, 'playing': 13,
     'please': 14, 'remembering': 15, 'running': 16, 'sad': 17, 'singing': 18,
     'solving problems': 19, 'sorry': 20, 'stressed': 21, 'thinking': 22, 'walking': 23, 'welcome': 24
}
inv_label_dict = {v: k for k, v in label_dict.items()}

# Preprocess image sequence
def preprocess_images(image_paths):
    images = []
    for path in image_paths:
        image = cv2.imread(path)
        if image is None:
            print(f"Warning: Could not read image at {path}")
            continue
        image = cv2.resize(image, img_size)
        image = img_to_array(image) / 255.0
        images.append(image)
    return np.expand_dims(np.array(images), axis=0)

# Get images for prediction
def get_sign_images(text):
    folder_path = os.path.join(base_dir, text.lower())
    if not os.path.exists(folder_path):
        print("Folder does not exist.")
        return None

    images = [os.path.join(folder_path, f)
              for f in sorted(os.listdir(folder_path))
              if f.lower().endswith((".jpg", "jpeg", ".png"))]

    if len(images) == 0:
        print(" No images found.")
        return None

    # Pad if fewer than required
    while len(images) < sequence_length:
        images.append(images[-1])

    return images[:sequence_length]

# Predict and animate
def text_to_sign(text):
    if text.lower() not in label_dict:
        print(" Invalid input. Only valid predefined words are allowed.")
        return

    image_paths = get_sign_images(text)
    if image_paths and len(image_paths) >= sequence_length:
        images = preprocess_images(image_paths)
        prediction = model.predict(images)
        predicted_label = np.argmax(prediction)
        predicted_char = inv_label_dict[predicted_label]
        print(f"Predicted Sign for '{text}' → {predicted_char}")

        # Create and show animated GIF
        pil_frames = [Image.open(p).convert("RGB").resize((200, 200)) for p in image_paths]
        gif_path = tempfile.mktemp(suffix=".gif")
        pil_frames[0].save(gif_path, save_all=True, append_images=pil_frames[1:], duration=500, loop=0)

        print(f" Displaying generated GIF: {gif_path}")
        if platform.system() == "Windows":
            os.startfile(gif_path)
        elif platform.system() == "Darwin":
            subprocess.call(["open", gif_path])
        else:
            subprocess.call(["xdg-open", gif_path])
    else:
        print("Not enough images for prediction.")

# Main loop: Audio → Text → Sign
import sounddevice as sd
import scipy.io.wavfile as wavfile

def listen_and_translate():
    recognizer = sr.Recognizer()
    translator = Translator()

    # Parameters for recording
    duration = 3  # seconds
    sample_rate = 16000  # Hz

    print(" Speak now from any of these [angry,bye,crying,dance,deciding,driving,eating,happy,hi,jumping,laughing,learning,planning,playing,plz,remembering,running,thinking,walking,welcome](recording for 3 seconds)...")

    try:
        # Record audio with sounddevice
        audio_data = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype='int16')
        sd.wait()

        # Save to temporary WAV file
        temp_wav_path = tempfile.mktemp(suffix=".wav")
        wavfile.write(temp_wav_path, sample_rate, audio_data)

        # Use speech_recognition on the WAV file
        with sr.AudioFile(temp_wav_path) as source:
            audio = recognizer.record(source)

            detected_text = recognizer.recognize_google(audio)
            print(" Detected Speech:", detected_text)

            # Translate to English
            translation = translator.translate(detected_text, dest='en')
            translated_text = translation.text.strip().lower()
            print("Translated to English:", translated_text)

            # Run sign language prediction
            text_to_sign(translated_text)

    except sr.UnknownValueError:
        print("Could not understand audio.")
    except sr.RequestError as e:
        print(f" API Error: {e}")
    except Exception as e:
        print(f" Error: {e}")


# Run program
if __name__ == "__main__":
    while True:
        command = input("\n▶️ Press Enter to speak, or type 'q' to quit: ").strip().lower()
        if command in ['q', 'exit']:
            print(" Exiting.")
            break
        listen_and_translate()
