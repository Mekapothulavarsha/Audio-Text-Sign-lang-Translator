import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, LSTM, Dense, TimeDistributed, Dropout
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# Image size and sequence length
img_size = (64, 64)
sequence_length = 5
base_dir = "Final"

# Load the dataset with debug info and sliding window
def load_dataset():
    data = []
    labels = []
    label_dict = {}
    label_index = 0

    print("Checking dataset folders and images...\n")

    for label in os.listdir(base_dir):
        folder_path = os.path.join(base_dir, label)
        if os.path.isdir(folder_path):
            print(f"Processing label: {label}")
            if label not in label_dict:
                label_dict[label] = label_index
                label_index += 1

            images = []
            for file in sorted(os.listdir(folder_path)):
                if file.lower().endswith((".jpg", ".jpeg", ".png")):
                    image_path = os.path.join(folder_path, file)
                    try:
                        image = load_img(image_path, target_size=img_size)
                        image = img_to_array(image) / 255.0
                        images.append(image)
                    except Exception as e:
                        print(f"Failed to load image {file}: {e}")

            print(f"Found {len(images)} valid images in label '{label}'.")

            # Create overlapping sequences (sliding window)
            for i in range(len(images) - sequence_length + 1):
                sequence = images[i:i + sequence_length]
                data.append(sequence)
                labels.append(label_dict[label])

    print("\nTotal sequences collected:", len(data))
    print("Labels found:", label_dict)
    return np.array(data), np.array(labels), label_dict

# Load data
x, y, label_dict = load_dataset()

# Check if data is available
if len(x) == 0:
    raise ValueError("No data found. Check dataset folder structure and image formats.")

# One-hot encode labels
y = to_categorical(y, num_classes=len(label_dict))

# Train-test split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# Define model
model = Sequential([
    TimeDistributed(Conv2D(32, (3, 3), activation='relu', padding='same'),
                    input_shape=(sequence_length, img_size[0], img_size[1], 3)),
    TimeDistributed(MaxPooling2D((2, 2))),
    TimeDistributed(Conv2D(64, (3, 3), activation='relu', padding='same')),
    TimeDistributed(MaxPooling2D((2, 2))),
    TimeDistributed(Flatten()),
    LSTM(64, return_sequences=False),
    Dense(64, activation='relu'),
    Dropout(0.5),
    Dense(len(label_dict), activation='softmax')
])

# Compile model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train model
model.fit(x_train, y_train, validation_data=(x_test, y_test), epochs=2, batch_size=8)

# Save model
model.save("sign_language_model.h5")

# Show label dictionary
print("\nLabel Dictionary:", label_dict)