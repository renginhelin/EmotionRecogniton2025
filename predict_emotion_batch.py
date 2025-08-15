import os
import cv2
import numpy as np
import pickle
from keras._tf_keras.keras.models import load_model
import matplotlib.pyplot as plt

# ========== STEP 1: Load model and class labels ==========
model = load_model('final_emotion_model.keras')

with open('fer_image_preprocessed.pkl', 'rb') as f:
    data = pickle.load(f)
    class_indices = data['class_indices']
    index_to_class = {v: k for k, v in class_indices.items()}

# ========== STEP 2: Preprocessing ==========
def preprocess_image(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot load image at {img_path}")
    
    img_resized = cv2.resize(img, (48, 48))
    img_normalized = img_resized.astype('float32') / 255.0
    img_reshaped = img_normalized.reshape(1, 48, 48, 1)
    return img_reshaped, img_resized

# ========== STEP 3: Predict all images in folder ==========
def predict_emotions_in_folder(folder_path):
    image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    for file_name in image_files:
        full_path = os.path.join(folder_path, file_name)
        try:
            processed_img, original_img = preprocess_image(full_path)
            prediction = model.predict(processed_img)
            predicted_class = np.argmax(prediction)
            emotion_label = index_to_class[predicted_class]
            confidence = prediction[0][predicted_class]

            # Show result
            plt.imshow(original_img, cmap='gray')
            plt.title(f"{file_name}\n{emotion_label} ({confidence:.2%})")
            plt.axis('off')
            plt.show()

        except Exception as e:
            print(f"Error processing {file_name}: {e}")

# ========== STEP 4: Run ==========
predict_emotions_in_folder('processed_images/')
