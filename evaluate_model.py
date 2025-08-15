import pickle
import numpy as np
from keras._tf_keras.keras.models import load_model

# Load the validation data
with open('fer_image_preprocessed.pkl', 'rb') as f:
    data = pickle.load(f)

X_val = data['X_val']
y_val = data['y_val']

# Load the trained model
model = load_model('final_emotion_model.keras')  

# Evaluate
loss, accuracy = model.evaluate(X_val, y_val, verbose=0)
print(f"Validation Accuracy: {accuracy:.2%}")
