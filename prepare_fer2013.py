import os
import zipfile
import pickle
from keras._tf_keras.keras.preprocessing.image import ImageDataGenerator

# ========== STEP 1: UNZIP ==========
zip_path = 'archive.zip'  
extract_path = './fer_images'

if not os.path.exists(extract_path):
    print("Extracting ZIP file...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_path)
    print("Extraction complete.")
else:
    print("ZIP already extracted.")

# ========== STEP 2: DEFINE IMAGE PARAMETERS ==========
img_height = 48
img_width = 48
batch_size = 32

# ========== STEP 3: SETUP IMAGE DATA GENERATOR ==========
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.2  # 80% train / 20% validation
)

train_generator = train_datagen.flow_from_directory(
    directory=os.path.join(extract_path, 'train'),
    target_size=(img_height, img_width),
    color_mode='grayscale',
    class_mode='categorical',
    batch_size=batch_size,
    shuffle=True,
    subset='training'
)

val_generator = train_datagen.flow_from_directory(
    directory=os.path.join(extract_path, 'train'),
    target_size=(img_height, img_width),
    color_mode='grayscale',
    class_mode='categorical',
    batch_size=batch_size,
    shuffle=False,
    subset='validation'
)

# ========== STEP 4: EXTRACT DATA FROM GENERATORS ==========
import numpy as np

def extract_data(generator):
    data = []
    labels = []
    for i in range(len(generator)):
        x_batch, y_batch = generator[i]
        data.append(x_batch)
        labels.append(y_batch)
        if (i + 1) * batch_size >= generator.samples:
            break
    return np.concatenate(data), np.concatenate(labels)

print("Processing training data...")
X_train, y_train = extract_data(train_generator)

print("Processing validation data...")
X_val, y_val = extract_data(val_generator)

# ========== STEP 5: SAVE PREPROCESSED DATA ==========
with open('fer_image_preprocessed.pkl', 'wb') as f:
    pickle.dump({
        'X_train': X_train,
        'y_train': y_train,
        'X_val': X_val,
        'y_val': y_val,
        'class_indices': train_generator.class_indices
    }, f)

print("All data preprocessed and saved to 'fer_image_preprocessed.pkl'")
