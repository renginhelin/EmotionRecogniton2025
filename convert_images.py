import os
import cv2

# ========== CONFIGURATION ==========
input_folder = 'images/'                
output_folder = 'processed_images/'     
target_size = (48, 48)                  

# ========== CREATE OUTPUT FOLDER ==========
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# ========== PROCESS IMAGES ==========
image_files = [f for f in os.listdir(input_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

for filename in image_files:
    input_path = os.path.join(input_folder, filename)
    output_path = os.path.join(output_folder, filename)

    # Read, convert, resize
    img = cv2.imread(input_path)
    if img is None:
        print(f"Could not read {filename}, skipping.")
        continue

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, target_size)
    cv2.imwrite(output_path, resized)

    print(f"Processed: {filename}")

print(f"\n Processed images are in '{output_folder}'")
