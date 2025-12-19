
# --coding:utf-8--
import torch
from torchvision import models, transforms
from PIL import Image
import os
import sys
import numpy as np
# ================= Configuration Parameters =================
# Base directory path (excluding the final numeric folder)
BASE_DIR = '../AutoEvalDataGen/HXQ_SPLIT/test_acc/test_0_to_0.700_430_test2'

# Path to the trained model weights
MODEL_PATH = './models/best_model_stage0.pth'
# Path to save the result summary text file
OUTPUT_FILE = 'results_gen/accuracy_summary_HXQ_SPLIT_Range_test_0_to_0.700_430_test2.txt'

NUM_CLASSES = 5
IMG_HEIGHT = 256
IMG_WIDTH = 512

# Range settings: -0.200 to 1.200
# (Using integers to avoid floating point precision errors)
# Range: -200 to 1200 corresponds to -0.200 to 1.200
# Step: 25 corresponds to 0.025
# START_INT = -200
# END_INT = 1200
# STEP_INT = 25
scales = np.arange(-1.2, 1.2001, 0.1)

# ================= 1. Preparation =================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Define data preprocessing
transform = transforms.Compose([
    transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ================= 2. Load Model =================
print("Loading model...")
model = models.resnet18(pretrained=False)
num_ftrs = model.fc.in_features
model.fc = torch.nn.Linear(num_ftrs, NUM_CLASSES)

try:
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
except FileNotFoundError:
    print(f"Error: Model file {MODEL_PATH} not found.")
    sys.exit()

model = model.to(device)
model.eval()

# ================= 3. Main Loop & Prediction =================
print(f"Starting batch prediction from {-0.2 } to {1.2 / 1000}...")

os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
    # Write Header: Parameter Value | Accuracy | Correct Count | Total Count
    f.write(f"{'Parameter':<15}\t{'Accuracy':<10}\t{'Correct'}\t{'Total'}\n")
    f.write("-" * 60 + "\n")

    # Loop through each parameter value folder
    for scale in scales:
        scale_val = float(scale)
        val_str = f"{scale_val:.3f}"
        # Construct the full folder path for the current parameter
        current_test_dir = os.path.join(BASE_DIR, val_str)

        # Check if directory exists
        if not os.path.exists(current_test_dir):
            print(f"[Skip] Directory not found: {current_test_dir}")
            continue

        print(f"Processing Group: {val_str} ...", end=" ")

        # Retrieve class names from the folder (used to map prediction index to class name)
        class_names = sorted(
            [d for d in os.listdir(current_test_dir) if os.path.isdir(os.path.join(current_test_dir, d))]
        )

        if not class_names:
            print(f" -> [Warning] No class folders found.")
            continue

        # === Initialize counters for the current group ===
        group_correct = 0
        group_total = 0

        valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')

        # Iterate through all images in the parameter folder
        for root, dirs, files in os.walk(current_test_dir):
            for filename in files:
                if filename.lower().endswith(valid_extensions):
                    img_path = os.path.join(root, filename)
                    true_label = os.path.basename(root)  # The folder name is the true label

                    try:
                        # Load image and predict
                        image = Image.open(img_path).convert('RGB')
                        input_tensor = transform(image).unsqueeze(0).to(device)

                        with torch.no_grad():
                            outputs = model(input_tensor)
                            probabilities = torch.nn.functional.softmax(outputs, dim=1)
                            _, predicted_idx = torch.max(probabilities, 1)

                            if predicted_idx.item() < len(class_names):
                                pred_class = class_names[predicted_idx.item()]
                            else:
                                pred_class = "Error"

                        # Check correctness
                        if true_label == pred_class:
                            group_correct += 1

                        group_total += 1

                    except Exception as e:
                        print(f"\n  Error reading {filename}: {e}")

        # === Calculation for current group complete, compute accuracy and write to file ===
        if group_total > 0:
            group_acc = group_correct / group_total
            print(f"-> Acc: {group_acc:.2%} ({group_correct}/{group_total})")

            # Write a single line summary for this parameter group
            f.write(f"{val_str:<15}\t{group_acc:.4f}\t{group_correct}\t{group_total}\n")
            f.flush()  # Force flush buffer to prevent data loss on interrupt
        else:
            print("-> No images found.")

print("\n" + "=" * 30)
print(f"Batch Processing Complete.")
print(f"Summary saved to: {os.path.abspath(OUTPUT_FILE)}")