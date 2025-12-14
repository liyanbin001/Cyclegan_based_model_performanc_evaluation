import torch
from torchvision import models, transforms
from PIL import Image
import os

# ================= Configuration Parameters =================
# Path to your test dataset (must contain subfolders, e.g., test/class1/xx.jpg)

TEST_DIR = '../AutoEvalDataGen/HXQ_SPLIT/0_to_0.500/test/1.050'
# Path to the trained model weights
MODEL_PATH = './models/best_model_stage0.pth'
# Path to save the result text file
OUTPUT_FILE = 'results/prediction_results_HXQ_SPLIT_test2.txt'

NUM_CLASSES = 5
IMG_HEIGHT = 256
IMG_WIDTH = 512

# ================= 1. Preparation =================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Retrieve class names and sort them
class_names = sorted([d for d in os.listdir(TEST_DIR) if os.path.isdir(os.path.join(TEST_DIR, d))])
print(f"Detected class order: {class_names}")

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
    exit()

model = model.to(device)
model.eval()

# ================= 3. Predict and Compare =================
print(f"Starting prediction. Results will be saved to {OUTPUT_FILE} ...")

valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
count = 0
correct_count = 0  # To verify total accuracy

with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
    # Update Header: Added "True Class" and "Error Flag" columns
    # Error Flag: 0 = Correct, 1 = Wrong
    f.write(f"{'Image Path':<50}\t{'True Class'}\t{'Predicted'}\t{'Conf.'}\t{'Error Flag'}\n")
    f.write("-" * 100 + "\n")

    for root, dirs, files in os.walk(TEST_DIR):
        for filename in files:
            if filename.lower().endswith(valid_extensions):
                img_path = os.path.join(root, filename)

                # [NEW LOGIC] Get True Label from folder name
                # root is like './my_dataset/test/cat', basename is 'cat'
                true_label = os.path.basename(root)

                try:
                    image = Image.open(img_path).convert('RGB')
                    input_tensor = transform(image).unsqueeze(0).to(device)

                    with torch.no_grad():
                        outputs = model(input_tensor)
                        probabilities = torch.nn.functional.softmax(outputs, dim=1)
                        confidence, predicted_idx = torch.max(probabilities, 1)

                        pred_class = class_names[predicted_idx.item()]
                        prob_score = confidence.item()

                    # [NEW LOGIC] Compare True Label vs Predicted Class
                    if true_label == pred_class:
                        error_flag = 0  # Correct
                        correct_count += 1
                    else:
                        error_flag = 1  # Wrong

                    # Write to file
                    # Format: Path | True | Predicted | Conf | Flag
                    line = f"{img_path:<50}\t{true_label}\t{pred_class}\t{prob_score:.4f}\t{error_flag}\n"
                    f.write(line)

                    # Print simplified log
                    print(f"Processed: {filename} | True: {true_label} -> Pred: {pred_class} | Flag: {error_flag}")
                    count += 1

                except Exception as e:
                    print(f"Error reading image {filename}: {e}")

# Calculate overall accuracy for your reference
accuracy = correct_count / count if count > 0 else 0
print("-" * 30)
print(f"Prediction complete! Processed {count} images.")
print(f"Total Accuracy: {accuracy:.2%}")
print(f"Results saved to: {os.path.abspath(OUTPUT_FILE)}")