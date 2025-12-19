import torch
from torchvision import models, transforms
from PIL import Image
import os
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report  # �������� scikit-learn

# ================= Configuration Parameters =================
TEST_DIR = '../AutoEvalDataGen/HXQ_SPLIT/test_acc/test_0_to_0.700_430_test2/0.000'
MODEL_PATH = './models/best_model_stage0.pth'
OUTPUT_FILE = 'results/prediction_results_HXQ_SPLIT_0_to_0.700_430_0.000.txt'

# TEST_DIR = '/home/liweifeng/PycharmProjects/Datasets/RSDD_stage/1/test'
# MODEL_PATH = './models/best_model_RSDD_stage_4.pth'
# OUTPUT_FILE = 'results/prediction_results_RSDD_stage_3.txt'

NUM_CLASSES = 5
IMG_HEIGHT = 256
IMG_WIDTH = 512

# ================= 1. Preparation =================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Retrieve class names and sort them
if not os.path.exists(TEST_DIR):
    print(f"Error: Path {TEST_DIR} does not exist.")
    exit()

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
correct_count = 0

# ��������������������������������������������
y_true_list = []
y_pred_list = []

# ����������������
os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
    f.write(f"{'Image Path':<50}\t{'True Class'}\t{'Predicted'}\t{'Conf.'}\t{'Error Flag'}\n")
    f.write("-" * 120 + "\n")

    for root, dirs, files in os.walk(TEST_DIR):
        for filename in files:
            if filename.lower().endswith(valid_extensions):
                img_path = os.path.join(root, filename)

                # ����������������
                true_label = os.path.basename(root)

                # ������������������ class_names ����������������������������������
                if true_label not in class_names:
                    continue

                try:
                    image = Image.open(img_path).convert('RGB')
                    input_tensor = transform(image).unsqueeze(0).to(device)

                    with torch.no_grad():
                        outputs = model(input_tensor)
                        probabilities = torch.nn.functional.softmax(outputs, dim=1)
                        confidence, predicted_idx = torch.max(probabilities, 1)

                        pred_idx_val = predicted_idx.item()
                        pred_class = class_names[pred_idx_val]
                        prob_score = confidence.item()

                    # ������������������
                    true_idx_val = class_names.index(true_label)

                    # ��������������������
                    y_true_list.append(true_idx_val)
                    y_pred_list.append(pred_idx_val)

                    # ��������
                    if true_label == pred_class:
                        error_flag = 0  # Correct
                        correct_count += 1
                    else:
                        error_flag = 1  # Wrong

                    # ��������
                    line = f"{img_path:<50}\t{true_label}\t{pred_class}\t{prob_score:.4f}\t{error_flag}\n"
                    f.write(line)

                    # ������������
                    # print(f"Processed: {filename} | True: {true_label} -> Pred: {pred_class} | Flag: {error_flag}")
                    count += 1

                except Exception as e:
                    print(f"Error reading image {filename}: {e}")

# ================= 4. Calculate Detailed Metrics =================
print("-" * 60)
print("Prediction complete! Calculating per-class metrics...")

if count > 0:
    # ���� sklearn ������������
    # matrix[i][j] �������������� i������������ j ������
    cm = confusion_matrix(y_true_list, y_pred_list, labels=range(len(class_names)))

    print("\n" + "=" * 80)
    print(
        f"{'Class Name':<20} | {'Total':<8} | {'Correct':<8} | {'Acc(Recall)':<12} | {'Miss Rate':<12} | {'Precision':<12}")
    print("-" * 80)

    total_acc_check = 0

    for i, class_name in enumerate(class_names):
        # TP: True Positive (������i����������i)
        tp = cm[i, i]

        # FN: False Negative (������i��������������) -> ��������
        # FN = �������� - TP
        total_samples_in_class = np.sum(cm[i, :])
        fn = total_samples_in_class - tp

        # FP: False Positive (��������i����������i) -> ��������
        # FP = �������� - TP
        total_predicted_as_class = np.sum(cm[:, i])
        fp = total_predicted_as_class - tp

        # 1. ������ / ������ (Recall / Accuracy per class)
        # ��������������������������������������
        acc = tp / total_samples_in_class if total_samples_in_class > 0 else 0

        # 2. ������ (Miss Rate / False Negative Rate)
        # ������������������������������������������
        miss_rate = fn / total_samples_in_class if total_samples_in_class > 0 else 0

        # 3. ������ (Precision)
        # ������������������������������������������������
        precision = tp / total_predicted_as_class if total_predicted_as_class > 0 else 0

        print(
            f"{class_name:<20} | {total_samples_in_class:<8} | {tp:<8} | {acc:.2%}      | {miss_rate:.2%}      | {precision:.2%}")

    print("=" * 80)

    # ��������������
    overall_acc = correct_count / count
    print(f"\nOverall Accuracy: {overall_acc:.2%}")
    print(f"Confusion Matrix:\n{cm}")
    print(f"Results saved to: {os.path.abspath(OUTPUT_FILE)}")

else:
    print("No images processed.")