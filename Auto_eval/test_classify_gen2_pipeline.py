# --coding:utf-8--
# --coding:utf-8--
import torch
from torchvision import models, transforms
from PIL import Image
import os
import sys
import numpy as np

# ==========================================
# 1. Default Configuration
# ==========================================
DEFAULT_CONFIG = {
    # Base directory path (excluding the final numeric folder)
    # Structure expected: BASE_DIR / "0.100" / "class_name" / "image.jpg"
    'base_dir': '../AutoEvalDataGen/HXQ_SPLIT/test_acc/test_0_to_0.700_430_test2',

    # Path to the trained model weights
    'model_path': './models/best_model_stage0.pth',

    # Path to save the result summary text file
    'output_file': 'results_gen/accuracy_summary_HXQ_SPLIT_Range_test_0_to_0.700_430_test2.txt',

    # Model and Data Parameters
    'num_classes': 5,
    'img_height': 256,
    'img_width': 512,

    # Scales to evaluate
    'scales': np.arange(-1.2, 1.2001, 0.1),

    # Compute device
    'device': 'cuda' if torch.cuda.is_available() else 'cpu'
}


# ==========================================
# 2. Core Evaluation Logic
# ==========================================
def run_classification(user_config=None):
    """
    Main entry point for batch classification evaluation.
    Args:
        user_config (dict): Optional dictionary to override defaults.
    """
    # 1. Merge Configuration
    cfg = DEFAULT_CONFIG.copy()
    if user_config:
        cfg.update(user_config)

    print("\n" + "=" * 40)
    print(f"Starting Classification Evaluation with Config:")
    for k, v in cfg.items():
        if k == 'scales':
            # Print simplified scale info to avoid clutter
            print(f"  {k}: [Min: {min(v):.3f}, Max: {max(v):.3f}, Count: {len(v)}]")
        else:
            print(f"  {k}: {v}")
    print("=" * 40 + "\n")

    device = torch.device(cfg['device'])

    # 2. Prepare Data Preprocessing
    transform = transforms.Compose([
        transforms.Resize((cfg['img_height'], cfg['img_width'])),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 3. Load Model
    print("Loading model...")
    model = models.resnet18(pretrained=False)
    num_ftrs = model.fc.in_features
    model.fc = torch.nn.Linear(num_ftrs, cfg['num_classes'])

    try:
        model.load_state_dict(torch.load(cfg['model_path'], map_location=device))
    except FileNotFoundError:
        print(f"[Error] Model file {cfg['model_path']} not found.")
        return  # Exit function gracefully

    model = model.to(device)
    model.eval()

    # 4. Main Loop & Prediction
    os.makedirs(os.path.dirname(cfg['output_file']), exist_ok=True)

    print(f"Starting batch prediction...")

    with open(cfg['output_file'], 'w', encoding='utf-8') as f:
        # Write Header
        f.write(f"{'Parameter':<15}\t{'Accuracy':<10}\t{'Correct'}\t{'Total'}\n")
        f.write("-" * 60 + "\n")

        # Loop through each parameter value (scale)
        for scale in cfg['scales']:
            scale_val = float(scale)
            # Format to 3 decimal places to match folder naming convention (e.g., '1.200')
            val_str = f"{scale_val:.3f}"

            # Construct the full folder path for the current parameter
            current_test_dir = os.path.join(cfg['base_dir'], val_str)

            # Check if directory exists
            if not os.path.exists(current_test_dir):
                print(f"[Skip] Directory not found: {current_test_dir}")
                continue

            print(f"Processing Group: {val_str} ...", end=" ")

            # Retrieve class names from the folder
            # Note: We rely on the subdirectory names to determine valid classes
            try:
                class_names = sorted(
                    [d for d in os.listdir(current_test_dir) if os.path.isdir(os.path.join(current_test_dir, d))]
                )
            except OSError:
                print(f" -> [Error] Could not list directories in {current_test_dir}")
                continue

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

                                # Map index to class name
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

            # === Compute accuracy and write to file ===
            if group_total > 0:
                group_acc = group_correct / group_total
                print(f"-> Acc: {group_acc:.2%} ({group_correct}/{group_total})")

                # Write summary
                f.write(f"{val_str:<15}\t{group_acc:.4f}\t{group_correct}\t{group_total}\n")
                f.flush()
            else:
                print("-> No images found.")

    print("\n" + "=" * 30)
    print(f"Batch Processing Complete.")
    print(f"Summary saved to: {os.path.abspath(cfg['output_file'])}")
    return cfg['output_file']


if __name__ == "__main__":
    # Default execution
    run_classification()