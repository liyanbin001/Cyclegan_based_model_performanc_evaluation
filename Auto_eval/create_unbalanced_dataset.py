import os
import shutil
import random
import time

# ================= Configuration =================
# Source dataset root directory
SRC_ROOT = './Auto_eval/dataset/HXQ_SPLIT'

# Target dataset root directory
DST_ROOT = './Auto_eval/dataset/HXQ_SPLIT_Unbalance'

# All class names
CLASSES = ['dirty', 'inclusion', 'normal', 'scratch', 'yashang']

# Defect classes (all classes except 'normal')
DEFECT_CLASSES = [c for c in CLASSES if c != 'normal']

# Ratio configuration
RATIO_MAJORITY = 1.0  # Retention ratio for majority classes (100%)
RATIO_MINORITY = 0.05  # Retention ratio for minority classes (5%), creating extreme imbalance

# Minimum number of images to keep (prevents empty folders if source is small)
MIN_KEEP = 5


# ===============================================

def create_dynamic_unbalanced_data():
    if not os.path.exists(SRC_ROOT):
        print(f"Error: Source directory does not exist -> {SRC_ROOT}")
        return

    # Get all subdirectories (0.025, 0.050 ...) and sort them
    sub_dirs = sorted([d for d in os.listdir(SRC_ROOT) if os.path.isdir(os.path.join(SRC_ROOT, d))])

    print(f"Starting process. Source: {SRC_ROOT}")
    print(f"Detected {len(sub_dirs)} sub-datasets.")
    print("-" * 60)

    for sub_dir in sub_dirs:
        src_sub_path = os.path.join(SRC_ROOT, sub_dir, 'test')
        dst_sub_path = os.path.join(DST_ROOT, sub_dir, 'test')

        if not os.path.exists(src_sub_path):
            continue

        # --- Core Logic: Dynamically select majority classes ---
        # 1. 'Normal' is always a majority class
        # 2. Randomly select one defect class as the "second majority class"
        second_majority_class = random.choice(DEFECT_CLASSES)

        # Build the ratio dictionary for this iteration
        current_ratios = {}
        for cls in CLASSES:
            if cls == 'normal' or cls == second_majority_class:
                current_ratios[cls] = RATIO_MAJORITY
            else:
                current_ratios[cls] = RATIO_MINORITY

        print(f"Processing [{sub_dir}]:")
        print(f"  > Majority Classes (Keep {RATIO_MAJORITY * 100}%): normal, {second_majority_class}")
        print(
            f"  > Minority Classes (Keep {RATIO_MINORITY * 100}%): {[c for c in CLASSES if c not in ['normal', second_majority_class]]}")

        # Start copying images for each class
        for cls_name in CLASSES:
            src_class_path = os.path.join(src_sub_path, cls_name)
            dst_class_path = os.path.join(dst_sub_path, cls_name)

            if not os.path.exists(src_class_path):
                continue

            # Create target directory
            os.makedirs(dst_class_path, exist_ok=True)

            # Get all image files
            images = [f for f in os.listdir(src_class_path)
                      if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
            total_imgs = len(images)

            # Calculate number of images to keep
            ratio = current_ratios[cls_name]
            keep_count = int(total_imgs * ratio)

            # Fallback logic: If minority, keep at least MIN_KEEP; if majority (1.0), keep all
            if ratio >= 1.0:
                keep_count = total_imgs
            else:
                keep_count = max(keep_count, min(MIN_KEEP, total_imgs))

            # Random sampling
            selected_images = random.sample(images, keep_count)

            # Copy files
            for img_name in selected_images:
                shutil.copy2(os.path.join(src_class_path, img_name),
                             os.path.join(dst_class_path, img_name))

        print(f"  > Done.")

    print("-" * 60)
    print(f"Process finished! Unbalanced dataset generated at: {DST_ROOT}")


if __name__ == '__main__':
    # Set random seed to ensure reproducibility if needed (optional)
    # random.seed(42)
    create_dynamic_unbalanced_data()