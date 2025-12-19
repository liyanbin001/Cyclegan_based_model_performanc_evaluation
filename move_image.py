# -*- coding: utf-8 -*-
import os
import shutil

# ================= Configuration =================
# Source data root directory (Structure: .../test/dirty/1.200/)
SOURCE_ROOT = './AutoEvalDataGen/HXQ_SPLIT/gen_0_to_0.700_430_test2/'

# Target output root directory (Structure: .../0_0.500/test/1.200/dirty/)
# The 'obj' (alpha value) will be appended to this path
TARGET_BASE = './AutoEvalDataGen/HXQ_SPLIT/test_acc/test_0_to_0.700_430_test2/'

# List of all categories to process
CATEGORIES = ['dirty', 'inclusion', 'normal', 'scratch', 'yashang']


# ===============================================

def main():
    # 1. Retrieve all Alpha values (i.e., subfolder names like '1.200', '1.250')
    # We use the 'dirty' folder as a reference to find these subfolders
    ref_dir = os.path.join(SOURCE_ROOT, 'dirty')

    if not os.path.exists(ref_dir):
        print(f"[Error] Reference directory does not exist: {ref_dir}")
        return

    # Get all alpha subdirectories
    alpha_folders = [f for f in os.listdir(ref_dir) if os.path.isdir(os.path.join(ref_dir, f))]
    alpha_folders.sort()

    print(f"Detected {len(alpha_folders)} Alpha configurations: {alpha_folders}\n")

    # 2. Iterate through each Alpha value (obj)
    for obj in alpha_folders:
        print(f"Processing Alpha: {obj} ...")

        # Define the root directory for this Alpha in the target location (e.g., .../test/1.200/)
        target_alpha_root = os.path.join(TARGET_BASE, obj)

        # 3. Iterate through each category (dirty, normal, etc.)
        for cat in CATEGORIES:
            # Construct source path: .../test/dirty/1.200
            src_dir = os.path.join(SOURCE_ROOT, cat, obj)

            # Construct destination path: .../test/1.200/dirty
            dst_dir = os.path.join(target_alpha_root, cat)

            # Check if the source directory exists
            if os.path.exists(src_dir):
                # Create destination directory if it doesn't exist
                os.makedirs(dst_dir, exist_ok=True)

                # 4. Copy files
                count = 0
                for img in os.listdir(src_dir):
                    if img.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff')):
                        src_file = os.path.join(src_dir, img)
                        dst_file = os.path.join(dst_dir, img)

                        # copy2 preserves file metadata (timestamps, etc.)
                        shutil.copy2(src_file, dst_file)
                        count += 1

                print(f"   -> [{cat}] Archived {count} images to: {dst_dir}")
            else:
                print(f"   -> [{cat}] Source directory not found, skipping: {src_dir}")

        print("-" * 50)


if __name__ == "__main__":
    main()