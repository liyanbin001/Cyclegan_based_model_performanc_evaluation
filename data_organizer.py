# --coding:utf-8--
import os
import shutil
import sys


def organize_generated_data(source_root, target_base, categories=None):
    """
    Reorganize generated image data from "Category/Scale" structure to "Scale/Category" structure.

    Args:
        source_root (str): The root directory of source data (e.g., .../gen_output/)
                           Structure: source_root/category/scale/image.bmp
        target_base (str): The root directory for target output (e.g., .../test_acc/)
                           Structure: target_base/scale/category/image.bmp
        categories (list): List of categories to process. Defaults to None, which automatically uses the standard five types.
    """
    if categories is None:
        categories = ['dirty', 'inclusion', 'normal', 'scratch', 'yashang']

    print("=" * 60)
    print("Data Organization Started")
    print(f"Source: {source_root}")
    print(f"Target: {target_base}")
    print("=" * 60)

    # 1. Automatically detect existing Scales (Alpha values)
    # We attempt to iterate through the category list and find the first existing folder to detect Scale subdirectories
    ref_dir = None
    for cat in categories:
        potential_dir = os.path.join(source_root, cat)
        if os.path.exists(potential_dir):
            ref_dir = potential_dir
            break

    if ref_dir is None:
        print(f"[Error] No category folders found in {source_root}. Check your path.")
        return

    # Get all Scale subdirectories (e.g., '1.200', '0.500')
    alpha_folders = sorted([f for f in os.listdir(ref_dir) if os.path.isdir(os.path.join(ref_dir, f))])

    if not alpha_folders:
        print(f"[Warning] No scale folders found in {ref_dir}.")
        return

    print(f"Detected {len(alpha_folders)} Scales: {alpha_folders}\n")

    # 2. Start iteration and processing
    total_copied = 0

    for obj in alpha_folders:
        print(f"Processing Scale: {obj} ...")

        # Define the target Scale root directory (e.g., .../test_acc/1.200/)
        target_alpha_root = os.path.join(target_base, obj)

        for cat in categories:
            # Source path: .../gen_output/dirty/1.200/
            src_dir = os.path.join(source_root, cat, obj)

            # Target path: .../test_acc/1.200/dirty/
            dst_dir = os.path.join(target_alpha_root, cat)

            if os.path.exists(src_dir):
                os.makedirs(dst_dir, exist_ok=True)

                # 4. Copy files
                files = [f for f in os.listdir(src_dir) if
                         f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]

                for img in files:
                    src_file = os.path.join(src_dir, img)
                    dst_file = os.path.join(dst_dir, img)
                    shutil.copy2(src_file, dst_file)  # copy2 preserves file metadata

                count = len(files)
                total_copied += count
                # print(f"   -> [{cat}] Moved {count} images.")
            else:
                # print(f"   -> [{cat}] Source not found, skipping.")
                pass

    print("-" * 60)
    print(f"Organization Complete. Total images processed: {total_copied}")
    print("-" * 60)


# ================= Standalone Execution Support =================
if __name__ == "__main__":
    # Configuration
    SRC = './AutoEvalDataGen/HXQ_SPLIT/gen_0_to_0.700_85_test1/'
    DST = './AutoEvalDataGen/HXQ_SPLIT/test_acc/test_0_to_0.700_85_test1/'
    CATS = ['dirty', 'inclusion', 'normal', 'scratch', 'yashang']

    organize_generated_data(SRC, DST, CATS)