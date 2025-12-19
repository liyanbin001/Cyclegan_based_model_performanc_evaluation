# --coding:utf-8--
# -*- coding: utf-8 -*-
import os
import shutil

# ==========================================
# 1. Default Configuration
# ==========================================
DEFAULT_CONFIG = {
    # Source data root directory (Structure: .../test/dirty/1.200/)
    'source_root': './AutoEvalDataGen/HXQ_SPLIT/gen_0_to_0.700_430_test2/',

    # Target output root directory (Structure: .../0_0.500/test/1.200/dirty/)
    # The 'obj' (alpha value) will be appended to this path
    'target_base': './AutoEvalDataGen/HXQ_SPLIT/test_acc/test_0_to_0.700_430_test2/',

    # List of all categories to process
    'categories': ['dirty', 'inclusion', 'normal', 'scratch', 'yashang']
}


# ==========================================
# 2. Core Logic Function
# ==========================================
def move_files_logic(source_root, target_base, categories):
    """
    Executes the file organization logic based on provided parameters.
    """
    # 1. Retrieve all Alpha values (i.e., subfolder names like '1.200', '1.250')
    # We use the first available category folder as a reference to find these subfolders
    ref_dir = None

    # Try to find a valid reference directory from the categories list
    for cat in categories:
        possible_ref = os.path.join(source_root, cat)
        if os.path.exists(possible_ref):
            ref_dir = possible_ref
            print(f"[Info] Using '{cat}' as reference directory to detect Alpha folders.")
            break

    if ref_dir is None:
        print(f"[Error] No valid category directories found in source root: {source_root}")
        return

    # Get all alpha subdirectories
    try:
        alpha_folders = [f for f in os.listdir(ref_dir) if os.path.isdir(os.path.join(ref_dir, f))]
        alpha_folders.sort()
    except Exception as e:
        print(f"[Error] Failed to list subdirectories in {ref_dir}: {e}")
        return

    print(f"Detected {len(alpha_folders)} Alpha configurations: {alpha_folders}\n")

    # 2. Iterate through each Alpha value (obj)
    for obj in alpha_folders:
        print(f"Processing Alpha: {obj} ...")

        # Define the root directory for this Alpha in the target location (e.g., .../test/1.200/)
        target_alpha_root = os.path.join(target_base, obj)

        # 3. Iterate through each category (dirty, normal, etc.)
        for cat in categories:
            # Construct source path: .../test/dirty/1.200
            src_dir = os.path.join(source_root, cat, obj)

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
                        try:
                            shutil.copy2(src_file, dst_file)
                            count += 1
                        except Exception as e:
                            print(f"   [Error] Failed to copy {img}: {e}")

                print(f"   -> [{cat}] Archived {count} images to: {dst_dir}")
            else:
                # Optional: print only if verbose needed, to reduce clutter
                # print(f"   -> [{cat}] Source directory not found: {src_dir}")
                pass

        print("-" * 50)


# ==========================================
# 3. External Call Entry Point
# ==========================================
def run_organization(user_config=None):
    """
    External entry point to run the data organization with optional custom config.
    """
    # 1. Merge Config
    cfg = DEFAULT_CONFIG.copy()
    if user_config:
        cfg.update(user_config)

    print("\n" + "=" * 40)
    print(f"Starting Data Organization with Config:")
    for k, v in cfg.items():
        print(f"  {k}: {v}")
    print("=" * 40 + "\n")

    # 2. Execute Logic
    move_files_logic(
        source_root=cfg['source_root'],
        target_base=cfg['target_base'],
        categories=cfg['categories']
    )


if __name__ == "__main__":
    # Default execution using DEFAULT_CONFIG
    run_organization()