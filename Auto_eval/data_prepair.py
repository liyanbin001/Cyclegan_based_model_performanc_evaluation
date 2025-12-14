# -*- coding: utf-8 -*-
import os
import shutil
import numpy as np


def move_files_from_b_using_names_in_a(dir_a_names_source, dir_b_files_source, dir_c_dest, mode='copy'):
    """
    Logic:
    1. Read all filenames from Directory A to create a "target list".
    2. Recursively search Directory B.
    3. If a file in B has the same name as a file in A, move/copy it from B to C.

    Args:
        dir_a_names_source (str): Directory A (Provides the reference filenames).
        dir_b_files_source (str): Directory B (Where the actual files are located).
        dir_c_dest (str): Directory C (Destination).
        mode (str): 'move' or 'copy'.
    """

    # 1. Ensure destination directory exists
    if not os.path.exists(dir_c_dest):
        os.makedirs(dir_c_dest, exist_ok=True)

    # 2. Step 1: Build the reference set from Directory A
    target_filenames = set()
    valid_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')

    if os.path.exists(dir_a_names_source):
        # Assuming A is a flat directory. If A has subdirs, change to os.walk
        for f in os.listdir(dir_a_names_source):
            if os.path.isfile(os.path.join(dir_a_names_source, f)) and f.lower().endswith(valid_exts):
                # Store filename without extension (e.g., "img_01")
                name_no_ext = os.path.splitext(f)[0]
                target_filenames.add(name_no_ext)
    else:
        print(f"[Error] Directory A does not exist: {dir_a_names_source}")
        return

    if not target_filenames:
        print(f"[Warning] Directory A is empty or has no images. No files will be moved from B.")
        return

    print(f"-> Reference: Found {len(target_filenames)} target names in A.")
    print(f"-> Scanning Directory B: {os.path.basename(dir_b_files_source)} ...")

    # 3. Step 2: Recursively walk through Directory B to find matches
    processed_count = 0

    if not os.path.exists(dir_b_files_source):
        print(f"[Error] Directory B does not exist: {dir_b_files_source}")
        return

    # os.walk is essential here because B contains subdirectories
    for root, dirs, files in os.walk(dir_b_files_source):
        for filename in files:
            # Check extension
            if filename.lower().endswith(valid_exts):
                current_name = os.path.splitext(filename)[0]

                # 4. Check if this file in B matches any name in A
                if current_name in target_filenames:

                    src_path = os.path.join(root, filename)  # File inside B (or subfolder of B)
                    dst_path = os.path.join(dir_c_dest, filename)  # Destination in C

                    try:
                        if mode == 'move':
                            shutil.move(src_path, dst_path)
                        else:
                            shutil.copy(src_path, dst_path)

                        processed_count += 1
                    except Exception as e:
                        print(f"[Exception] Failed to process {filename}: {e}")

    action_name = "Moved" if mode == 'move' else "Copied"
    print(f"   [Done] {action_name} {processed_count} files from B to C based on names in A.")


if __name__ == "__main__":
    # ---------------------------------------------------------
    # Path Configuration
    # ---------------------------------------------------------
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    # Directory A: The Reference (Only provides names)
    path_a = os.path.join(BASE_DIR, "dataset/HXQ_SPLIT/Stage0/test/dirty")

    # Loop through indices
    for indx in np.arange(0.025, 1.000 + 0.001, 0.025):
        indx_str = f"{indx:.3f}"

        # Directory B: The Source (Contains files to be moved)
        path_b = os.path.join(BASE_DIR, f"dataset/HXQ_ZM/{indx_str}")

        # Directory C: The Destination
        path_c = os.path.join(BASE_DIR, f"dataset/HXQ_SPLIT/{indx_str}/test/dirty")

        # EXECUTION:
        # mode='copy' -> Safe (Duplicates files from B to C)
        # mode='move' -> Destructive (Removes files from B and puts them in C)
        # Based on your request "move B to C", change this to 'move' if you want to delete from B.
        move_files_from_b_using_names_in_a(path_a, path_b, path_c, mode='copy')

    print("\nAll tasks completed.")