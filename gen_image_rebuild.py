import os
import cv2
import numpy as np
import random

def main():
    # --- Please modify these paths according to your actual setup ---
    folder_A = '/home/liweifeng/PycharmProjects/Unsupervised_Learning/Ours_1_Cyclegan/datasets/Fusion_stage1_2/testAD/'  # Path to folder A
    folder_B = '/home/liweifeng/PycharmProjects/Unsupervised_Learning/Ours_1_Cyclegan/datasets/Fusion_stage1_2/testAR/'  # Path to folder B
    base_folder_C = '/home/liweifeng/PycharmProjects/Unsupervised_Learning/Ours_1_Cyclegan/results_MPP_Fusion_stage_mix/Fusion_stage1_2_cyclegan_per_normal_120/rebuild/'  # Base path to folder C
    base_folder_D = '/home/liweifeng/PycharmProjects/Unsupervised_Learning/Ours_1_Cyclegan/results_MPP_Fusion_stage_mix/Fusion_stage1_2_cyclegan_per_normal_170/rebuild_defect/'  # Base path to folder D (for saving results)
    prefix_B = 'inpainted_with_mask_'  # The prefix used in folder B's filenames
    # ---------------------------------------
    folder_E = '/home/liweifeng/PycharmProjects/Unsupervised_Learning/Ours_1_Cyclegan/datasets/Fusion_stage1_2/testAR/'  # Path to folder B
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    files_E = [f for f in os.listdir(folder_E) if
               os.path.isfile(os.path.join(folder_E, f)) and os.path.splitext(f.lower())[1] in image_extensions]


    median_ksize = 3
    bilateral_d = 9
    bilateral_sigmaColor = 10
    bilateral_sigmaSpace = 10


    subfolders = sorted([f for f in os.listdir(base_folder_C) if os.path.isdir(os.path.join(base_folder_C, f))])

    for obj in subfolders:

        current_folder_C = os.path.join(base_folder_C, obj)
        current_folder_D = os.path.join(base_folder_D, obj)


        os.makedirs(current_folder_D, exist_ok=True)


        files_A = {os.path.splitext(f)[0] for f in os.listdir(folder_A) if
                   os.path.isfile(os.path.join(folder_A, f)) and f.lower().endswith('.bmp')}

        processed_count = 0
        error_count = 0



        for filename_without_ext in files_A:
            try:

                path_A = os.path.join(folder_A, filename_without_ext + '.bmp')
                path_B = os.path.join(folder_B, prefix_B + filename_without_ext + '.png')
                path_C = os.path.join(current_folder_C,
                                      prefix_B + filename_without_ext + '.png')

                path_D = os.path.join(current_folder_D, filename_without_ext + '.png')

                # ���� B �� C ������������
                if not os.path.exists(path_B):
                    print(f"Warning: File {path_B} does not exist in folder B. Skipping {filename_without_ext}.")
                    error_count += 1
                    continue
                if not os.path.exists(path_C):
                    print(
                        f"Warning: File {path_C} does not exist in folder C (subfolder {obj}). Skipping {filename_without_ext}.")
                    error_count += 1
                    continue


                img_A = cv2.imread(path_A)
                img_A = cv2.resize(img_A,(512,256))
                img_B = cv2.imread(path_B)
                img_C = cv2.imread(path_C)


                if img_A is None or img_B is None or img_C is None:
                    print(
                        f"Warning: Could not read image file {filename_without_ext} (file might be corrupted or unsupported)")
                    error_count += 1
                    continue


                if img_A.shape != img_B.shape or img_A.shape != img_C.shape:
                    print(
                        f"Warning: Image {filename_without_ext} has inconsistent dimensions. A:{img_A.shape}, B:{img_B.shape}, C:{img_C.shape}. Skipping.")
                    error_count += 1
                    continue

                #  (A - B) + C ---

                result = (img_A.astype(np.int16) - img_B.astype(np.int16)) + img_C.astype(np.int16)
                result = np.clip(result, 0, 255).astype(np.uint8)

                result_filtered = cv2.medianBlur(result, median_ksize)
                # result_filtered = cv2.bilateralFilter(result_filtered, bilateral_d, bilateral_sigmaColor, bilateral_sigmaSpace)
                random_filename_I = random.choice(files_E)
                path_I = os.path.join(folder_E, random_filename_I)
                img_I = cv2.imread(path_I)
                if img_I is None:
                    print(f"Warning: Could not read the randomly selected image {random_filename_I} from folder E. Skipping I processing for {filename_without_ext}.")
                    cv2.imwrite(path_D, result_filtered)
                    processed_count += 1
                    continue
                if img_I.shape != result_filtered.shape:
                    print(f"Warning: Randomly selected image {random_filename_I} has size {img_I.shape}, different from result {result_filtered.shape}. Resizing...")
                    img_I = cv2.resize(img_I, (result_filtered.shape[1], result_filtered.shape[0]), interpolation=cv2.INTER_LINEAR)
                # -----------------------------

                I_filtered = cv2.medianBlur(img_I, median_ksize)
                # I_filtered = cv2.bilateralFilter(I_filtered, bilateral_d, bilateral_sigmaColor, bilateral_sigmaSpace)
                # -----------------------------------------

                final_result = result_filtered.astype(np.int16) + (img_I.astype(np.int16) - I_filtered.astype(np.int16))
                final_result = np.clip(final_result, 0, 255).astype(np.uint8)




                # ��������
                cv2.imwrite(path_D, final_result)
                processed_count += 1

            except Exception as e:
                print(f"Error processing file {filename_without_ext}: {e}")
                error_count += 1

        # ����������������������������
        print(f"Processing for subfolder '{obj}' completed!")
        print(f"  Successfully processed: {processed_count} files")
        print(f"  Failed to process: {error_count} files")
        print(f"  Results saved to: {current_folder_D}")
        print("-" * 50)  # ����������������


if __name__ == "__main__":
    main()
