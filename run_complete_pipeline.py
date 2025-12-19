# -*- coding: utf-8 -*-
import os
import sys
import numpy as np
import shutil
import torch
import csv
from glob import glob
from torchvision import transforms, models
from PIL import Image

# ==========================================
# 0. Environment Setup
# ==========================================
# Append paths to ensure modules in subdirectories can be imported
sys.path.append(os.getcwd())
sys.path.append(os.path.join(os.getcwd(), 'Auto_eval'))

try:
    # Import existing modules
    import Test_best_Cyclegan_model2
    from generate_all_defects import run_batch_generation
    # Try importing the similarity calculation module from Auto_eval
    from Auto_eval import Caculate_Simliarity_3D
except ImportError as e:
    print(f"[Error] Failed to import modules. Please check paths and filenames: {e}")
    sys.exit(1)


# ==========================================
# 1. Helper Function: Automatic Decision Strategy
# ==========================================
def parse_best_model_from_txt(result_file):
    """
    [Strategy Update]
    Criteria: Minimize FD (Feature Distance) and WD (Wasserstein Distance).
    Reasoning: Lower FD and WD imply the generated data distribution is closer to the real target domain.
    Formula: Score = FD + WD (Lower is better)
    """
    print(f"Analyzing model evaluation results from: {result_file}")
    best_ckpt = None
    min_combined_dist = float('inf')  # Lower is better

    with open(result_file, 'r') as f:
        lines = f.readlines()

    # Locate the starting line of data
    start_idx = 0
    for i, line in enumerate(lines):
        if "FD" in line and "WD" in line:
            start_idx = i + 2  # Skip Header and Separator line
            break

    print(f"{'Checkpoint':<40} | {'FD':<8} | {'WD':<8} | {'Combined (FD+WD)':<15}")
    print("-" * 80)

    for line in lines[start_idx:]:
        parts = line.split('|')
        if len(parts) < 4: continue

        ckpt_name = parts[0].strip()
        # Skip the Baseline row
        if "REAL TARGET" in ckpt_name: continue

        try:
            # Parse FD and WD values
            fd = float(parts[1].strip())
            wd = float(parts[2].strip())

            # === Best Model Strategy ===
            # Summing them up as the combined distance metric
            combined_dist = fd + wd

            print(f"{ckpt_name:<40} | {fd:<8.4f} | {wd:<8.4f} | {combined_dist:<15.4f}")

            if combined_dist < min_combined_dist:
                min_combined_dist = combined_dist
                best_ckpt = ckpt_name

        except ValueError:
            continue

    if best_ckpt:
        print("-" * 80)
        print(f"*** Best Model Selected (Min Dist): {best_ckpt} (Score: {min_combined_dist:.4f}) ***")
        return best_ckpt
    else:
        raise ValueError("Could not find valid model data in the result file.")


# ==========================================
# 2. Pipeline Steps
# ==========================================

def step1_select_best_model():
    print("\n" + "=" * 60)
    print("Step 1: Evaluate and Select Best CycleGAN Model")
    print("=" * 60)

    # Dynamic configuration for Test_best_Cyclegan_model2
    # Ensure 'ckpt_dir' points to your actual checkpoints folder
    Test_best_Cyclegan_model2.CONFIG['ckpt_dir'] = 'checkpoints/HXQZM_0_0.7_cyclegan_disque_youhua1_idt_que_256_lam_feat_0.01_idt_1.0'
    Test_best_Cyclegan_model2.CONFIG['result_txt'] = 'evaluation_results_cyclegan_pipeline.txt'

    # Run the evaluation loop
    Test_best_Cyclegan_model2.run_evaluation_loop()

    # Parse results to find the best model
    best_ckpt_name = parse_best_model_from_txt(Test_best_Cyclegan_model2.CONFIG['result_txt'])

    # Return full path
    full_ckpt_path = os.path.join(Test_best_Cyclegan_model2.CONFIG['ckpt_dir'], best_ckpt_name)
    return full_ckpt_path


def step2_generate_images(best_ckpt_path):
    print("\n" + "=" * 60)
    print(f"Step 2: Generate Defect Samples using {os.path.basename(best_ckpt_path)}")
    print("=" * 60)

    # Configuration for generation
    SRC_NORM_PATH = './datasets/HXQZM_0_0.7/trainA/'
    TGT_NORM_PATH = './datasets/HXQZM_0_0.7/trainB/'
    INPUT_ROOT = './Auto_eval/dataset/HXQ_SPLIT/Stage0/test2/'

    # Output directory
    OUTPUT_ROOT = 'AutoEvalDataGen/HXQ_SPLIT/pipeline_gen_output/'

    DEFECTS = ['normal', 'inclusion', 'scratch', 'yashang', 'dirty']
    SCALES = np.arange(-1.2, 1.2001, 0.1)

    run_batch_generation(
        model_ckpt=best_ckpt_path,
        src_norm_path=SRC_NORM_PATH,
        tgt_norm_path=TGT_NORM_PATH,
        input_root_dir=INPUT_ROOT,
        output_root_dir=OUTPUT_ROOT,
        defect_list=DEFECTS,
        scales=SCALES
    )
    return OUTPUT_ROOT


def step3_organize_data(source_root, target_base):
    print("\n" + "=" * 60)
    print("Step 3: Organize Generated Data (Move Image)")
    print("=" * 60)

    # Use 'dirty' folder as reference to find scale subfolders
    ref_dir = os.path.join(source_root, 'dirty')
    if not os.path.exists(ref_dir):
        # If dirty folder doesn't exist, try to find any existing folder
        existing_dirs = [d for d in os.listdir(source_root) if os.path.isdir(os.path.join(source_root, d))]
        if not existing_dirs:
            print("[Error] Generation output directory is empty. Check Step 2.")
            return
        ref_dir = os.path.join(source_root, existing_dirs[0])

    alpha_folders = [f for f in os.listdir(ref_dir) if os.path.isdir(os.path.join(ref_dir, f))]
    categories = [d for d in os.listdir(source_root) if os.path.isdir(os.path.join(source_root, d))]

    count_total = 0
    for obj in alpha_folders:
        target_alpha_root = os.path.join(target_base, obj)
        for cat in categories:
            src_dir = os.path.join(source_root, cat, obj)
            dst_dir = os.path.join(target_alpha_root, cat)

            if os.path.exists(src_dir):
                os.makedirs(dst_dir, exist_ok=True)
                for img in os.listdir(src_dir):
                    if img.lower().endswith(('.png', '.jpg', '.bmp', '.jpeg')):
                        shutil.copy2(os.path.join(src_dir, img), os.path.join(dst_dir, img))
                        count_total += 1

    print(f"Data organized into: {target_base} (Total images copied: {count_total})")
    return target_base


def step4_test_classify_gen2(test_base_dir, model_path):
    print("\n" + "=" * 60)
    print("Step 4: Test Classification Accuracy for Each Scale")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 5

    # Load Classifier Model
    model = models.resnet18(pretrained=False)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
    except Exception as e:
        print(f"[Error] Failed to load classifier model: {e}")
        return None

    model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((256, 512)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    results_file = 'results_gen/pipeline_accuracy_summary.txt'
    os.makedirs(os.path.dirname(results_file), exist_ok=True)

    scales = sorted([d for d in os.listdir(test_base_dir) if os.path.isdir(os.path.join(test_base_dir, d))])

    print(f"{'Scale':<10} | {'Accuracy':<10} | {'Correct/Total'}")
    print("-" * 40)

    with open(results_file, 'w') as f:
        f.write(f"Scale\tAccuracy\tCorrect\tTotal\n")

        for scale in scales:
            curr_dir = os.path.join(test_base_dir, scale)

            correct = 0
            total = 0

            # Get class names under current scale folder
            class_names = sorted([d for d in os.listdir(curr_dir) if os.path.isdir(os.path.join(curr_dir, d))])

            for root, _, files in os.walk(curr_dir):
                for file in files:
                    if file.lower().endswith(('.png', '.jpg', '.bmp', '.jpeg')):
                        true_label = os.path.basename(root)
                        if true_label not in class_names: continue

                        img_path = os.path.join(root, file)
                        try:
                            img = Image.open(img_path).convert('RGB')
                            t_img = transform(img).unsqueeze(0).to(device)

                            with torch.no_grad():
                                output = model(t_img)
                                pred_idx = output.argmax(1).item()

                                if pred_idx < len(class_names):
                                    pred_label = class_names[pred_idx]
                                    if pred_label == true_label:
                                        correct += 1
                                total += 1
                        except Exception as e:
                            print(f"Error processing {file}: {e}")

            if total > 0:
                acc = correct / total
                print(f"{scale:<10} | {acc:.2%}   | {correct}/{total}")
                f.write(f"{scale}\t{acc:.4f}\t{correct}\t{total}\n")
            else:
                print(f"{scale:<10} | N/A        | 0/0")

    print(f"Classification test complete. Results saved to {results_file}")
    return results_file


def step5_find_best_scale(real_normal_path, test_base_dir, cls_model_path):
    print("\n" + "=" * 60)
    print("Step 5: Calculate 3D Similarity to Find Best Scale (k*)")
    print("=" * 60)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    evaluator = Caculate_Simliarity_3D.DriftEvaluator(device)

    transform = transforms.Compose([
        transforms.Resize((256, 512)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 1. Load Real Normal Data
    real_loader, _ = Caculate_Simliarity_3D.get_dataloader(real_normal_path, transform)
    if real_loader is None:
        print(f"[Error] Real Normal dataset is empty: {real_normal_path}")
        return None

    # 2. Iterate through test directory (test_base_dir/Scale/normal)
    scale_dirs = sorted([d for d in os.listdir(test_base_dir) if os.path.isdir(os.path.join(test_base_dir, d))])

    raw_results = []

    print("Calculating Metrics (d_img, d_feat, d_pred)...")
    for scale in scale_dirs:
        # Construct path to generated Normal data
        gen_normal_path = os.path.join(test_base_dir, scale, 'normal')

        if not os.path.exists(gen_normal_path):
            print(f"  [Skip] Scale {scale} missing normal folder")
            continue

        gen_loader, _ = Caculate_Simliarity_3D.get_dataloader(gen_normal_path, transform)
        if gen_loader is None:
            print(f"  [Skip] Scale {scale} normal folder is empty")
            continue

        try:
            d_img = evaluator.compute_d_img(real_loader, gen_loader)
            d_feat = evaluator.compute_d_feat(real_loader, gen_loader)
            wh, wc, wm = evaluator.compute_d_pred(real_loader, gen_loader)

            raw_results.append({
                'k': scale, 'd_img': d_img, 'd_feat': d_feat, 'd_pred_tuple': (wh, wc, wm)
            })
            print(f"  -> Scale {scale}: d_img={d_img:.4f}, d_feat={d_feat:.4f}, d_pred_H={wh:.4f}")
        except Exception as e:
            print(f"  [Error] Scale {scale} calculation error: {e}")

    # 3. Normalize and Calculate Sk
    if not raw_results: return None

    def norm_arr(key, idx=None):
        vals = []
        for r in raw_results:
            val = r[key] if idx is None else r[key][idx]
            vals.append(val)
        arr = np.array(vals)
        if np.max(arr) == np.min(arr): return np.zeros_like(arr)
        return (arr - np.min(arr)) / (np.max(arr) - np.min(arr))

    n_d_img = norm_arr('d_img')
    n_d_feat = norm_arr('d_feat')
    n_wh = norm_arr('d_pred_tuple', 0)
    n_wc = norm_arr('d_pred_tuple', 1)
    n_wm = norm_arr('d_pred_tuple', 2)
    n_d_pred = (n_wh + n_wc + n_wm) / 3.0

    S_k = (n_d_img + n_d_feat + n_d_pred) / 3.0

    best_idx = np.argmin(S_k)
    best_k = raw_results[best_idx]['k']

    print("-" * 60)
    print(f"*** Best Scale (k*) Determined: {best_k} (Score: {S_k[best_idx]:.4f}) ***")
    return best_k


def step6_verify_best_scale(best_scale, test_base_dir, model_path):
    print("\n" + "=" * 60)
    print(f"Step 6: Detailed Classification Test for Best Scale ({best_scale})")
    print("=" * 60)

    target_dir = os.path.join(test_base_dir, best_scale)
    output_file = f'results/final_best_scale_{best_scale}_details.txt'

    print(f"Target Directory: {target_dir}")
    print(f"Output File: {output_file}")

    # Instructions for running single classification test
    print("[Info] Please run test_classify_single.py manually or verify via the command below.")
    print(f"Recommended Command: python Auto_eval/test_classify_single.py")
    print(f"(Note: You need to manually update TEST_DIR in test_classify_single.py to: {target_dir})")


# ==========================================
# Main Execution
# ==========================================
def main():
    # Global Configuration
    CLASSIFIER_MODEL = './models/best_model_stage0.pth'
    REAL_NORMAL_PATH = './dataset/HXQ_ZM/0.700/train/normal/'

    # 1. Select Best Model (Strategy: FD + WD)
    best_model_path = step1_select_best_model()

    # 2. Generate Data
    gen_output_root = step2_generate_images(best_model_path)

    # 3. Organize Data
    final_test_root = 'AutoEvalDataGen/HXQ_SPLIT/test_acc/pipeline_test_data/'
    step3_organize_data(gen_output_root, final_test_root)

    # 4. Full Scale Accuracy Test
    step4_test_classify_gen2(final_test_root, CLASSIFIER_MODEL)

    # 5. Determine Best Scale (3D Similarity)
    best_scale = step5_find_best_scale(REAL_NORMAL_PATH, final_test_root, CLASSIFIER_MODEL)

    if best_scale:
        # 6. Detailed Verification
        step6_verify_best_scale(best_scale, final_test_root, CLASSIFIER_MODEL)


if __name__ == "__main__":
    main()