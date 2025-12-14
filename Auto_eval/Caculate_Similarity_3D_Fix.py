import os
import csv
import torch
import torch.nn as nn
import numpy as np
import cv2
import random
from glob import glob
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from scipy.stats import wasserstein_distance
from scipy.linalg import sqrtm
import torch.nn.functional as F
from sklearn.model_selection import train_test_split  # Key library to replicate Code 1 logic

# ================= 1. Configuration =================
# Path to real normal samples (Target Domain Normal Samples)
PATH_REAL_DRIFT_NORMAL = './dataset/HXQ_ZM/0.500/test/normal/'
# Root directory of generated proxy samples (contains subfolders like 1.200, 1.250...)
PATH_GEN_ROOT = '../AutoEvalDataGen/HXQ_SPLIT/gen_0_to_0.500_400/normal/'
# Path to model weights
MODEL_PATH = './models/best_model_stage0.pth'
# Path to save results CSV
CSV_SAVE_PATH = './ablation_result/drift_evaluation_results_trend_fixed_400_1.2.csv'

# Parameters
NUM_CLASSES = 5
IMG_HEIGHT = 256
IMG_WIDTH = 512
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
BATCH_SIZE = 16


# ================= 2. Code 1 Style Helpers (OpenCV) =================
def load_images_from_folder_opencv(folder):
    """
    Load image list using OpenCV (0-255 range, BGR converted to RGB).
    """
    images = []
    exts = ['*.bmp', '*.jpg', '*.png', '*.jpeg']
    files = []
    for ext in exts:
        files.extend(glob(os.path.join(folder, ext)))
    files.sort()

    print(f"  [OpenCV] Loading {len(files)} images from {folder}...")
    for img_path in files:
        img = cv2.imread(img_path)
        if img is not None:
            # BGR -> RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            # Resize
            img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
            images.append(img)
    return images


def calculate_mse_opencv(imageA, imageB):
    """
    Code 1 Style: MSE calculation formula (0-255 range, Summation formula).
    This yields larger values (e.g., 2000-5000), making it more sensitive to minute changes.
    """
    # Ensure conversion to float to prevent overflow
    err = np.sum((imageA.astype("float") - imageB.astype("float")) ** 2)
    err /= float(imageA.shape[0] * imageA.shape[1])
    return err


def calculate_mse_distribution_opencv(imagesA, imagesB):
    """
    Calculate the list of MSE distribution between two groups of images.
    Corresponds to 'calculate_metrics_distribution' in Code 1.
    """
    mse_values = []
    # Use zip for pairing (Logic from Code 1)
    # Note: Zip aligns with the shortest list, consistent with Code 1
    for imgA, imgB in zip(imagesA, imagesB):
        mse = calculate_mse_opencv(imgA, imgB)
        mse_values.append(mse)
    return np.array(mse_values)


# ================= 3. PyTorch Data Loading (For Deep Models) =================
class SimpleImageDataset(Dataset):
    def __init__(self, img_paths, transform=None):
        self.img_paths = img_paths
        self.transform = transform

    def __getitem__(self, index):
        path = self.img_paths[index]
        img = Image.open(path).convert('RGB')
        if self.transform is not None:
            img = self.transform(img)
        return img

    def __len__(self):
        return len(self.img_paths)


def get_torch_dataloader(path, transform):
    files = glob(os.path.join(path, '*.bmp')) + glob(os.path.join(path, '*.jpg')) + glob(os.path.join(path, '*.png'))
    files.sort()
    if len(files) == 0: return None, []
    dataset = SimpleImageDataset(files, transform)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4), files


# ================= 4. Evaluator Class =================
class DriftEvaluator:
    def __init__(self, device):
        self.device = device
        self.inception = self._load_inception()
        self.detection_model = self._load_detection_model()

        # [Core Modification] Used to store the fixed baseline of real data
        self.real_control = []  # Real1
        self.real_ref = []  # Real2
        self.baseline_mse_dist = None  # MSE(Real1, Real2)

    def _load_inception(self):
        print("Loading InceptionV3 for d_feat...")
        model = models.inception_v3(pretrained=True, transform_input=False)
        model.fc = nn.Identity()
        model.eval().to(self.device)
        return model

    def _load_detection_model(self):
        print(f"Loading ResNet18 detection model from {MODEL_PATH}...")
        model = models.resnet18(pretrained=False)
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, NUM_CLASSES)
        try:
            model.load_state_dict(torch.load(MODEL_PATH, map_location=self.device))
        except FileNotFoundError:
            print(f"Error: Model file not found.")
        model.eval().to(self.device)
        return model

    # ---------------- (1) Pixel Consistency d_img (FIXED TREND) ----------------
    def set_real_baseline_opencv(self, real_imgs_full):
        """
        [Critical Step] Initialize Baseline.
        Simulates Code 1: train_test_split(..., random_state=42)
        """
        print("\n[Baseline] Splitting Real Data and calculating Fixed Baseline Distribution...")

        # 1. Fixed Split
        # This ensures self.real_ref (Real2) remains absolutely constant throughout the lifecycle.
        self.real_control, self.real_ref = train_test_split(
            real_imgs_full, test_size=0.5, random_state=42
        )

        # 2. Calculate Baseline Distribution (Real1 vs Real2)
        # Corresponds to 'another_mse_dist' in Code 1
        self.baseline_mse_dist = calculate_mse_distribution_opencv(self.real_control, self.real_ref)
        print(f"[Baseline] Baseline (Real vs Real) computed. Mean MSE: {np.mean(self.baseline_mse_dist):.2f}")

    def compute_d_img_fixed_trend(self, gen_imgs_opencv):
        """
        Compute d_img.
        Logic: Wasserstein( MSE(Gen, Real2), MSE(Real1, Real2) )
        """
        if self.baseline_mse_dist is None:
            raise ValueError("Run set_real_baseline_opencv first!")

        # 1. Calculate distribution of current Gen vs Real_Ref (Real2)
        # Corresponds to 'mse_dist = calculate_metrics_distribution(images_drift_fake, images_drift_real2)' in Code 1
        current_mse_dist = calculate_mse_distribution_opencv(gen_imgs_opencv, self.real_ref)

        # 2. Compute Wasserstein Distance
        # Corresponds to 'mse_wd = compute_wasserstein_distance(mse_dist, another_mse_dist)' in Code 1
        wd = wasserstein_distance(current_mse_dist, self.baseline_mse_dist)

        return wd

    # ---------------- (2) Feature Consistency d_feat (FID) ----------------
    def compute_d_feat(self, real_loader, gen_loader):
        def get_features(loader, model):
            feats = []
            with torch.no_grad():
                for batch in loader:
                    batch_resized = F.interpolate(batch.to(self.device), size=(299, 299), mode='bilinear',
                                                  align_corners=False)
                    feat = model(batch_resized)
                    feats.append(feat.cpu().numpy())
            return np.concatenate(feats, axis=0)

        real_feats = get_features(real_loader, self.inception)
        gen_feats = get_features(gen_loader, self.inception)

        mu1, sigma1 = np.mean(real_feats, axis=0), np.cov(real_feats, rowvar=False)
        mu2, sigma2 = np.mean(gen_feats, axis=0), np.cov(gen_feats, rowvar=False)
        ssdiff = np.sum((mu1 - mu2) ** 2.0)
        covmean = sqrtm(sigma1.dot(sigma2))
        if np.iscomplexobj(covmean): covmean = covmean.real
        fid = ssdiff + np.trace(sigma1 + sigma2 - 2.0 * covmean)
        return fid

    # ---------------- (3) Model Response Consistency d_pred ----------------
    def compute_d_pred(self, real_loader, gen_loader):
        def get_model_stats(loader, model):
            entropies, max_confs, margins = [], [], []
            with torch.no_grad():
                for batch in loader:
                    batch = batch.to(self.device)
                    outputs = model(batch)
                    probs = F.softmax(outputs, dim=1)

                    log_probs = torch.log(probs + 1e-10)
                    entropy = -torch.sum(probs * log_probs, dim=1)
                    entropies.append(entropy.cpu().numpy())

                    top2_vals, _ = torch.topk(probs, k=2, dim=1)
                    max_c = top2_vals[:, 0]
                    margin = top2_vals[:, 0] - top2_vals[:, 1] if probs.shape[1] > 1 else torch.zeros_like(max_c)

                    max_confs.append(max_c.cpu().numpy())
                    margins.append(margin.cpu().numpy())
            return np.concatenate(entropies), np.concatenate(max_confs), np.concatenate(margins)

        h_real, c_real, m_real = get_model_stats(real_loader, self.detection_model)
        h_gen, c_gen, m_gen = get_model_stats(gen_loader, self.detection_model)

        w_h = wasserstein_distance(h_gen, h_real)
        w_c = wasserstein_distance(c_gen, c_real)
        w_m = wasserstein_distance(m_gen, m_real)
        return w_h, w_c, w_m


# ================= 5. Main Process =================
def main():
    # PyTorch Transform (Only used for d_feat and d_pred)
    transform = transforms.Compose([
        transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    evaluator = DriftEvaluator(DEVICE)

    # ----------------------------------------------------
    # 1. Prepare Real Data (OpenCV data for d_img, DataLoader for others)
    # ----------------------------------------------------
    print(f"Loading Real Data from {PATH_REAL_DRIFT_NORMAL} ...")

    # [A] Load full Real images (OpenCV format)
    real_imgs_opencv_full = load_images_from_folder_opencv(PATH_REAL_DRIFT_NORMAL)

    # [B] Set Fixed Baseline (Critical for generating clear trends!)
    if not real_imgs_opencv_full:
        print("Error: Real dataset is empty.")
        return
    evaluator.set_real_baseline_opencv(real_imgs_opencv_full)

    # [C] PyTorch Loader
    real_loader, _ = get_torch_dataloader(PATH_REAL_DRIFT_NORMAL, transform)
    if real_loader is None: return

    # ----------------------------------------------------
    # 2. Iterate through generated data directories
    # ----------------------------------------------------
    sub_dirs = glob(os.path.join(PATH_GEN_ROOT, '*'))
    sub_dirs = [d for d in sub_dirs if os.path.isdir(d)]
    sub_dirs.sort()

    results = []

    for gen_path in sub_dirs:
        k_val = os.path.basename(gen_path)
        print(f"\nEvaluating Scale k = {k_val} ...")

        # Load Gen Data
        gen_imgs_opencv = load_images_from_folder_opencv(gen_path)
        gen_loader, _ = get_torch_dataloader(gen_path, transform)

        if not gen_imgs_opencv or gen_loader is None:
            continue

        # --- Metric Calculation ---

        # A. d_img (MSE WD) - Now using fixed trend logic
        print("  Calculating d_img (Fixed Baseline OpenCV Style)...")
        d_img_raw = evaluator.compute_d_img_fixed_trend(gen_imgs_opencv)
        print(f"  -> Raw d_img: {d_img_raw:.4f}")

        # B. d_feat (FID)
        print("  Calculating d_feat (FID)...")
        d_feat_raw = evaluator.compute_d_feat(real_loader, gen_loader)

        # C. d_pred
        print("  Calculating d_pred...")
        wh, wc, wm = evaluator.compute_d_pred(real_loader, gen_loader)

        results.append({
            'k': k_val,
            'd_img': d_img_raw,
            'd_feat': d_feat_raw,
            'd_pred_raw': (wh, wc, wm)
        })

    # ----------------------------------------------------
    # 3. Normalization and Saving Results
    # ----------------------------------------------------
    if not results: return

    def extract_metric(key, sub_idx=None):
        if sub_idx is None:
            return np.array([r[key] for r in results])
        else:
            return np.array([r[key][sub_idx] for r in results])

    d_img_arr = extract_metric('d_img')
    d_feat_arr = extract_metric('d_feat')
    wh_arr = extract_metric('d_pred_raw', 0)
    wc_arr = extract_metric('d_pred_raw', 1)
    wm_arr = extract_metric('d_pred_raw', 2)

    def normalize(arr):
        if np.max(arr) == np.min(arr): return np.zeros_like(arr)
        return (arr - np.min(arr)) / (np.max(arr) - np.min(arr))

    # Normalize all metrics
    norm_d_img = normalize(d_img_arr)
    norm_d_feat = normalize(d_feat_arr)
    norm_wh = normalize(wh_arr)
    norm_wc = normalize(wc_arr)
    norm_wm = normalize(wm_arr)

    # Combine d_pred
    norm_d_pred = normalize((norm_wh + norm_wc + norm_wm) / 3.0)

    # Final Score S_k
    S_k = (1 / 3) * norm_d_img + (1 / 3) * norm_d_feat + (1 / 3) * norm_d_pred
    best_idx = np.argmin(S_k)

    print(f"\nSaving detailed results to {CSV_SAVE_PATH} ...")
    with open(CSV_SAVE_PATH, 'w', newline='') as f:
        writer = csv.writer(f)
        header = ['Scale (k)', 'Final Score (S_k)', 'Is Best?',
                  'd_img (Raw)', 'd_img (Norm)',
                  'd_feat (Raw)', 'd_feat (Norm)',
                  'd_pred (Norm)']
        writer.writerow(header)
        for i, r in enumerate(results):
            is_best = "Yes" if i == best_idx else "No"
            row = [
                r['k'], f"{S_k[i]:.6f}", is_best,
                f"{r['d_img']:.6f}", f"{norm_d_img[i]:.6f}",
                f"{r['d_feat']:.6f}", f"{norm_d_feat[i]:.6f}",
                f"{norm_d_pred[i]:.6f}"
            ]
            writer.writerow(row)

    # Print Summary
    print("\n" + "=" * 80)
    print(f"{'Scale':<10} | {'S_k':<8} | {'d_img(N)':<10} | {'d_feat(N)':<10} | {'d_pred(N)':<10}")
    print("-" * 80)
    for i, r in enumerate(results):
        mark = "(*)" if i == best_idx else ""
        print(
            f"{r['k']:<10} | {S_k[i]:.4f} {mark:<3} | {norm_d_img[i]:.4f}     | {norm_d_feat[i]:.4f}     | {norm_d_pred[i]:.4f}")

    print(f"\nRecommended k*: {results[best_idx]['k']}")


if __name__ == "__main__":
    main()
