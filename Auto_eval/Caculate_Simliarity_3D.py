import os
import csv
import torch
import torch.nn as nn
import numpy as np
from glob import glob
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from scipy.stats import wasserstein_distance
from scipy.linalg import sqrtm
import torch.nn.functional as F

# ================= 1. Configuration =================
# Path to real normal samples from the target domain (Real Drifted Normal)
PATH_REAL_DRIFT_NORMAL = './dataset/HXQ_ZM/0.500/train/normal/'

# Root directory of generated proxy normal samples (contains subfolders like 1.200, 1.250)
PATH_GEN_ROOT = '../AutoEvalDataGen/HXQ_SPLIT/gen_0_to_0.500_300/normal/'

# Path to your trained model weights
MODEL_PATH = './models/best_model_stage0.pth'

# File path to save the detailed evaluation results
CSV_SAVE_PATH = 'drift_evaluation_results_test2_300.csv'

# Critical Parameters (Must match your training/prediction code)
NUM_CLASSES = 5
IMG_HEIGHT = 256  # Matches your prediction code
IMG_WIDTH = 512  # Matches your prediction code
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
BATCH_SIZE = 16


# ================= 2. Data Loading Helpers =================
class SimpleImageDataset(Dataset):
    def __init__(self, img_paths, transform=None):
        self.img_paths = img_paths
        self.transform = transform

    def __getitem__(self, index):
        path = self.img_paths[index]
        # Must convert to RGB to prevent errors with single-channel images
        img = Image.open(path).convert('RGB')
        if self.transform is not None:
            img = self.transform(img)
        return img

    def __len__(self):
        return len(self.img_paths)


def get_dataloader(path, transform, shuffle=False):
    # Support multiple image formats
    files = glob(os.path.join(path, '*.bmp')) + glob(os.path.join(path, '*.jpg')) + glob(os.path.join(path, '*.png'))
    files.sort()

    # Return None if folder is empty
    if len(files) == 0:
        return None, []

    dataset = SimpleImageDataset(files, transform)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=4), files


# ================= 3. Core Evaluator Class =================
class DriftEvaluator:
    def __init__(self, device):
        self.device = device
        self.inception = self._load_inception()
        self.detection_model = self._load_detection_model()

    def _load_inception(self):
        """Load InceptionV3 for calculating Feature Consistency (d_feat/FID)"""
        print("Loading InceptionV3 for d_feat...")
        model = models.inception_v3(pretrained=True, transform_input=False)
        model.fc = nn.Identity()  # Remove classification head
        model.eval().to(self.device)
        return model

    def _load_detection_model(self):
        """
        [Critical] Load your classification model to compute Model Response Consistency (d_pred).
        The logic must match your prediction script exactly.
        """
        print(f"Loading ResNet18 detection model from {MODEL_PATH}...")
        model = models.resnet18(pretrained=False)
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, NUM_CLASSES)

        try:
            # Load weights
            model.load_state_dict(torch.load(MODEL_PATH, map_location=self.device))
        except FileNotFoundError:
            print(f"Error: Model file {MODEL_PATH} not found. d_pred will be invalid.")
            # Only for debugging, prevents crash

        model.eval().to(self.device)
        return model

    # ---------------- (1) Pixel Consistency d_img ----------------
    # def calculate_mse(imageA, imageB):
    #     """
    #     ������������������������(Mean Squared Error, MSE)
    #     :param imageA: ���������� (numpy array)
    #     :param imageB: ���������� (numpy array)
    #     :return: MSE ��
    #     """
    #     err = np.sum((imageA.astype("float") - imageB.astype("float")) ** 2)
    #     err /= float(imageA.shape[0] * imageA.shape[1])
    #     return err
    # def compute_d_img(self, real_loader, gen_loader):
    #     """
    #     ���������������������������������� PSNR��SSIM �� MSE ������������
    #     :param imagesA: ������ A (list of numpy arrays)
    #     :param imagesB: ������ B (list of numpy arrays)
    #     :return: ���� PSNR��SSIM �� MSE ����������
    #     """
    #     psnr_values = []
    #     ssim_values = []
    #     mse_values = []
    #
    #     for imgA, imgB in zip(imagesA, imagesB):
    #         imgA = cv2.resize(imgA, (512, 256))
    #         imgB = cv2.resize(imgB, (512, 256))
    #         # psnr, ssim = calculate_psnr_ssim(imgA, imgB)
    #         mse = self.calculate_mse(imgA, imgB)
    #         # psnr_values.append(psnr)
    #         # ssim_values.append(ssim)
    #         mse_values.append(mse)
    #
    #     return np.array(psnr_values), np.array(ssim_values), np.array(mse_values)
    def compute_d_img(self, real_loader, gen_loader):
        # Simplified: Calculate distribution difference of MSE between batches
        def get_all_images(loader):
            imgs = []
            for batch in loader:
                imgs.append(batch)
            return torch.cat(imgs, dim=0).to(self.device)

        try:
            real_imgs = get_all_images(real_loader)
            gen_imgs = get_all_images(gen_loader)
        except Exception as e:
            print(f"Error loading images for d_img: {e}")
            return 0.0

        # Random sampling to calculate MSE distribution (avoids OOM)
        n_samples = min(2000, len(real_imgs), len(gen_imgs))

        # P_MSE(Real, Real)
        idx1 = torch.randint(0, len(real_imgs), (n_samples,))
        idx2 = torch.randint(0, len(real_imgs), (n_samples,))


        mse_real_real = torch.mean((real_imgs[idx1] - real_imgs[idx2]) ** 2, dim=[1, 2, 3]).cpu().numpy()

        # P_MSE(Gen, Real)
        idx_gen = torch.randint(0, len(gen_imgs), (n_samples,))
        idx_real = torch.randint(0, len(real_imgs), (n_samples,))
        mse_gen_real = torch.mean((gen_imgs[idx_gen] - real_imgs[idx_real]) ** 2, dim=[1, 2, 3]).cpu().numpy()

        # Calculate Wasserstein distance between the two MSE distributions
        return wasserstein_distance(mse_gen_real, mse_real_real)



    # ---------------- (2) Feature Consistency d_feat (FID) ----------------
    def compute_d_feat(self, real_loader, gen_loader):
        def get_features(loader, model):
            feats = []
            with torch.no_grad():
                for batch in loader:
                    # Inception requires 299x299 input; interpolate to resize
                    batch_resized = F.interpolate(batch.to(self.device), size=(299, 299), mode='bilinear',
                                                  align_corners=False)
                    feat = model(batch_resized)
                    feats.append(feat.cpu().numpy())
            return np.concatenate(feats, axis=0)

        real_feats = get_features(real_loader, self.inception)
        gen_feats = get_features(gen_loader, self.inception)

        # Calculate Mean and Covariance
        mu1, sigma1 = np.mean(real_feats, axis=0), np.cov(real_feats, rowvar=False)
        mu2, sigma2 = np.mean(gen_feats, axis=0), np.cov(gen_feats, rowvar=False)

        # Calculate Fr��chet Distance
        ssdiff = np.sum((mu1 - mu2) ** 2.0)
        covmean = sqrtm(sigma1.dot(sigma2))
        if np.iscomplexobj(covmean): covmean = covmean.real
        fid = ssdiff + np.trace(sigma1 + sigma2 - 2.0 * covmean)
        return fid

    # ---------------- (3) Model Response Consistency d_pred ----------------
    def compute_d_pred(self, real_loader, gen_loader):
        """
        Compute d_pred based on Eq. 3.13: Compare distributions of
        Entropy (H), Max Confidence (Cmax), and Margin (Delta C).
        """

        def get_model_stats(loader, model):
            entropies = []
            max_confs = []
            margins = []

            with torch.no_grad():
                for batch in loader:
                    # Batch is already (256, 512) and Normalized
                    batch = batch.to(self.device)
                    outputs = model(batch)  # (B, NumClasses)
                    probs = F.softmax(outputs, dim=1)  # (B, N)

                    # 1. Prediction Entropy H = -sum(p * log(p))
                    log_probs = torch.log(probs + 1e-10)  # epsilon to prevent log(0)
                    entropy = -torch.sum(probs * log_probs, dim=1)
                    entropies.append(entropy.cpu().numpy())

                    # 2. Max Confidence (C_max) & 3. Margin (Delta C)
                    # Get Top-2 probabilities
                    top2_vals, _ = torch.topk(probs, k=2, dim=1)

                    # C_max = p_top1
                    max_c = top2_vals[:, 0]

                    # Margin = p_top1 - p_top2
                    if probs.shape[1] > 1:
                        margin = top2_vals[:, 0] - top2_vals[:, 1]
                    else:
                        margin = torch.zeros_like(max_c)

                    max_confs.append(max_c.cpu().numpy())
                    margins.append(margin.cpu().numpy())

            return np.concatenate(entropies), np.concatenate(max_confs), np.concatenate(margins)

        print("   Calculating d_pred stats for Real data...")
        h_real, c_real, m_real = get_model_stats(real_loader, self.detection_model)

        print("   Calculating d_pred stats for Generated data...")
        h_gen, c_gen, m_gen = get_model_stats(gen_loader, self.detection_model)

        # Calculate Wasserstein distance for each statistic
        w_h = wasserstein_distance(h_gen, h_real)
        w_c = wasserstein_distance(c_gen, c_real)
        w_m = wasserstein_distance(m_gen, m_real)

        return w_h, w_c, w_m


# ================= 4. Main Process =================
def main():
    # [Critical] Preprocessing must match your prediction code exactly
    # Resize((256, 512)) + Normalize
    transform = transforms.Compose([
        transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    evaluator = DriftEvaluator(DEVICE)

    # Load Real Data
    print(f"Loading Real Data from {PATH_REAL_DRIFT_NORMAL} ...")
    real_loader, _ = get_dataloader(PATH_REAL_DRIFT_NORMAL, transform)
    if real_loader is None:
        print("Error: Real dataset is empty.")
        return

    # Iterate through generated folders (e.g., 1.200, 1.250)
    sub_dirs = glob(os.path.join(PATH_GEN_ROOT, '*'))
    sub_dirs = [d for d in sub_dirs if os.path.isdir(d)]
    sub_dirs.sort()

    results = []

    for gen_path in sub_dirs:
        k_val = os.path.basename(gen_path)
        print(f"\nEvaluating Scale k = {k_val} ...")

        gen_loader, _ = get_dataloader(gen_path, transform)
        if gen_loader is None:
            continue

        # Compute Distances
        d_img_raw = evaluator.compute_d_img(real_loader, gen_loader)
        d_feat_raw = evaluator.compute_d_feat(real_loader, gen_loader)
        wh, wc, wm = evaluator.compute_d_pred(real_loader, gen_loader)

        # Store raw results (normalize later)
        results.append({
            'k': k_val,
            'd_img': d_img_raw,
            'd_feat': d_feat_raw,
            'd_pred_raw': (wh, wc, wm)
        })

    if not results:
        print("No results generated.")
        return

    # ---------------- Normalization and Final Score Calculation ----------------
    # Helper to extract metric arrays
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

    # Min-Max Normalization function
    def normalize(arr):
        if np.max(arr) == np.min(arr): return np.zeros_like(arr)
        return (arr - np.min(arr)) / (np.max(arr) - np.min(arr))

    norm_d_img = normalize(d_img_arr)
    norm_d_feat = normalize(d_feat_arr)

    # Process d_pred components
    norm_wh = normalize(wh_arr)
    norm_wc = normalize(wc_arr)
    norm_wm = normalize(wm_arr)

    # Formula 3.13 logic: d_pred = N( 1/3 * (N(H) + N(C) + N(M)) )
    d_pred_combined = (norm_wh + norm_wc + norm_wm) / 3.0
    norm_d_pred = normalize(d_pred_combined)

    # Calculate final S_k
    # Weights assumed to be equal (1/3 each)
    S_k = (1 / 3) * norm_d_img + (1 / 3) * norm_d_feat + (1 / 3) * norm_d_pred

    best_idx = np.argmin(S_k)

    # ---------------- Saving Results to CSV ----------------
    print(f"\nSaving detailed results to {CSV_SAVE_PATH} ...")

    with open(CSV_SAVE_PATH, 'w', newline='') as f:
        writer = csv.writer(f)

        # 1. Write Header
        header = [
            'Scale (k)',
            'Final Score (S_k)',
            'Is Best?',
            'd_img (Raw)', 'd_img (Norm)',
            'd_feat (Raw)', 'd_feat (Norm)',
            'd_pred (Final Norm)',
            'd_pred_H (Raw Entropy)',
            'd_pred_C (Raw Conf)',
            'd_pred_M (Raw Margin)'
        ]
        writer.writerow(header)

        # 2. Write Data Rows
        for i, r in enumerate(results):
            is_best = "Yes" if i == best_idx else "No"
            raw_wh = r['d_pred_raw'][0]
            raw_wc = r['d_pred_raw'][1]
            raw_wm = r['d_pred_raw'][2]

            row = [
                r['k'],
                f"{S_k[i]:.6f}",
                is_best,
                f"{r['d_img']:.6f}",
                f"{norm_d_img[i]:.6f}",
                f"{r['d_feat']:.6f}",
                f"{norm_d_feat[i]:.6f}",
                f"{norm_d_pred[i]:.6f}",
                f"{raw_wh:.6f}",
                f"{raw_wc:.6f}",
                f"{raw_wm:.6f}"
            ]
            writer.writerow(row)

    print(f"Successfully saved results to: {os.path.abspath(CSV_SAVE_PATH)}")

    # ---------------- Output Console Summary ----------------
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