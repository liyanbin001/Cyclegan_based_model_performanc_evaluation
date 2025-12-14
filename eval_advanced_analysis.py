import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy import linalg
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import functools

# === �������� CycleGAN ���������� ===
# �������� models.networks �������������� define_G
try:
    from models.networks import define_G
except ImportError:
    print("Error: models.networks not found. Please ensure the path is correct.")
    exit()

# ================= 1. Configuration Area =================
Stage = '0.700'
Stage1 = 0.700
DIR_REAL_A = f'./Auto_eval/dataset/HXQ_SPLIT/{Stage}/test'  # Real Target (GT)
DIR_REAL_B = './Auto_eval/dataset/HXQ_SPLIT/Stage0/test'  # Real Source (Input)

CHECKPOINT_DIR = f'./checkpoints/HXQZM_0_{Stage1}_cyclegan'
YOUR_CLASSIFIER_PATH = './Auto_eval/models/best_model_stage0.pth'

RESULT_SAVE_DIR = './evaluation_results_CycleGAN_Standard'
os.makedirs(RESULT_SAVE_DIR, exist_ok=True)
LOG_FILE_PATH = os.path.join(RESULT_SAVE_DIR, f'log_Standard_CycleGAN_{Stage}_Aligned.txt')

NORMAL_CLASS_NAME = 'normal'

NUM_CLASSES = 5
BATCH_SIZE = 32
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# CycleGAN Config (Standard ResNet 9Blocks)
INPUT_NC = 3
OUTPUT_NC = 3
NGF = 64
NET_G = 'resnet_9blocks'
NORM = 'instance'
NO_DROPOUT = True
INIT_TYPE = 'normal'
INIT_GAIN = 0.02
GPU_IDS = [0]


# ================= 2. Feature Extractor & FID =================
# Standard InceptionV3 for FID
class InceptionV3FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        inception = models.inception_v3(pretrained=True, transform_input=False)
        self.blocks = nn.Sequential(
            inception.Conv2d_1a_3x3, inception.Conv2d_2a_3x3, inception.Conv2d_2b_3x3,
            inception.maxpool1, inception.Conv2d_3b_1x1, inception.Conv2d_4a_3x3,
            inception.maxpool2, inception.Mixed_5b, inception.Mixed_5c,
            inception.Mixed_5d, inception.Mixed_6a, inception.Mixed_6b,
            inception.Mixed_6c, inception.Mixed_6d, inception.Mixed_6e,
            inception.Mixed_7a, inception.Mixed_7b, inception.Mixed_7c,
            inception.avgpool
        )
        self.eval()

    def forward(self, x):
        if x.shape[2] != 299 or x.shape[3] != 299:
            x = F.interpolate(x, size=(299, 299), mode='bilinear', align_corners=False)
        x = self.blocks(x)
        return x.view(x.shape[0], -1)


def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)

    assert mu1.shape == mu2.shape
    assert sigma1.shape == sigma2.shape

    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

    if np.iscomplexobj(covmean):
        if not np.isclose(np.diagonal(covmean).imag, 0, atol=1e-3).all():
            return np.float64(np.nan)
        covmean = covmean.real

    tr_covmean = np.trace(covmean)
    return (diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean)


def get_inception_statistics(model, data_loader, device, net_G=None, process_gan=False):
    model.eval()
    if net_G: net_G.eval()
    features = []
    with torch.no_grad():
        for imgs, _ in data_loader:
            imgs = imgs.to(device)
            if process_gan and net_G is not None:
                # GAN Input: [0,1] -> [-1,1]
                input_gan = (imgs - 0.5) / 0.5
                fake_imgs = net_G(input_gan)

                # FID Calculation usually expects [0,1] normalized stats or specific mean/std
                # Here we map [-1, 1] back to Inception input format
                fake_imgs = (fake_imgs * 0.5) + 0.5
                fake_imgs = torch.clamp(fake_imgs, 0, 1)

                # Normalize for Inception
                mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
                std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
                fake_imgs = (fake_imgs - mean) / std

                feat = model(fake_imgs)
            else:
                # Real Images
                mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
                std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
                imgs_norm = (imgs - mean) / std
                feat = model(imgs_norm)

            features.append(feat.cpu().numpy())
    features = np.concatenate(features, axis=0)
    mu = np.mean(features, axis=0)
    sigma = np.cov(features, rowvar=False)
    return mu, sigma


# ================= 3. Helpers =================
def get_transforms():
    return transforms.Compose([
        transforms.Resize((256, 512)),
        transforms.ToTensor(),
    ])


def load_pretrained_classifier(path):
    print(f"\n[Classifier] Loading: {path}")
    model = models.resnet18(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    if not os.path.exists(path): raise FileNotFoundError(path)
    state_dict = torch.load(path, map_location=DEVICE)
    new_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(new_state_dict)
    model.to(DEVICE)
    model.eval()
    return model


def get_filtered_loader(root_dir, target_class_name, transform, batch_size):
    dataset = datasets.ImageFolder(root_dir, transform=transform)
    if target_class_name not in dataset.class_to_idx:
        raise ValueError(f"Class '{target_class_name}' not found in {root_dir}")
    target_idx = dataset.class_to_idx[target_class_name]
    indices = [i for i, label in enumerate(dataset.targets) if label == target_idx]
    if len(indices) == 0: raise ValueError(f"No images found for class '{target_class_name}'")
    subset = torch.utils.data.Subset(dataset, indices)
    return DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=4)


# ================= 4. Core Logic: Quantization Simulation =================

def simulate_uint8_quantization_floor(tensor_gan):
    """
    [Precise Alignment]
    Simulates: tensor2im -> Save (uint8) -> Load -> ToTensor
    Logic: (-1,1) -> (0,255) -> Floor (Truncate) -> (0,1)
    This matches `numpy.astype(np.uint8)` behavior exactly.
    """
    # 1. Denormalize (-1, 1) -> (0, 1)
    img_0_1 = (tensor_gan * 0.5) + 0.5

    # 2. Clamp
    img_0_1 = torch.clamp(img_0_1, 0, 1)

    # 3. Scale to 255
    scaled = img_0_1 * 255.0

    # 4. Floor (Critical! Rounding causes mismatch with astype)
    img_uint8 = torch.floor(scaled).byte()

    # 5. Back to float (0-1)
    img_float = img_uint8.float() / 255.0

    return img_float


def calculate_accuracy(model, loader, device, net_G=None, process_gan=False, emulate_save=True):
    """
    Calculate accuracy for Standard CycleGAN.
    Args:
        emulate_save (bool): If True, strictly simulates precision loss during image saving.
    """
    model.eval()
    if net_G: net_G.eval()
    correct = 0
    total = 0

    # ImageNet Stats
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)

            if process_gan and net_G:
                # 1. GAN Input: [0,1] -> [-1,1]
                input_gan = (imgs - 0.5) / 0.5

                # 2. Generate (Standard CycleGAN takes only input)
                fake_raw = net_G(input_gan)

                if emulate_save:
                    # 3. Simulate Quantization Loss (Floor)
                    fake_simulated = simulate_uint8_quantization_floor(fake_raw)
                    # 4. Normalize for Classifier
                    input_cls = (fake_simulated - mean) / std
                else:
                    # Old high-precision way
                    fake_0_1 = (fake_raw * 0.5) + 0.5
                    fake_0_1 = torch.clamp(fake_0_1, 0, 1)
                    input_cls = (fake_0_1 - mean) / std

            else:
                # Real Path
                input_cls = (imgs - mean) / std

            # Predict
            out = model(input_cls)
            _, pred = torch.max(out, 1)
            total += labels.size(0)
            correct += (pred == labels).sum().item()

    if total == 0: return 0.0
    return 100.0 * correct / total


# ================= 5. Main Loop =================

def main():
    common_trans = get_transforms()

    # 1. Prepare Datasets
    print("[Data] Loading Datasets...")
    loader_A_full = DataLoader(datasets.ImageFolder(DIR_REAL_A, transform=common_trans), batch_size=BATCH_SIZE,
                               shuffle=False, num_workers=4)
    loader_B_full = DataLoader(datasets.ImageFolder(DIR_REAL_B, transform=common_trans), batch_size=BATCH_SIZE,
                               shuffle=False, num_workers=4)
    loader_A_normal = get_filtered_loader(DIR_REAL_A, NORMAL_CLASS_NAME, common_trans, BATCH_SIZE)
    loader_B_normal = get_filtered_loader(DIR_REAL_B, NORMAL_CLASS_NAME, common_trans, BATCH_SIZE)

    # 2. Load Models
    classifier = load_pretrained_classifier(YOUR_CLASSIFIER_PATH)
    print("\n[Inception] Loading InceptionV3...")
    inception_model = InceptionV3FeatureExtractor().to(DEVICE)

    # 3. Real Baselines
    print("\n[Benchmark] Calculating Real Baselines...")
    real_acc_all = calculate_accuracy(classifier, loader_A_full, DEVICE)
    print(f" >> Real ACC (All Classes): {real_acc_all:.2f}%")
    real_acc_normal = calculate_accuracy(classifier, loader_A_normal, DEVICE)
    print(f" >> Real ACC (Normal Only): {real_acc_normal:.2f}%")

    print("\n[FID] Calculating Real Normal statistics...")
    mu_real, sigma_real = get_inception_statistics(inception_model, loader_A_normal, DEVICE)

    # 4. Initialize Generator
    net_G = define_G(INPUT_NC, OUTPUT_NC, NGF, NET_G, NORM,
                     not NO_DROPOUT, INIT_TYPE, INIT_GAIN, GPU_IDS)
    net_G.to(DEVICE)

    # 5. Checkpoints Loop
    ckpt_files = [f for f in os.listdir(CHECKPOINT_DIR) if f.endswith('_net_G_A.pth') and f.split('_')[0].isdigit()]
    ckpt_files.sort(key=lambda x: int(x.split('_')[0]))

    print(f"\n[Evaluation] Processing {len(ckpt_files)} checkpoints with Precise Alignment...")
    results = []

    # Init Log
    with open(LOG_FILE_PATH, 'w') as f:
        f.write(f"Evaluation Mode: Standard CycleGAN with Precise Quantization Alignment\n")
        f.write(f"Real Baseline ACC (All): {real_acc_all:.2f}%\n")
        f.write(f"Real Baseline ACC (Normal): {real_acc_normal:.2f}%\n")
        f.write("-" * 65 + "\n")
        f.write(f"{'Epoch':<6} | {'ACC(All)':<10} | {'ACC(Norm)':<10} | {'FID(Norm)':<10}\n")
        f.write("-" * 65 + "\n")

    for ckpt_name in ckpt_files:
        epoch = int(ckpt_name.split('_')[0])
        ckpt_path = os.path.join(CHECKPOINT_DIR, ckpt_name)

        # Load Weights
        state_dict = torch.load(ckpt_path, map_location=DEVICE)
        if hasattr(state_dict, '_metadata'): del state_dict._metadata
        try:
            net_G.load_state_dict(state_dict)
        except RuntimeError:
            if isinstance(net_G, nn.DataParallel):
                net_G.module.load_state_dict(state_dict)
            else:
                net_G.load_state_dict({k.replace('module.', ''): v for k, v in state_dict.items()})

        # --- Metric 1: Fake ACC (All Classes) ---
        # Fixed: Removed direction/scale params, added emulate_save=True
        fake_acc_all = calculate_accuracy(classifier, loader_B_full, DEVICE, net_G,
                                          process_gan=True, emulate_save=True)

        # --- Metric 2: Fake ACC (Normal Only) ---
        fake_acc_normal = calculate_accuracy(classifier, loader_B_normal, DEVICE, net_G,
                                             process_gan=True, emulate_save=True)

        # --- Metric 3: FID (Normal Only) ---
        mu_fake, sigma_fake = get_inception_statistics(inception_model, loader_B_normal, DEVICE, net_G,
                                                       process_gan=True)
        curr_fid = calculate_frechet_distance(mu_real, sigma_real, mu_fake, sigma_fake)

        print(
            f" >> Epoch {epoch:<3} | ACC(All): {fake_acc_all:.2f}% | ACC(Norm): {fake_acc_normal:.2f}% | FID: {curr_fid:.2f}")
        results.append((epoch, fake_acc_all, fake_acc_normal, curr_fid))

        with open(LOG_FILE_PATH, 'a') as f:
            f.write(f"{epoch:<6} | {fake_acc_all:<10.2f} | {fake_acc_normal:<10.2f} | {curr_fid:<10.4f}\n")

    # 6. Plotting
    epochs = [r[0] for r in results]
    acc_alls = [r[1] for r in results]
    acc_norms = [r[2] for r in results]
    fids = [r[3] for r in results]

    fig, ax1 = plt.figure(figsize=(14, 8)), plt.gca()

    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Accuracy (%)', color='black', fontsize=12)
    l1, = ax1.plot(epochs, acc_alls, color='tab:red', marker='o', label='Fake ACC (All)')
    l2 = ax1.axhline(y=real_acc_all, color='tab:red', linestyle='--', alpha=0.6, label='Real Base (All)')
    l3, = ax1.plot(epochs, acc_norms, color='tab:orange', marker='^', label='Fake ACC (Normal)')
    l4 = ax1.axhline(y=real_acc_normal, color='tab:orange', linestyle='--', alpha=0.6, label='Real Base (Norm)')

    ax2 = ax1.twinx()
    ax2.set_ylabel('FID Score', color='tab:blue', fontsize=12)
    l5, = ax2.plot(epochs, fids, color='tab:blue', marker='s', linestyle=':', label='FID')

    lines = [l1, l2, l3, l4, l5]
    labels = [l.get_label() for l in lines]
    plt.legend(lines, labels, loc='upper center', bbox_to_anchor=(0.5, 1.12), ncol=3)
    plt.title(f'Standard CycleGAN Analysis (Aligned Precision)\nStage {Stage}', y=1.15)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    save_path = os.path.join(RESULT_SAVE_DIR, f'Standard_Analysis_{Stage}_Aligned.png')
    plt.savefig(save_path)
    print(f"\nAnalysis Completed. Plot saved to {save_path}")


if __name__ == '__main__':
    main()