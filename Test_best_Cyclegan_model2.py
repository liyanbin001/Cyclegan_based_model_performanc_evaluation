import os
import shutil
import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from PIL import Image
from glob import glob
import numpy as np
import scipy.stats
import torch.nn.functional as F

# ==========================================
# 0. Dependency Check
# ==========================================
try:
    from models.networks import define_G
except ImportError:
    print("Error: models or data_loader_ours not found. Please run from project root.")

# ==========================================
# 1. Configuration
# ==========================================
CONFIG = {
    'gpu_ids': '0',
    'cls_model_path': './Auto_eval/models/best_model_RSDD_stage_4.pth',
    'ckpt_dir': './checkpoints/Rsdd3_cyclegan_disque_youhua1_idt_que_256_0.5_0.01_0.5',
    'source_root': '/home/liweifeng/PycharmProjects/Datasets/RSDD_stage/4/test/',
    'target_root': '/home/liweifeng/PycharmProjects/Datasets/RSDD_stage/3/test/',
    'temp_save_dir': 'temp_gen_overwrite_buffer',
    'result_txt': './evaluation_results_cyclegan_Rsdd3_cyclegan_disque_youhua1_idt_que_256_0.5_0.01_0.5',
    'num_classes': 2,
    'batch_size_cls': 32,
    # Index of the 'Normal' class to calculate specific W-distance for (Auto-detected later)
    'normal_class_name': 'normal'
}

# CONFIG = {
#     'gpu_ids': '0',
#     'cls_model_path': './Auto_eval/models/best_model_stage0.pth',
#     'ckpt_dir': './checkpoints/HXQZM_0_0.3_cyclegan_disque_youhua1_idt_que_256_lam_feat_0.01_idt_1.0',
#     'source_root': './Auto_eval/dataset/HXQ_SPLIT/Stage0/test2/',
#     'target_root': './Auto_eval/dataset/HXQ_SPLIT/0.300/test',
#     'temp_save_dir': 'temp_gen_overwrite_buffer',
#     'result_txt': './evaluation_results_cyclegan_0.3_with_metrics_disque_youhua1_idt_que_256_lam_feat_0.01_idt_1.0_test2.txt',
#     'num_classes': 5,
#     'batch_size_cls': 32,
#     # Index of the 'Normal' class to calculate specific W-distance for (Auto-detected later)
#     'normal_class_name': 'normal'
# }

CLASSES = sorted(
    [d for d in os.listdir(CONFIG['source_root']) if os.path.isdir(os.path.join(CONFIG['source_root'], d))])
print(f"Detected Classes: {CLASSES}")


# ==========================================
# 2. Model Loading
# ==========================================

class FeatureExtractorResNet(nn.Module):
    """Wrapper to extract both Features (512-dim) and Logits"""

    def __init__(self, original_model):
        super(FeatureExtractorResNet, self).__init__()
        self.features = nn.Sequential(*list(original_model.children())[:-1])  # All layers except FC
        self.fc = original_model.fc

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        features = x
        logits = self.fc(x)
        return features, logits


def load_classifier(model_path, num_classes, device):
    """Load ResNet18 Classifier and wrap it for feature extraction"""
    print(f"Loading classifier from {model_path}...")
    model = models.resnet18(pretrained=False)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)

    state_dict = torch.load(model_path, map_location=device)
    new_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(new_state_dict)

    # Wrap model to return features
    model = FeatureExtractorResNet(model)
    model.to(device)
    model.eval()
    return model


def load_generator(ckpt_path, device):
    """Load CycleGAN Generator"""
    INPUT_NC = 3;
    OUTPUT_NC = 3;
    NGF = 64;
    NET_G = 'resnet_9blocks'
    NORM = 'instance';
    NO_DROPOUT = True;
    INIT_TYPE = 'normal';
    INIT_GAIN = 0.02;
    GPU_IDS = [0]

    net_G = define_G(INPUT_NC, OUTPUT_NC, NGF, NET_G, NORM, not NO_DROPOUT, INIT_TYPE, INIT_GAIN, GPU_IDS)

    state_dict = torch.load(ckpt_path, map_location=device)
    is_model_parallel = isinstance(net_G, torch.nn.DataParallel)
    new_state_dict = {}
    for k, v in state_dict.items():
        if is_model_parallel and not k.startswith('module.'):
            name = 'module.' + k
        elif not is_model_parallel and k.startswith('module.'):
            name = k.replace('module.', '')
        else:
            name = k
        new_state_dict[name] = v

    net_G.load_state_dict(new_state_dict)
    net_G.to(device)
    net_G.eval()
    return net_G


# ==========================================
# 3. Helpers
# ==========================================

# gen_transforms = transforms.Compose([
#     transforms.Resize((256, 512)), transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
# ])
# cls_transforms = transforms.Compose([
#     transforms.Resize((256, 512)), transforms.ToTensor(),
#     transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
# ])

gen_transforms = transforms.Compose([
    transforms.Resize((64, 64)), transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])
cls_transforms = transforms.Compose([
    transforms.Resize((64, 64)), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def tensor2im(input_image, imtype=np.uint8):
    if isinstance(input_image, torch.Tensor):
        image_tensor = input_image.data
    else:
        return input_image
    image_numpy = image_tensor[0].cpu().float().numpy()
    if image_numpy.shape[0] == 1: image_numpy = np.tile(image_numpy, (3, 1, 1))
    image_numpy = (np.transpose(image_numpy, (1, 2, 0)) + 1) / 2.0 * 255.0
    return image_numpy.astype(imtype)


# ==========================================
# 4. Metric Calculation Logic
# ==========================================

def extract_features_and_probs(classifier, data_loader, device):
    """
    Extracts Deep Features and Softmax Probabilities for the whole dataset.
    Returns:
        feats: (N, 512)
        probs: (N, num_classes)
        labels: (N,)
    """
    all_feats = []
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            # Forward pass through wrapper
            feats, logits = classifier(images)
            probs = F.softmax(logits, dim=1)

            all_feats.append(feats.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
            all_labels.append(labels.numpy())

    return np.concatenate(all_feats), np.concatenate(all_probs), np.concatenate(all_labels)


def calculate_wd_and_fd(real_feats, real_probs, fake_feats, fake_probs, normal_idx):
    """
    Calculates:
    1. Feature Distance (FD): L2 distance between mean feature vectors.
    2. Wasserstein Distance (WD): Distance between probability distributions for the 'Normal' class.
    """
    # --- Feature Distance (FD) ---
    # Centroid of Real Features
    mu_real = np.mean(real_feats, axis=0)
    # Centroid of Fake Features
    mu_fake = np.mean(fake_feats, axis=0)
    # Euclidean distance
    fd_score = np.linalg.norm(mu_real - mu_fake)

    # --- Wasserstein Distance (WD) ---
    # We compare the distribution of the "Normal" class probabilities
    # Take the column corresponding to 'Normal' class
    real_norm_probs = real_probs[:, normal_idx]
    fake_norm_probs = fake_probs[:, normal_idx]

    # Calculate 1D Wasserstein distance
    wd_score = scipy.stats.wasserstein_distance(real_norm_probs, fake_norm_probs)

    return fd_score, wd_score


def compute_accuracy(probs, labels, num_classes):
    predicted = np.argmax(probs, axis=1)
    correct = (predicted == labels).sum()
    total = labels.shape[0]
    overall_acc = 100 * correct / total

    class_accs = []
    for i in range(num_classes):
        idxs = (labels == i)
        if np.sum(idxs) > 0:
            acc = 100 * (predicted[idxs] == labels[idxs]).sum() / np.sum(idxs)
        else:
            acc = 0.0
        class_accs.append(acc)

    return overall_acc, class_accs


# ==========================================
# 5. Main Loop
# ==========================================

def run_evaluation_loop():
    device = torch.device(f"cuda:{CONFIG['gpu_ids']}" if torch.cuda.is_available() else "cpu")

    temp_dir = CONFIG['temp_save_dir']
    if os.path.exists(temp_dir):
        print(f">>> Clearing temporary directory: {temp_dir}")
        shutil.rmtree(temp_dir)

    os.makedirs(temp_dir, exist_ok=True)
    print(f">>> Temporary directory ready: {temp_dir}")
    # ==========================================

    # Identify index for 'Normal' class
    if CONFIG['normal_class_name'] in CLASSES:
        normal_idx = CLASSES.index(CONFIG['normal_class_name'])
        print(f"Normal class '{CONFIG['normal_class_name']}' found at index {normal_idx}")
    else:
        print(f"Warning: Normal class '{CONFIG['normal_class_name']}' not found. Using index 0.")
        normal_idx = 0

    # 1. Prepare Models
    classifier = load_classifier(CONFIG['cls_model_path'], CONFIG['num_classes'], device)

    # 2. Pre-calculate REAL Target Statistics (Baseline)
    print("\n>>> Pre-calculating statistics for REAL Target Data...")
    if not os.path.exists(CONFIG['target_root']):
        print("Error: Target root not found.")
        return

    target_real_dataset = ImageFolder(CONFIG['target_root'], transform=cls_transforms)
    target_real_loader = DataLoader(target_real_dataset, batch_size=CONFIG['batch_size_cls'], shuffle=False,
                                    num_workers=4)

    # Extract Real Stats
    real_feats, real_probs, real_labels = extract_features_and_probs(classifier, target_real_loader, device)

    # Calculate Real Accuracy
    real_acc, real_cls_accs = compute_accuracy(real_probs, real_labels, CONFIG['num_classes'])

    # 3. Setup Results File
    ckpts = sorted(glob(os.path.join(CONFIG['ckpt_dir'], '*_net_G_A.pth')))
    with open(CONFIG['result_txt'], 'w') as f:
        # Added FD and WD columns
        header = f"{'Checkpoint':<30} | {'FD':<8} | {'WD(Norm)':<8} | {'Overall':<8} | " + " | ".join(
            [f"{c:<8}" for c in CLASSES]) + "\n"
        f.write(header)
        f.write("-" * len(header) + "\n")

        # Write Real Baseline (FD=0, WD=0)
        line = f"{'[REAL TARGET]':<30} | {0.0:<8.4f} | {0.0:<8.4f} | {real_acc:<8.2f} | " + " | ".join(
            [f"{acc:<8.2f}" for acc in real_cls_accs])
        f.write(line + "\n")
        print(header)
        print(line)

    # 4. Evaluate Checkpoints
    for ckpt_path in ckpts:
        ckpt_name = os.path.basename(ckpt_path)
        print(f"\n>>> Processing: {ckpt_name}")

        # --- A. Generate ---
        netG = load_generator(ckpt_path, device)
        src_dataset = ImageFolder(CONFIG['source_root'], transform=gen_transforms)
        src_loader = DataLoader(src_dataset, batch_size=1, shuffle=False, num_workers=4)

        # print(f"   Generating to {CONFIG['temp_save_dir']}...")
        with torch.no_grad():
            for i, (img_tensor, label_idx) in enumerate(src_loader):
                img_tensor = img_tensor.to(device)
                fake_target = netG(img_tensor)

                path, _ = src_loader.dataset.samples[i]
                img_name = os.path.basename(path)
                cls_name = CLASSES[label_idx]

                save_dir = os.path.join(CONFIG['temp_save_dir'], cls_name)
                os.makedirs(save_dir, exist_ok=True)

                im_numpy = tensor2im(fake_target)
                Image.fromarray(im_numpy).save(os.path.join(save_dir, img_name))

        del netG
        torch.cuda.empty_cache()

        # --- B. Evaluate (Get Features & Probs) ---
        eval_dataset = ImageFolder(CONFIG['temp_save_dir'], transform=cls_transforms)
        eval_loader = DataLoader(eval_dataset, batch_size=CONFIG['batch_size_cls'], shuffle=False, num_workers=4)

        fake_feats, fake_probs, fake_labels = extract_features_and_probs(classifier, eval_loader, device)

        # --- C. Calculate Metrics ---
        # 1. Accuracy
        overall_acc, class_accs = compute_accuracy(fake_probs, fake_labels, CONFIG['num_classes'])

        # 2. Distances (Compare Generated Data vs Real Target Data)
        fd_score, wd_score = calculate_wd_and_fd(real_feats, real_probs, fake_feats, fake_probs, normal_idx)

        # --- D. Log ---
        line = f"{ckpt_name:<30} | {fd_score:<8.4f} | {wd_score:<8.4f} | {overall_acc:<8.2f} | " + " | ".join(
            [f"{acc:<8.2f}" for acc in class_accs])
        print(line)
        with open(CONFIG['result_txt'], 'a') as f:
            f.write(line + "\n")

    print(f"\nResults saved to {CONFIG['result_txt']}")


if __name__ == '__main__':
    run_evaluation_loop()
# --coding:utf-8--
