# --coding:utf-8--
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
# 1. Default Configuration (Updated with resize_shape)
# ==========================================
DEFAULT_CONFIG = {
    'gpu_ids': '0',
    'cls_model_path': './Auto_eval/models/best_model_RSDD_stage_4.pth',
    'ckpt_dir': './checkpoints/Rsdd3_cyclegan_disque_youhua1_idt_que_256_0.5_0.01_0.5',
    'source_root': '/home/liweifeng/PycharmProjects/Datasets/RSDD_stage/4/test/',
    'target_root': '/home/liweifeng/PycharmProjects/Datasets/RSDD_stage/3/test/',
    'temp_save_dir': 'temp_gen_overwrite_buffer',
    'result_txt': './evaluation_results_cyclegan_Rsdd3.txt',
    'num_classes': 2,
    'batch_size_cls': 32,
    'normal_class_name': 'normal',
    # �������������� Resize ������������ (64, 64)
    'resize_shape': (64, 64)
}


# ==========================================
# 2. Model Classes & Helpers
# ==========================================

class FeatureExtractorResNet(nn.Module):
    """Wrapper to extract both Features (512-dim) and Logits"""

    def __init__(self, original_model):
        super(FeatureExtractorResNet, self).__init__()
        # ResNet's layer structure ensures output before FC is pooled to fixed size
        self.features = nn.Sequential(*list(original_model.children())[:-1])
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

    model = FeatureExtractorResNet(model)
    model.to(device)
    model.eval()
    return model


def load_generator(ckpt_path, device):
    """Load CycleGAN Generator"""
    INPUT_NC = 3
    OUTPUT_NC = 3
    NGF = 64
    NET_G = 'resnet_9blocks'
    NORM = 'instance'
    NO_DROPOUT = True
    INIT_TYPE = 'normal'
    INIT_GAIN = 0.02
    GPU_IDS = [0]

    net_G = define_G(INPUT_NC, OUTPUT_NC, NGF, NET_G, NORM, not NO_DROPOUT, INIT_TYPE, INIT_GAIN, GPU_IDS)

    state_dict = torch.load(ckpt_path, map_location=device)
    # ���� DataParallel ������ module ��������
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
# 3. Metric Logic
# ==========================================

def extract_features_and_probs(classifier, data_loader, device):
    all_feats = []
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            feats, logits = classifier(images)
            probs = F.softmax(logits, dim=1)

            all_feats.append(feats.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
            all_labels.append(labels.numpy())

    return np.concatenate(all_feats), np.concatenate(all_probs), np.concatenate(all_labels)


def calculate_wd_and_fd(real_feats, real_probs, fake_feats, fake_probs, normal_idx):
    # FD (Feature Distance)
    mu_real = np.mean(real_feats, axis=0)
    mu_fake = np.mean(fake_feats, axis=0)
    fd_score = np.linalg.norm(mu_real - mu_fake)

    # WD (Wasserstein Distance for Normal class probability)
    real_norm_probs = real_probs[:, normal_idx]
    fake_norm_probs = fake_probs[:, normal_idx]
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
# 4. Main Evaluation Function (Callable)
# ==========================================

def run_evaluation_loop(user_config=None):
    """
    Main entry point for evaluation.
    Args:
        user_config (dict, optional): A dictionary to override default configuration.
    """
    # 1. Merge Configuration
    cfg = DEFAULT_CONFIG.copy()
    if user_config:
        cfg.update(user_config)

    print("\n" + "=" * 40)
    print(f"Starting Evaluation with Config:")
    for k, v in cfg.items():
        print(f"  {k}: {v}")
    print("=" * 40 + "\n")

    device = torch.device(f"cuda:{cfg['gpu_ids']}" if torch.cuda.is_available() else "cpu")

    # ---------------------------------------------------------
    # �������������������������������� Transforms
    # ---------------------------------------------------------
    resize_shape = cfg.get('resize_shape', (64, 64))

    # ��������������������������
    if isinstance(resize_shape, int):
        resize_shape = (resize_shape, resize_shape)

    print(f"Applying transforms with Resize shape: {resize_shape}")

    # ������������������ (����������������������������)
    gen_transforms = transforms.Compose([
        transforms.Resize(resize_shape),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    # ������������������ (ResNet ���������������� ImageNet ��������)
    cls_transforms = transforms.Compose([
        transforms.Resize(resize_shape),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    # ---------------------------------------------------------

    # 2. Class Detection
    if not os.path.exists(cfg['source_root']):
        print(f"Error: Source root {cfg['source_root']} does not exist.")
        return

    CLASSES = sorted([d for d in os.listdir(cfg['source_root']) if os.path.isdir(os.path.join(cfg['source_root'], d))])
    print(f"Detected Classes: {CLASSES}")

    # 3. Prepare Temp Directory
    temp_dir = cfg['temp_save_dir']
    os.makedirs(temp_dir, exist_ok=True)

    # 4. Identify Normal Class Index
    if cfg['normal_class_name'] in CLASSES:
        normal_idx = CLASSES.index(cfg['normal_class_name'])
    else:
        print(f"Warning: Normal class '{cfg['normal_class_name']}' not found. Using index 0.")
        normal_idx = 0

    # 5. Load Classifier
    classifier = load_classifier(cfg['cls_model_path'], cfg['num_classes'], device)

    # 6. Baseline (Real Target) Statistics
    print("\n>>> Pre-calculating statistics for REAL Target Data...")
    if not os.path.exists(cfg['target_root']):
        print(f"Error: Target root {cfg['target_root']} not found.")
        return

    # �������������� cls_transforms
    target_real_dataset = ImageFolder(cfg['target_root'], transform=cls_transforms)
    target_real_loader = DataLoader(target_real_dataset, batch_size=cfg['batch_size_cls'], shuffle=False, num_workers=4)

    real_feats, real_probs, real_labels = extract_features_and_probs(classifier, target_real_loader, device)
    real_acc, real_cls_accs = compute_accuracy(real_probs, real_labels, cfg['num_classes'])

    # 7. Setup Results File
    ckpts = sorted(glob(os.path.join(cfg['ckpt_dir'], '*_net_G_A.pth')))
    if not ckpts:
        print(f"Warning: No checkpoints found in {cfg['ckpt_dir']}")

    with open(cfg['result_txt'], 'w') as f:
        header = f"{'Checkpoint':<30} | {'FD':<8} | {'WD(Norm)':<8} | {'Overall':<8} | " + " | ".join(
            [f"{c:<8}" for c in CLASSES]) + "\n"
        f.write(header)
        f.write("-" * len(header) + "\n")

        line = f"{'[REAL TARGET]':<30} | {0.0:<8.4f} | {0.0:<8.4f} | {real_acc:<8.2f} | " + " | ".join(
            [f"{acc:<8.2f}" for acc in real_cls_accs])
        f.write(line + "\n")
        print(header)
        print(line)

    # 8. Evaluate Checkpoints
    for ckpt_path in ckpts:
        ckpt_name = os.path.basename(ckpt_path)
        print(f"\n>>> Processing: {ckpt_name}")

        # --- A. Generate ---
        netG = load_generator(ckpt_path, device)
        # �������������� gen_transforms
        src_dataset = ImageFolder(cfg['source_root'], transform=gen_transforms)
        src_loader = DataLoader(src_dataset, batch_size=1, shuffle=False, num_workers=4)

        with torch.no_grad():
            for i, (img_tensor, label_idx) in enumerate(src_loader):
                img_tensor = img_tensor.to(device)
                fake_target = netG(img_tensor)

                path, _ = src_loader.dataset.samples[i]
                img_name = os.path.basename(path)
                cls_name = CLASSES[label_idx]

                save_dir = os.path.join(cfg['temp_save_dir'], cls_name)
                os.makedirs(save_dir, exist_ok=True)

                im_numpy = tensor2im(fake_target)
                Image.fromarray(im_numpy).save(os.path.join(save_dir, img_name))

        del netG
        torch.cuda.empty_cache()

        # --- B. Evaluate ---
        # ������ Dataset ���������������� transforms (������ cls_transforms ��������)
        eval_dataset = ImageFolder(cfg['temp_save_dir'], transform=cls_transforms)
        eval_loader = DataLoader(eval_dataset, batch_size=cfg['batch_size_cls'], shuffle=False, num_workers=4)

        fake_feats, fake_probs, fake_labels = extract_features_and_probs(classifier, eval_loader, device)

        # --- C. Metrics ---
        overall_acc, class_accs = compute_accuracy(fake_probs, fake_labels, cfg['num_classes'])
        fd_score, wd_score = calculate_wd_and_fd(real_feats, real_probs, fake_feats, fake_probs, normal_idx)

        # --- D. Save ---
        line = f"{ckpt_name:<30} | {fd_score:<8.4f} | {wd_score:<8.4f} | {overall_acc:<8.2f} | " + " | ".join(
            [f"{acc:<8.2f}" for acc in class_accs])
        print(line)
        with open(cfg['result_txt'], 'a') as f:
            f.write(line + "\n")

    print(f"\nResults saved to {cfg['result_txt']}")


if __name__ == '__main__':
    run_evaluation_loop()