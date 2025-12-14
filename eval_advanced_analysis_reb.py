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
from glob import glob
from PIL import Image

# ================= ���������������� =================
try:
    from models.networks import ResnetGenerator_test_use_ours_initial, ResnetGenerator_test_use_ours_Gen
except ImportError:
    print("�������������������� models.networks�������� models ���������������� ResnetGenerator_test_use_ours ��������")
    exit()

# ================= 1. Configuration Area =================
Stage = '0.700'
Stage1 = 0.700

# [����������]
# Source: ���������� (���� Stage0������ Defect �� Normal)
DIR_TEST_SOURCE = './Auto_eval/dataset/HXQ_SPLIT/Stage0/test1'
# Target: ������ (���� Stage0.7������ Ground Truth ����)
DIR_TEST_TARGET = f'./Auto_eval/dataset/HXQ_SPLIT/{Stage}/test'

# [��������������������]
# �������������� Normal ���� (��������������)
DIR_NORM_SOURCE = './datasets/HXQZM_0_0.7/testA/'  # Source Normal (��������)
DIR_NORM_TARGET = './datasets/HXQZM_0_0.7/testB/'  # Target Normal (��������)

CHECKPOINT_DIR = f'./checkpoints/HXQZM_0_{Stage1}_cyclegan_reb'
YOUR_CLASSIFIER_PATH = './Auto_eval/models/best_model_stage0.pth'

RESULT_SAVE_DIR = './evaluation_results_Vector_Full'
os.makedirs(RESULT_SAVE_DIR, exist_ok=True)
LOG_FILE_PATH = os.path.join(RESULT_SAVE_DIR, f'log_Vector_Full_{Stage}.txt')

NORMAL_CLASS_NAME = 'normal'  # ����������������������������������������������
NUM_CLASSES = 5
BATCH_SIZE = 32
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Generator Config
INPUT_NC = 3
OUTPUT_NC = 3
NGF = 64
NORM_TYPE = 'instance'
N_BLOCKS = 9
EVAL_SCALE = 1.0
GPU_IDS = [0]


# ================= 2. Feature Extractor & FID =================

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

    # ��������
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


def get_inception_statistics(model, data_loader, device, net_G=None, direction=None, scale=None, process_gan=False):
    model.eval()
    if net_G: net_G.eval()
    features = []
    with torch.no_grad():
        for imgs, _ in data_loader:
            imgs = imgs.to(device)
            if process_gan and net_G is not None:
                # GAN ����: Input -> +Vector -> Output
                input_gan = (imgs - 0.5) / 0.5
                fake_imgs = net_G(input_gan, direction, scale)

                # ������ Inception ��������
                fake_imgs = (fake_imgs * 0.5) + 0.5
                fake_imgs = torch.clamp(fake_imgs, 0, 1)
                mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
                std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
                fake_imgs = (fake_imgs - mean) / std

                feat = model(fake_imgs)
            else:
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


def get_norm_layer(norm_type='instance'):
    if norm_type == 'batch':
        norm_layer = functools.partial(nn.BatchNorm2d, affine=True, track_running_stats=True)
    elif norm_type == 'instance':
        norm_layer = functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)
    else:
        raise NotImplementedError('normalization layer [%s] is not found' % norm_type)
    return norm_layer


def patch_instance_norm_state_dict(state_dict, module, keys, i=0):
    key = keys[i]
    if i + 1 == len(keys):
        if module.__class__.__name__.startswith('InstanceNorm') and \
                (key == 'running_mean' or key == 'running_var'):
            if getattr(module, key) is None:
                state_dict.pop('.'.join(keys))
        if module.__class__.__name__.startswith('InstanceNorm') and \
                (key == 'num_batches_tracked'):
            state_dict.pop('.'.join(keys))
    else:
        patch_instance_norm_state_dict(state_dict, getattr(module, key), keys, i + 1)


def denorm_gan_to_classifier(fake_imgs):
    img_0_1 = (fake_imgs * 0.5) + 0.5
    img_0_1 = torch.clamp(img_0_1, 0, 1)
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
    return (img_0_1 - mean) / std


def preprocess_for_classifier(img_tensor):
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
    return (img_tensor - mean) / std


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


# ================= 4. Data Loading Logic =================

class FlatFolderDataset(torch.utils.data.Dataset):
    def __init__(self, root, transform):
        self.files = sorted(glob(os.path.join(root, '*.*')))
        self.files = [f for f in self.files if f.endswith(('.bmp', '.jpg', '.png'))]
        self.transform = transform

    def __len__(self): return len(self.files)

    def __getitem__(self, i):
        img = Image.open(self.files[i]).convert('RGB')
        if self.transform: img = self.transform(img)
        return img, 0


def get_loader_auto(path, transform, batch_size):
    # �������� ImageFolder ����
    try:
        dataset = datasets.ImageFolder(path, transform=transform)
        # ���������� Normal������������������������������ Vector���������� Normal ������������������
        # ������������������ ImageFolder ������������������������
        return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    except:
        # ������������������������
        return DataLoader(FlatFolderDataset(path, transform), batch_size=batch_size, shuffle=False, num_workers=4)


def get_filtered_loader(root_dir, target_class_name, transform, batch_size):
    dataset = datasets.ImageFolder(root_dir, transform=transform)
    if target_class_name not in dataset.class_to_idx:
        raise ValueError(f"Class '{target_class_name}' not found")
    target_idx = dataset.class_to_idx[target_class_name]
    indices = [i for i, label in enumerate(dataset.targets) if label == target_idx]
    if len(indices) == 0: raise ValueError("No images found")
    subset = torch.utils.data.Subset(dataset, indices)
    return DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=4)


def compute_direction_vector(net_extractor, loader_source_norm, loader_target_norm, device):
    """ ���� Mean(Target) - Mean(Source) """
    net_extractor.eval()

    feats_source = []
    with torch.no_grad():
        for imgs, _ in loader_source_norm:
            imgs = imgs.to(device)
            input_gan = (imgs - 0.5) / 0.5
            out = net_extractor(input_gan)
            feats_source.append(out.cpu())
    if len(feats_source) == 0: raise ValueError("Source Normal Dataset empty")
    feats_source = torch.cat(feats_source, dim=0)
    mean_source = feats_source.mean(dim=0, keepdim=True).to(device)

    feats_target = []
    with torch.no_grad():
        for imgs, _ in loader_target_norm:
            imgs = imgs.to(device)
            input_gan = (imgs - 0.5) / 0.5
            out = net_extractor(input_gan)
            feats_target.append(out.cpu())
    if len(feats_target) == 0: raise ValueError("Target Normal Dataset empty")
    feats_target = torch.cat(feats_target, dim=0)
    mean_target = feats_target.mean(dim=0, keepdim=True).to(device)

    direction = mean_target - mean_source
    return direction


def calculate_accuracy(model, loader, device, net_G=None, direction=None, scale=None, process_gan=False):
    model.eval()
    if net_G: net_G.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)

            if process_gan and net_G:
                input_gan = (imgs - 0.5) / 0.5
                fake = net_G(input_gan, direction, scale)
                input_cls = denorm_gan_to_classifier(fake)
            else:
                input_cls = preprocess_for_classifier(imgs)

            out = model(input_cls)
            _, pred = torch.max(out, 1)
            total += labels.size(0)
            correct += (pred == labels).sum().item()

    if total == 0: return 0.0
    return 100.0 * correct / total


# ================= 5. Main Loop =================

def main():
    common_trans = get_transforms()
    norm_layer = get_norm_layer(NORM_TYPE)

    print("========================================")
    print(f"     Vector Arithmetic Evaluation")
    print(f"     Mode: All Classes + Normal Only")
    print(f"     Scale: {EVAL_SCALE} | Stage: {Stage}")
    print("========================================")

    # 1. ����������
    print("\n[Data] Loading Datasets...")
    # (A) ������������ Normal ����
    loader_vec_source = get_loader_auto(DIR_NORM_SOURCE, common_trans, BATCH_SIZE)
    loader_vec_target = get_loader_auto(DIR_NORM_TARGET, common_trans, BATCH_SIZE)

    # (B) �������� - Source (������)
    # 1. Source ���� (�� Defect) -> ������������
    loader_test_source_all = DataLoader(datasets.ImageFolder(DIR_TEST_SOURCE, transform=common_trans),
                                        batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    # 2. Source Normal (������) -> ��������������/����
    loader_test_source_norm = get_filtered_loader(DIR_TEST_SOURCE, NORMAL_CLASS_NAME, common_trans, BATCH_SIZE)

    # (C) ���������� - Target (����)
    loader_test_target_all = DataLoader(datasets.ImageFolder(DIR_TEST_TARGET, transform=common_trans),
                                        batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    # �������� Real Baseline Normal ACC �� FID Reference
    loader_test_target_norm = get_filtered_loader(DIR_TEST_TARGET, NORMAL_CLASS_NAME, common_trans, BATCH_SIZE)

    # 2. Load Models
    classifier = load_pretrained_classifier(YOUR_CLASSIFIER_PATH)
    print("\n[Inception] Loading InceptionV3...")
    inception_model = InceptionV3FeatureExtractor().to(DEVICE)

    # 3. Calculate Real Baselines (Goal Lines)
    print("\n[Benchmark] Calculating Real Baselines...")
    # ��������������ACC (��������)
    real_acc_target_all = calculate_accuracy(classifier, loader_test_target_all, DEVICE)
    # ��������������ACC (��������)
    real_acc_target_norm = calculate_accuracy(classifier, loader_test_target_norm, DEVICE)

    print(f" >> Real Target ACC (All):    {real_acc_target_all:.2f}%")
    print(f" >> Real Target ACC (Normal): {real_acc_target_norm:.2f}%")

    print("\n[FID] Calculating Real Target Normal statistics...")
    mu_real, sigma_real = get_inception_statistics(inception_model, loader_test_target_norm, DEVICE)

    # 4. Initialize Models
    print("\n[Model] Initializing Custom Generators...")
    net_extractor = ResnetGenerator_test_use_ours_initial(input_nc=INPUT_NC, output_nc=OUTPUT_NC, ngf=NGF,
                                                          norm_layer=norm_layer, use_dropout=False,
                                                          n_blocks=N_BLOCKS).to(DEVICE)
    net_generator = ResnetGenerator_test_use_ours_Gen(input_nc=INPUT_NC, output_nc=OUTPUT_NC, ngf=NGF,
                                                      norm_layer=norm_layer, use_dropout=False, n_blocks=N_BLOCKS).to(
        DEVICE)

    # 5. Checkpoints Loop
    ckpt_files = [f for f in os.listdir(CHECKPOINT_DIR) if f.endswith('_net_G_A.pth') and f.split('_')[0].isdigit()]
    ckpt_files.sort(key=lambda x: int(x.split('_')[0]))

    print(f"\n[Evaluation] Processing {len(ckpt_files)} checkpoints...")
    results = []

    with open(LOG_FILE_PATH, 'w') as f:
        f.write(f"Model: Vector Arithmetic (Ours)\n")
        f.write(f"Real Target ACC (All): {real_acc_target_all:.2f}%\n")
        f.write(f"Real Target ACC (Normal): {real_acc_target_norm:.2f}%\n")
        f.write("-" * 75 + "\n")
        f.write(f"{'Epoch':<6} | {'ACC(All)':<10} | {'ACC(Norm)':<10} | {'FID(Norm)':<10}\n")
        f.write("-" * 75 + "\n")

    for ckpt_name in ckpt_files:
        epoch = int(ckpt_name.split('_')[0])
        ckpt_path = os.path.join(CHECKPOINT_DIR, ckpt_name)

        # Load Weights
        state_dict = torch.load(ckpt_path, map_location=DEVICE)
        if hasattr(state_dict, '_metadata'): del state_dict._metadata

        # Extractor Load
        sd_1 = state_dict.copy()
        for k in list(sd_1.keys()): patch_instance_norm_state_dict(sd_1, net_extractor, k.split('.'))
        net_extractor.load_state_dict(sd_1)

        # Generator Load
        sd_2 = state_dict.copy()
        for k in list(sd_2.keys()): patch_instance_norm_state_dict(sd_2, net_generator, k.split('.'))
        net_generator.load_state_dict(sd_2)

        # A. ������������
        direction_vec = compute_direction_vector(net_extractor, loader_vec_source, loader_vec_target, DEVICE)

        # B. ����

        # 1. �������� (All): Source (��Defect) -> Target
        fake_acc_all = calculate_accuracy(classifier, loader_test_source_all, DEVICE, net_G=net_generator,
                                          direction=direction_vec, scale=EVAL_SCALE, process_gan=True)

        # 2. �������� (Normal): Source (Normal) -> Target (Normal)
        #    ������������������Source Normal + Vector ���������������� Normal������������ Target Normal
        fake_acc_normal = calculate_accuracy(classifier, loader_test_source_norm, DEVICE, net_G=net_generator,
                                             direction=direction_vec, scale=EVAL_SCALE, process_gan=True)

        # 3. FID: ���� Fake Normal (�� Source Normal ����) �� Real Target Normal ����������
        mu_fake, sigma_fake = get_inception_statistics(inception_model, loader_test_source_norm, DEVICE,
                                                       net_G=net_generator, direction=direction_vec, scale=EVAL_SCALE,
                                                       process_gan=True)
        curr_fid = calculate_frechet_distance(mu_real, sigma_real, mu_fake, sigma_fake)

        print(
            f" >> Epoch {epoch:<3} | ACC(All): {fake_acc_all:.2f}% | ACC(Norm): {fake_acc_normal:.2f}% | FID: {curr_fid:.2f}")
        results.append((epoch, fake_acc_all, fake_acc_normal, curr_fid))

        with open(LOG_FILE_PATH, 'a') as f:
            f.write(f"{epoch:<6} | {fake_acc_all:<10.2f} | {fake_acc_normal:<10.2f} | {curr_fid:<10.4f}\n")

    # 6. Plotting (������������)
    epochs = [r[0] for r in results]
    acc_alls = [r[1] for r in results]
    acc_norms = [r[2] for r in results]
    fids = [r[3] for r in results]

    fig, ax1 = plt.figure(figsize=(14, 8)), plt.gca()

    # Left Axis: Accuracy
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Accuracy (%)', color='black', fontsize=12)
    ax1.tick_params(axis='y', labelcolor='black')

    # Line 1: Fake ACC (All) - ��������
    l1, = ax1.plot(epochs, acc_alls, color='tab:red', marker='o', linestyle='-', label='Fake ACC (All)')
    # Line 2: Real Target Base (All) - ��������
    l2 = ax1.axhline(y=real_acc_target_all, color='tab:red', linestyle='--', alpha=0.5, label='Real Target Base (All)')

    # Line 3: Fake ACC (Normal) - �������� (��������)
    l3, = ax1.plot(epochs, acc_norms, color='tab:orange', marker='^', linestyle='-', label='Fake ACC (Normal)')
    # Line 4: Real Target Base (Normal) - �������� (��������)
    l4 = ax1.axhline(y=real_acc_target_norm, color='tab:orange', linestyle='--', alpha=0.5,
                     label='Real Target Base (Norm)')

    # Right Axis: FID
    ax2 = ax1.twinx()
    ax2.set_ylabel('FID Score', color='tab:blue', fontsize=12)
    l5, = ax2.plot(epochs, fids, color='tab:blue', marker='s', linestyle=':', label='FID (Normal)')
    ax2.tick_params(axis='y', labelcolor='tab:blue')

    plt.title(f'Vector Analysis: All Classes vs Normal Only\n(Stage {Stage}, Scale={EVAL_SCALE})', y=1.05)

    # Legend
    lines = [l1, l2, l3, l4, l5]
    labels = [l.get_label() for l in lines]
    plt.legend(lines, labels, loc='upper center', bbox_to_anchor=(0.5, 1.1), ncol=3)

    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    save_path = os.path.join(RESULT_SAVE_DIR, f'Analysis_Vector_Full_{Stage}.png')
    plt.savefig(save_path)
    print(f"\nAnalysis Completed. Plot saved to {save_path}")


if __name__ == '__main__':
    main()