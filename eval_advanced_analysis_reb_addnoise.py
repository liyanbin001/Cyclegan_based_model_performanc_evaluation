import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy import linalg
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from torchvision.utils import make_grid, save_image  # <--- ����
import functools
from glob import glob
from PIL import Image

# ================= ���������������� =================
try:
    from models.networks import ResnetGenerator_test_use_ours_initial, ResnetGenerator_test_use_ours_Gen
except ImportError:
    print("�������������������� models.networks��")
    exit()

# ================= 1. Configuration Area =================
Stage = '0.700'
Stage1 = 0.700

DIR_TEST_SOURCE = './Auto_eval/dataset/HXQ_SPLIT/Stage0/test'
DIR_TEST_TARGET = f'./Auto_eval/dataset/HXQ_SPLIT/{Stage}/test'
# �������������������������������������� Normal ����
DIR_NORM_SOURCE = './datasets/HXQZM_0_0.7/trainA/'  # Source (Stage 0)
DIR_NORM_TARGET = './datasets/HXQZM_0_0.7/trainB/'  # Target (Stage 0.7)

CHECKPOINT_DIR = f'./checkpoints/HXQZM_0_{Stage1}_cyclegan_reb'
YOUR_CLASSIFIER_PATH = './Auto_eval/models/best_model_stage0.pth'

RESULT_SAVE_DIR = './evaluation_results_Variance_Inject'
# ������������������
VIS_SAVE_DIR = os.path.join(RESULT_SAVE_DIR, 'visuals')
os.makedirs(VIS_SAVE_DIR, exist_ok=True)

LOG_FILE_PATH = os.path.join(RESULT_SAVE_DIR, f'log_Variance_Inject_{Stage}_reb.txt')

NORMAL_CLASS_NAME = 'normal'
NUM_CLASSES = 5
BATCH_SIZE = 32
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Generator Config
INPUT_NC = 3
OUTPUT_NC = 3
NGF = 64
NORM_TYPE = 'instance'
N_BLOCKS = 9
GPU_IDS = [0]

# !!! �������� !!!
EVAL_SCALE = 1.0
NOISE_SCALE = 0.0


# ================= 2. Feature Extractor & FID (��������) =================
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


def get_inception_statistics(model, data_loader, device, net_G=None, direction=None, std_vector=None, scale=1.0,
                             noise_scale=0.0, process_gan=False):
    model.eval()
    if net_G: net_G.eval()
    features = []
    with torch.no_grad():
        for imgs, _ in data_loader:
            imgs = imgs.to(device)
            if process_gan and net_G is not None:
                input_gan = (imgs - 0.5) / 0.5
                if std_vector is not None and noise_scale > 0:
                    batch_noise = torch.randn_like(direction).to(device) * std_vector * noise_scale
                    current_direction = direction + batch_noise
                else:
                    current_direction = direction

                fake_imgs = net_G(input_gan, current_direction, scale)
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


# ================= 3. Helpers (��������) =================
def get_transforms():
    return transforms.Compose([transforms.Resize((256, 512)), transforms.ToTensor()])


def get_norm_layer(norm_type='instance'):
    if norm_type == 'batch':
        return functools.partial(nn.BatchNorm2d, affine=True, track_running_stats=True)
    elif norm_type == 'instance':
        return functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)
    else:
        raise NotImplementedError(norm_type)


def patch_instance_norm_state_dict(state_dict, module, keys, i=0):
    key = keys[i]
    if i + 1 == len(keys):
        if module.__class__.__name__.startswith('InstanceNorm') and (
                key == 'running_mean' or key == 'running_var' or key == 'num_batches_tracked'):
            if getattr(module, key) is None or key == 'num_batches_tracked': state_dict.pop('.'.join(keys))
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
    try:
        return DataLoader(datasets.ImageFolder(path, transform=transform), batch_size=batch_size, shuffle=False,
                          num_workers=4)
    except:
        return DataLoader(FlatFolderDataset(path, transform), batch_size=batch_size, shuffle=False, num_workers=4)


def get_filtered_loader(root_dir, target_class_name, transform, batch_size):
    dataset = datasets.ImageFolder(root_dir, transform=transform)
    target_idx = dataset.class_to_idx[target_class_name]
    indices = [i for i, label in enumerate(dataset.targets) if label == target_idx]
    subset = torch.utils.data.Subset(dataset, indices)
    return DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=4)


# ================= 4. �������� (Direction + Accuracy + Visualization) =================

def compute_direction_and_sigma(net_extractor, loader_source_norm, loader_target_norm, device):
    net_extractor.eval()

    # Source Mean
    feats_source = []
    with torch.no_grad():
        for imgs, _ in loader_source_norm:
            imgs = imgs.to(device)
            input_gan = (imgs - 0.5) / 0.5
            out = net_extractor(input_gan)
            feats_source.append(out.cpu())
    feats_source = torch.cat(feats_source, dim=0)
    mean_source = feats_source.mean(dim=0, keepdim=True).to(device)

    # Target Statistics
    feats_target = []
    with torch.no_grad():
        for imgs, _ in loader_target_norm:
            imgs = imgs.to(device)
            input_gan = (imgs - 0.5) / 0.5
            out = net_extractor(input_gan)
            feats_target.append(out.cpu())
    feats_target = torch.cat(feats_target, dim=0)

    mean_target = feats_target.mean(dim=0, keepdim=True).to(device)
    std_target = feats_target.std(dim=0, keepdim=True).to(device)

    direction = mean_target - mean_source
    print(f"   > Direction Shape: {direction.shape} | Target Std Mean: {std_target.mean().item():.4f}")

    return direction, std_target


# === ���������������� ===
def visualize_current_epoch(net_G, loader, direction, std_vector, epoch, scale, noise_scale, device, save_dir):
    """
    �������� Batch ��������������������������
    Top: Real Source | Bottom: Fake Target (w/ Noise)
    """
    net_G.eval()

    # 1. �������� Batch
    try:
        real_imgs, _ = next(iter(loader))
    except StopIteration:
        return  # �� Loader

    # ������ 8 ����������������
    N = min(real_imgs.size(0), 8)
    real_imgs = real_imgs[:N].to(device)

    # 2. ���� (���� Accuracy ������������)
    with torch.no_grad():
        input_gan = (real_imgs - 0.5) / 0.5

        if std_vector is not None and noise_scale > 0:
            batch_size = real_imgs.size(0)
            std_expanded = std_vector.expand(batch_size, -1, -1, -1)
            noise = torch.randn_like(std_expanded).to(device)
            current_direction = direction + (noise * std_expanded * noise_scale)
        else:
            current_direction = direction

        fake_imgs = net_G(input_gan, current_direction, scale)

    # 3. ���������� [0, 1] ��������
    # GAN input/output is [-1, 1]
    vis_real = (input_gan * 0.5) + 0.5
    vis_fake = (fake_imgs * 0.5) + 0.5

    vis_real = torch.clamp(vis_real, 0, 1)
    vis_fake = torch.clamp(vis_fake, 0, 1)

    # 4. ����������
    # make_grid ����������
    grid_real = make_grid(vis_real, nrow=N, padding=2, normalize=False)
    grid_fake = make_grid(vis_fake, nrow=N, padding=2, normalize=False)

    # ��������: ������ Real�������� Fake
    combined = torch.cat((grid_real, grid_fake), 1)

    save_path = os.path.join(save_dir, f'epoch_{epoch}_sample.png')
    save_image(combined, save_path)
    # print(f"   > Saved visualization to {save_path}")


def calculate_accuracy(model, loader, device, net_G=None, direction=None, std_vector=None, scale=1.0, noise_scale=0.0,
                       process_gan=False):
    model.eval()
    if net_G: net_G.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)

            if process_gan and net_G:
                input_gan = (imgs - 0.5) / 0.5

                # === �������� ===
                if std_vector is not None and noise_scale > 0:
                    batch_size = imgs.size(0)
                    std_expanded = std_vector.expand(batch_size, -1, -1, -1)
                    noise = torch.randn_like(std_expanded).to(device)
                    current_direction = direction + (noise * std_expanded * noise_scale)
                else:
                    current_direction = direction

                fake = net_G(input_gan, current_direction, scale)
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
    print(f"     Evaluation: Realistic Estimation Mode")
    print(f"     Scale: {EVAL_SCALE} | Noise Scale: {NOISE_SCALE}")
    print("========================================")

    # 1. ����������
    loader_vec_source = get_loader_auto(DIR_NORM_SOURCE, common_trans, BATCH_SIZE)
    loader_vec_target = get_loader_auto(DIR_NORM_TARGET, common_trans, BATCH_SIZE)

    loader_test_source_all = DataLoader(datasets.ImageFolder(DIR_TEST_SOURCE, transform=common_trans),
                                        batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    loader_test_source_norm = get_filtered_loader(DIR_TEST_SOURCE, NORMAL_CLASS_NAME, common_trans, BATCH_SIZE)
    loader_test_target_norm = get_filtered_loader(DIR_TEST_TARGET, NORMAL_CLASS_NAME, common_trans, BATCH_SIZE)
    loader_test_target_all = DataLoader(datasets.ImageFolder(DIR_TEST_TARGET, transform=common_trans),
                                        batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    # 2. Models
    classifier = load_pretrained_classifier(YOUR_CLASSIFIER_PATH)
    inception_model = InceptionV3FeatureExtractor().to(DEVICE)

    # 3. Real Baselines
    real_acc_target_norm = calculate_accuracy(classifier, loader_test_target_norm, DEVICE)
    print(f" >> Real Target Normal ACC (Goal): {real_acc_target_norm:.2f}%")
    mu_real, sigma_real = get_inception_statistics(inception_model, loader_test_target_norm, DEVICE)

    # 4. Generators
    net_extractor = ResnetGenerator_test_use_ours_initial(input_nc=INPUT_NC, output_nc=OUTPUT_NC, ngf=NGF,
                                                          norm_layer=norm_layer, use_dropout=False,
                                                          n_blocks=N_BLOCKS).to(DEVICE)
    net_generator = ResnetGenerator_test_use_ours_Gen(input_nc=INPUT_NC, output_nc=OUTPUT_NC, ngf=NGF,
                                                      norm_layer=norm_layer, use_dropout=False, n_blocks=N_BLOCKS).to(
        DEVICE)

    ckpt_files = [f for f in os.listdir(CHECKPOINT_DIR) if f.endswith('_net_G_A.pth') and f.split('_')[0].isdigit()]
    ckpt_files.sort(key=lambda x: int(x.split('_')[0]))

    results = []

    with open(LOG_FILE_PATH, 'w') as f:
        f.write(f"Evaluation with Variance Injection (Noise Scale={NOISE_SCALE})\n")
        f.write(f"Real Target Normal ACC: {real_acc_target_norm:.2f}%\n")
        f.write("-" * 80 + "\n")
        f.write(f"{'Epoch':<6} | {'ACC(All)':<10} | {'ACC(Norm)':<10} | {'FID':<10}\n")

    for ckpt_name in ckpt_files:
        epoch = int(ckpt_name.split('_')[0])
        ckpt_path = os.path.join(CHECKPOINT_DIR, ckpt_name)

        state_dict = torch.load(ckpt_path, map_location=DEVICE)
        if hasattr(state_dict, '_metadata'): del state_dict._metadata

        sd_1 = state_dict.copy()
        for k in list(sd_1.keys()): patch_instance_norm_state_dict(sd_1, net_extractor, k.split('.'))
        net_extractor.load_state_dict(sd_1)

        sd_2 = state_dict.copy()
        for k in list(sd_2.keys()): patch_instance_norm_state_dict(sd_2, net_generator, k.split('.'))
        net_generator.load_state_dict(sd_2)

        # A. ���� Direction �� Sigma
        direction_vec, std_vec = compute_direction_and_sigma(net_extractor, loader_vec_source, loader_vec_target,
                                                             DEVICE)

        # === B. �������������������������������������� ===
        # �������� Normal ������������������������������
        visualize_current_epoch(net_generator, loader_test_source_norm, direction_vec, std_vec, epoch,
                                EVAL_SCALE, NOISE_SCALE, DEVICE, VIS_SAVE_DIR)

        # C. ����
        fake_acc_all = calculate_accuracy(classifier, loader_test_source_all, DEVICE, net_G=net_generator,
                                          direction=direction_vec, std_vector=std_vec,
                                          scale=EVAL_SCALE, noise_scale=NOISE_SCALE, process_gan=True)

        fake_acc_normal = calculate_accuracy(classifier, loader_test_source_norm, DEVICE, net_G=net_generator,
                                             direction=direction_vec, std_vector=std_vec,
                                             scale=EVAL_SCALE, noise_scale=NOISE_SCALE, process_gan=True)

        mu_fake, sigma_fake = get_inception_statistics(inception_model, loader_test_source_norm, DEVICE,
                                                       net_G=net_generator, direction=direction_vec, std_vector=std_vec,
                                                       scale=EVAL_SCALE, noise_scale=NOISE_SCALE, process_gan=True)
        curr_fid = calculate_frechet_distance(mu_real, sigma_real, mu_fake, sigma_fake)

        print(
            f" >> Epoch {epoch:<3} | ACC(All): {fake_acc_all:.2f}% | ACC(Norm): {fake_acc_normal:.2f}% | FID: {curr_fid:.2f}")
        results.append((epoch, fake_acc_all, fake_acc_normal, curr_fid))

        with open(LOG_FILE_PATH, 'a') as f:
            f.write(f"{epoch:<6} | {fake_acc_all:<10.2f} | {fake_acc_normal:<10.2f} | {curr_fid:<10.4f}\n")

    # Plotting code
    epochs = [r[0] for r in results]
    acc_norms = [r[2] for r in results]
    fids = [r[3] for r in results]

    fig, ax1 = plt.figure(figsize=(12, 7)), plt.gca()
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Accuracy (%)', color='black', fontsize=12)

    l1, = ax1.plot(epochs, acc_norms, color='tab:orange', marker='^', label='Fake Normal ACC (w/ Noise)')
    l2 = ax1.axhline(y=real_acc_target_norm, color='tab:orange', linestyle='--', label='Real Target Normal ACC')

    ax2 = ax1.twinx()
    ax2.set_ylabel('FID', color='tab:blue')
    l3, = ax2.plot(epochs, fids, color='tab:blue', marker='s', linestyle=':', label='FID')

    plt.title(f'Evaluation with Noise Injection (Scale={NOISE_SCALE})')
    plt.legend([l1, l2, l3], ['Fake ACC (Norm)', 'Real ACC (Norm)', 'FID'], loc='upper center')
    plt.savefig(os.path.join(RESULT_SAVE_DIR, f'Analysis_Noise_{Stage}_reb.png'))
    print("Done.")


if __name__ == '__main__':
    main()