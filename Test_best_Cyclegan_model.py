import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from PIL import Image
from glob import glob
import numpy as np
import time
import shutil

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
    'cls_model_path': 'Auto_eval/models/best_model_stage0.pth',  # Path to the pretrained classifier
    'ckpt_dir': 'checkpoints/HXQZM_0_0.5_cyclegan',  # Directory containing CycleGAN checkpoints
    'source_root': 'Auto_eval/dataset/HXQ_SPLIT/Stage0/test',  # Source domain dataset (contains labeled folders)
    'target_root': 'Auto_eval/dataset/HXQ_SPLIT/0.500/test',  # Real Target domain dataset (for Baseline evaluation)
    'temp_save_dir': 'temp_gen_overwrite_buffer',  # Temp directory for generated images (will be overwritten)
    'result_txt': 'evaluation_results_cyclegan_0.5.txt',  # File to save evaluation results
    'num_classes': 5,  # Number of classes
    'batch_size_cls': 32,  # Batch size for classification
}

# Get class names from source directory
CLASSES = sorted(
    [d for d in os.listdir(CONFIG['source_root']) if os.path.isdir(os.path.join(CONFIG['source_root'], d))])
print(f"Detected Classes: {CLASSES}")


# ==========================================
# 2. Model Loading Functions
# ==========================================

def load_classifier(model_path, num_classes, device):
    """Load ResNet18 Classifier"""
    print(f"Loading classifier from {model_path}...")
    model = models.resnet18(pretrained=False)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)

    state_dict = torch.load(model_path, map_location=device)
    # Handle 'module.' prefix if the model was trained with DataParallel
    new_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(new_state_dict)

    model.to(device)
    model.eval()
    return model


def load_generator(ckpt_path, device):
    """Load CycleGAN Generator (Handles DataParallel key mismatch issues)"""

    # CycleGAN Configuration
    INPUT_NC = 3
    OUTPUT_NC = 3
    NGF = 64
    NET_G = 'resnet_9blocks'
    NORM = 'instance'
    NO_DROPOUT = True
    INIT_TYPE = 'normal'
    INIT_GAIN = 0.02
    GPU_IDS = [0]  # This triggers DataParallel inside define_G

    # Initialize Generator
    net_G = define_G(INPUT_NC, OUTPUT_NC, NGF, NET_G, NORM,
                     not NO_DROPOUT, INIT_TYPE, INIT_GAIN, GPU_IDS)

    state_dict = torch.load(ckpt_path, map_location=device)

    # Check if the initialized model is wrapped in DataParallel
    is_model_parallel = isinstance(net_G, torch.nn.DataParallel)

    # Fix state_dict keys to match the model structure
    new_state_dict = {}
    for k, v in state_dict.items():
        # Case 1: Model expects 'module.' but weight file doesn't have it
        if is_model_parallel and not k.startswith('module.'):
            name = 'module.' + k
        # Case 2: Model doesn't expect 'module.' but weight file has it
        elif not is_model_parallel and k.startswith('module.'):
            name = k.replace('module.', '')
        # Case 3: Match
        else:
            name = k
        new_state_dict[name] = v

    net_G.load_state_dict(new_state_dict)
    net_G.to(device)
    net_G.eval()
    return net_G


# ==========================================
# 3. Data Transforms
# ==========================================

# Transforms for Generator Input (Resize -> ToTensor -> Normalize -1~1)
gen_transforms = transforms.Compose([
    transforms.Resize((256, 512)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# Transforms for Classifier Input (Resize -> ToTensor -> Normalize ImageNet Std)
cls_transforms = transforms.Compose([
    transforms.Resize((256, 512)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


def tensor2im(input_image, imtype=np.uint8):
    """Convert Tensor (-1, 1) to Numpy Array (0, 255) for saving"""
    if isinstance(input_image, torch.Tensor):
        image_tensor = input_image.data
    else:
        return input_image
    image_numpy = image_tensor[0].cpu().float().numpy()
    if image_numpy.shape[0] == 1:
        image_numpy = np.tile(image_numpy, (3, 1, 1))
    image_numpy = (np.transpose(image_numpy, (1, 2, 0)) + 1) / 2.0 * 255.0
    return image_numpy.astype(imtype)


# ==========================================
# 4. Main Execution Flow
# ==========================================

def evaluate_dataset(classifier, data_loader, device, num_classes):
    """Generic evaluation function to calculate accuracy"""
    correct = 0
    total = 0
    class_correct = list(0. for i in range(num_classes))
    class_total = list(0. for i in range(num_classes))

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = classifier(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            c = (predicted == labels).squeeze()
            for i in range(len(labels)):
                label = labels[i]
                class_correct[label] += c[i].item() if labels.size(0) > 1 else c.item()
                class_total[label] += 1

    overall_acc = 100 * correct / total
    class_accs = [100 * class_correct[i] / class_total[i] if class_total[i] > 0 else 0 for i in range(num_classes)]
    return overall_acc, class_accs


def run_evaluation_loop():
    device = torch.device(f"cuda:{CONFIG['gpu_ids']}" if torch.cuda.is_available() else "cpu")

    # 1. Prepare Classifier
    classifier = load_classifier(CONFIG['cls_model_path'], CONFIG['num_classes'], device)

    # 2. Get Checkpoints
    ckpts = sorted(glob(os.path.join(CONFIG['ckpt_dir'], '*_net_G_A.pth')))
    if not ckpts:
        print(f"Error: No checkpoints found in {CONFIG['ckpt_dir']}")
        return

    # Initialize Result File
    with open(CONFIG['result_txt'], 'w') as f:
        header = f"{'Checkpoint/Dataset':<30} | {'Overall Acc':<12} | " + " | ".join(
            [f"{c:<10}" for c in CLASSES]) + "\n"
        f.write(header)
        f.write("-" * len(header) + "\n")
        print(header)

    # 3. Loop to evaluate generation models
    for ckpt_path in ckpts:
        ckpt_name = os.path.basename(ckpt_path)
        print(f"\n>>> Processing: {ckpt_name}")

        # --- A. Generation Phase ---
        netG = load_generator(ckpt_path, device)
        src_dataset = ImageFolder(CONFIG['source_root'], transform=gen_transforms)
        src_loader = DataLoader(src_dataset, batch_size=1, shuffle=False, num_workers=4)

        print(f"   Generating images to {CONFIG['temp_save_dir']}...")
        with torch.no_grad():
            for i, (img_tensor, label_idx) in enumerate(src_loader):
                img_tensor = img_tensor.to(device)
                fake_target = netG(img_tensor)

                path, _ = src_loader.dataset.samples[i]
                img_name = os.path.basename(path)
                cls_name = CLASSES[label_idx]

                save_dir = os.path.join(CONFIG['temp_save_dir'], cls_name)
                os.makedirs(save_dir, exist_ok=True)
                save_path = os.path.join(save_dir, img_name)

                im_numpy = tensor2im(fake_target)
                Image.fromarray(im_numpy).save(save_path)

        del netG
        torch.cuda.empty_cache()

        # --- B. Evaluation Phase (Generated Images) ---
        print(f"   Evaluating Classifier on generated images...")
        eval_dataset = ImageFolder(CONFIG['temp_save_dir'], transform=cls_transforms)
        eval_loader = DataLoader(eval_dataset, batch_size=CONFIG['batch_size_cls'], shuffle=False, num_workers=4)

        overall_acc, class_accs = evaluate_dataset(classifier, eval_loader, device, CONFIG['num_classes'])

        # --- C. Log Results ---
        result_line = f"{ckpt_name:<30} | {overall_acc:6.2f}%      | " + " | ".join(
            [f"{acc:6.2f}%   " for acc in class_accs])
        print(result_line)
        with open(CONFIG['result_txt'], 'a') as f:
            f.write(result_line + "\n")

    # =========================================================
    # 4. Evaluate Real Target Dataset (Baseline)
    # =========================================================
    print("\n" + "=" * 50)
    print(">>> Evaluating Real Target Dataset (Baseline)...")

    if os.path.exists(CONFIG['target_root']):
        # Directly load real target domain data
        target_real_dataset = ImageFolder(CONFIG['target_root'], transform=cls_transforms)
        target_real_loader = DataLoader(target_real_dataset, batch_size=CONFIG['batch_size_cls'], shuffle=False,
                                        num_workers=4)

        overall_acc, class_accs = evaluate_dataset(classifier, target_real_loader, device, CONFIG['num_classes'])

        baseline_name = "[REAL TARGET DATASET]"
        result_line = f"{baseline_name:<30} | {overall_acc:6.2f}%      | " + " | ".join(
            [f"{acc:6.2f}%   " for acc in class_accs])

        print(result_line)
        with open(CONFIG['result_txt'], 'a') as f:
            f.write("-" * len(header) + "\n")  # Add separator
            f.write(result_line + "\n")
    else:
        print(f"[Warning] Target root not found: {CONFIG['target_root']}")

    print("\n" + "=" * 50)
    print(f"All evaluations completed. Results saved to {CONFIG['result_txt']}")


if __name__ == '__main__':
    run_evaluation_loop()