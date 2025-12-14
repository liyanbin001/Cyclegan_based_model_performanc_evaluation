import os
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from glob import glob
import functools
import time

# ������������������������
try:
    from models.networks import ResnetGenerator_test_use_ours
    from data_loader_ours import Dataset_inc_Cao
except ImportError:
    print("Error: Could not import 'models.networks' or 'data_loader_ours'. Ensure you are in the project root.")
    # ������������������������������������pass��������������crash
    pass


# ==========================================
# 1. Helper Functions (��������)
# ==========================================
def get_norm_layer(norm_type='instance'):
    if norm_type == 'batch':
        norm_layer = functools.partial(nn.BatchNorm2d, affine=True, track_running_stats=True)
    elif norm_type == 'instance':
        norm_layer = functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)
    else:
        raise NotImplementedError('normalization layer [%s] is not found' % norm_type)
    return norm_layer


def save_image(image_numpy, image_path, aspect_ratio=1.0):
    image_pil = Image.fromarray(image_numpy)
    h, w, _ = image_numpy.shape
    if aspect_ratio > 1.0:
        image_pil = image_pil.resize((h, int(w * aspect_ratio)), Image.BICUBIC)
    if aspect_ratio < 1.0:
        image_pil = image_pil.resize((int(h / aspect_ratio), w), Image.BICUBIC)
    image_pil.save(image_path)


def tensor2im(input_image, imtype=np.uint8):
    if not isinstance(input_image, np.ndarray):
        if isinstance(input_image, torch.Tensor):
            image_tensor = input_image.data
        else:
            return input_image
        image_numpy = image_tensor[0].cpu().float().numpy()
        if image_numpy.shape[0] == 1:
            image_numpy = np.tile(image_numpy, (3, 1, 1))
        image_numpy = (np.transpose(image_numpy, (1, 2, 0)) + 1) / 2.0 * 255.0
    else:
        image_numpy = input_image
    return image_numpy.astype(imtype)


def __patch_instance_norm_state_dict(state_dict, module, keys, i=0):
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
        __patch_instance_norm_state_dict(state_dict, getattr(module, key), keys, i + 1)


# ==========================================
# 2. Batch Processing Logic (������)
# ==========================================
def find_paired_files(src_dir, tgt_dir):
    """
    ����������������������������������
    ���� CycleGAN ������������ _fake_B ������������
    """
    src_files = sorted(glob(os.path.join(src_dir, '*.bmp')) +
                       glob(os.path.join(src_dir, '*.png')) +
                       glob(os.path.join(src_dir, '*.jpg')))

    paired_src = []
    paired_tgt = []

    print(f"   Searching for pairs in:")
    print(f"     Source: {src_dir}")
    print(f"     Target: {tgt_dir}")

    for src_path in src_files:
        basename = os.path.basename(src_path)
        name_part, ext = os.path.splitext(basename)

        # ����������������������������
        # 1. ��������
        tgt_candidate_1 = os.path.join(tgt_dir, basename)
        # 2. ������������ (�� bmp -> png)
        tgt_candidate_2 = os.path.join(tgt_dir, name_part + '.png')
        # 3. CycleGAN �������� (name_fake_B.png)
        tgt_candidate_3 = os.path.join(tgt_dir, f"{name_part}_fake_B.png")

        final_tgt = None
        if os.path.exists(tgt_candidate_1):
            final_tgt = tgt_candidate_1
        elif os.path.exists(tgt_candidate_2):
            final_tgt = tgt_candidate_2
        elif os.path.exists(tgt_candidate_3):
            final_tgt = tgt_candidate_3

        if final_tgt:
            paired_src.append(src_path)
            paired_tgt.append(final_tgt)
        else:
            # ����������������������
            # print(f"Warning: No pair found for {basename}")
            pass

    return paired_src, paired_tgt


def process_batch(net, defect_type, src_root, tgt_root, out_root, scales):
    """
    ����������������������
    """
    # ����������������������
    src_dir = os.path.join(src_root, defect_type)
    tgt_dir = os.path.join(tgt_root, defect_type)

    # ������������
    if not os.path.exists(src_dir):
        print(f"[{defect_type}] Source directory not found: {src_dir}, skipping.")
        return
    if not os.path.exists(tgt_dir):
        print(f"[{defect_type}] Target directory not found: {tgt_dir}, skipping.")
        return

    img_ids_ori, img_ids_gen = find_paired_files(src_dir, tgt_dir)

    if len(img_ids_ori) == 0:
        print(f"[{defect_type}] No paired images found.")
        return

    print(f"[{defect_type}] Found {len(img_ids_ori)} pairs. Processing...")

    # ������������
    # �������������� Dataset_inc_Cao ����������������������������
    # ���������������� glob �������������� list ����������
    val_dataset = Dataset_inc_Cao(
        img_ids_ori=img_ids_ori,
        img_ids_gen=img_ids_gen
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=1,
        drop_last=False
    )

    # ������������
    for scale in scales:
        scale_val = float(scale)
        # ������������: Output_Root / Defect_Type / scale_value / image.bmp
        save_dir_scale = os.path.join(out_root, defect_type, f'{scale_val:.3f}')
        os.makedirs(save_dir_scale, exist_ok=True)

        for inputd, inputd_gen, meta in val_loader:
            inputd = inputd.cuda()
            inputd_gen = inputd_gen.cuda()

            # ���������������� (����������: net����������������scale)
            output = net(inputd, inputd_gen, scale_val)

            im = tensor2im(output)
            img_name = meta['img_id'][0]  # ��������������

            # ����
            save_path = os.path.join(save_dir_scale, img_name)
            save_image(im, save_path, aspect_ratio=1)


# ==========================================
# 3. Main Execution
# ==========================================
if __name__ == '__main__':
    # --- �������� ---
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    # ��������
    CKPT_PATH = 'checkpoints/Cao_mix_cyclegan_resnet6/150_net_G_A.pth'
    INPUT_NC = 3
    OUTPUT_NC = 3
    NGF = 64
    N_BLOCKS = 6

    # ��������
    # 1. �������������� (Source) - ���������� normal, scratch ����������
    SRC_ROOT = '/home/liweifeng/PycharmProjects/Datasets/Model_evaluation/Cao/dataset/Stage0/test1/'

    # 2. CycleGAN ���������������� (Target/Trans) - ���������� normal, scratch ����������
    # ����������������������������
    TGT_ROOT = '/home/liweifeng/PycharmProjects/Datasets/Model_evaluation/Cao/results/cyclegan_0_to_0.7/images/'

    # 3. ��������������������
    OUT_ROOT = '/home/liweifeng/PycharmProjects/Datasets/Model_evaluation/Cao/gen_augment_output/'

    # ��������������������
    DEFECT_TYPES = ['normal', 'inclusion', 'scratch', 'yashang', 'dirty']

    # ��������
    SCALES = np.arange(0, 1.3002, 0.05)  # �������������������������� 0.025

    # --- ���������� ---
    print(f"Loading model from {CKPT_PATH}...")
    norm_layer = get_norm_layer(norm_type='instance')
    net = ResnetGenerator_test_use_ours(
        input_nc=INPUT_NC, output_nc=OUTPUT_NC, ngf=NGF,
        norm_layer=norm_layer, use_dropout=False, n_blocks=N_BLOCKS
    )

    state_dict = torch.load(CKPT_PATH)
    if hasattr(state_dict, '_metadata'):
        del state_dict._metadata

    # Patch InstanceNorm
    for key in list(state_dict.keys()):
        __patch_instance_norm_state_dict(state_dict, net, key.split('.'))

    net.load_state_dict(state_dict)
    net = net.cuda()
    net.eval()

    # --- ������������ ---
    print("=" * 60)
    print("Starting Batch Generation")
    print("=" * 60)

    with torch.no_grad():
        for defect in DEFECT_TYPES:
            process_batch(net, defect, SRC_ROOT, TGT_ROOT, OUT_ROOT, SCALES)

    print("\nDone.")
