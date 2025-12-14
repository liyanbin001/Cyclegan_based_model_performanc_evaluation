# --coding:utf-8--
import os
import torch
import numpy as np
from PIL import Image
from torch import nn
import torch.nn.functional as F
import functools
from glob import glob
from absl import app, flags
from data_helper import get_data
# ����������������������������
from models.networks import ResnetGenerator_test_use_ours_new
from models import networks
from data_loader_ours import Dataset_inc_434_new,Dataset_inc_434_ref,Dataset_inc_434_tar
# ================ ������������������ absl.flags�� ================
from absl import app, flags

FLAGS = flags.FLAGS

# ������������������
flags.DEFINE_string('data', 'Fusion_stage_ori', 'Dataset.')
flags.DEFINE_string('data_dir', '/home/liweifeng/PycharmProjects/Datasets/Fusion_stage/Stage1/', 'Data directory.')
flags.DEFINE_string('data_dir2', '', 'Generated data directory (will be set dynamically).')
flags.DEFINE_string('net', 'ResNet18', 'Network to train.')
flags.DEFINE_integer('bs', 1, 'Batch size.')
flags.DEFINE_integer('numClasses', 2, 'Number of classes.')
flags.DEFINE_string('ckpt_dir', 'models_checkpoint/Fusion_stage_ResNet18_0.01_0.0005_0.9_SGD_150_36_256',
                    'Checkpoint directory.')
flags.DEFINE_integer('startEpoch', 119, 'Start epoch.')
flags.DEFINE_integer('endEpoch', 120, 'End epoch.')
flags.DEFINE_integer('gapEpoch', 5, 'Frequency of epochs to evaluate.')
flags.DEFINE_integer('max_token_length', 512, 'Max token length used for BERT models.')
flags.DEFINE_integer('seed', 1111, 'Random seed.')
flags.DEFINE_boolean('pretrained', False, 'Whether to use a pretrained model.')

# ������������������������ absl ��������
flags.DEFINE_integer('numclasses', 2, 'Number of classes (alternative).')
flags.DEFINE_boolean('pretrain', False, 'Whether to use pretrained backbone (0=False, 1=True).')

flags.DEFINE_string('norm', 'instance', 'Normalization type: [instance | batch | none].')
flags.DEFINE_string('init_type', 'normal', 'Weight initialization type: [normal | xavier | kaiming | orthogonal].')
flags.DEFINE_float('init_gain', 0.02, 'Scaling factor for normal, xavier, and orthogonal initialization.')
flags.DEFINE_boolean('no_dropout', False, 'If True, disables dropout in the generator.')
flags.DEFINE_string('gpu_ids', '0', 'gpu ids: e.g. 0  0,1,2  0,2. use -1 for CPU')

def get_gpus():
    """���� gpu_ids ����������������"""
    str_ids = FLAGS.gpu_ids.split(',')
    gpu_ids = []
    for str_id in str_ids:
        str_id = str_id.strip()
        if str_id == '-1':
            return []  # ���� CPU
        try:
            gpu_ids.append(int(str_id))
        except ValueError:
            raise ValueError(f"Invalid gpu id: {str_id}, must be integer or comma-separated integers.")
    return gpu_ids


os.environ["CUDA_VISIBLE_DEVICES"] = "0"
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# ������������
# torch.manual_seed(FLAGS.seed)
# torch.cuda.manual_seed(FLAGS.seed)
# np.random.seed(FLAGS.seed)
# torch.backends.cudnn.deterministic = True
# torch.backends.cudnn.benchmark = False

# ================ �������� ================
# ��������������
GENERATOR_MODEL_PATH = 'checkpoints/Fusion_stage1_2_cyclegan_per_normal/latest_net_G_A.pth'
# ������������������������
GENERATED_IMAGE_BASE = '/home/liweifeng/PycharmProjects/Datasets/Fusion_stage_mix/Fusion_stage_cyclegan_mix_100/test/'
# ������������������
FEATURE_SAVE_BASE = 'Feature_result_Cls_mix_1/Fusion_stage1_2_cyclegan_per_normal_300'
os.makedirs(GENERATED_IMAGE_BASE, exist_ok=True)
os.makedirs(FEATURE_SAVE_BASE, exist_ok=True)




desired_class_names = ['defect', 'normal']


def get_norm_layer(norm_type='instance'):
    if norm_type == 'batch':
        return functools.partial(nn.BatchNorm2d, affine=True, track_running_stats=True)
    elif norm_type == 'instance':
        return functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)
    else:
        raise NotImplementedError(f'normalization layer [{norm_type}] is not found')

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
                (key in ['running_mean', 'running_var']) and getattr(module, key) is None:
            state_dict.pop('.'.join(keys))
        if module.__class__.__name__.startswith('InstanceNorm') and key == 'num_batches_tracked':
            state_dict.pop('.'.join(keys))
    else:
        __patch_instance_norm_state_dict(state_dict, getattr(module, key), keys, i + 1)


# ================ 1. ================
def generate_images(net_cls):
    print("Starting image generation...")

    net_gen = ResnetGenerator_test_use_ours_new(
        input_nc=3,
        output_nc=3,
        ngf=64,
        norm_layer=get_norm_layer('instance'),
        use_dropout=False,
        n_blocks=9
    ).cuda().eval()
    state_dict = torch.load(GENERATOR_MODEL_PATH, map_location='cpu')
    for key in list(state_dict.keys()):
        __patch_instance_norm_state_dict(state_dict, net_gen, key.split('.'))
    net_gen.load_state_dict(state_dict)
    print("Generator model loaded.")

    PATH_TEST_AN = './datasets/Fusion_stage1_2/testAN'  # ����������
    PATH_TEST_A = './datasets/Fusion_stage1_2/testA'  # CycleGAN ������ normal ��
    PATH_TEST_GEN = './results/Fusion_stage1_2_cyclegan_per_normal/trans_results/normal'

    img_ids_ori = sorted(glob(os.path.join(PATH_TEST_AN, '*.bmp')))
    img_ids_trans = sorted(glob(os.path.join(PATH_TEST_A, '*.bmp')))
    img_ids_gen = sorted(glob(os.path.join(PATH_TEST_GEN, '*.png')))

    assert len(img_ids_ori) > 0, f"No images in {PATH_TEST_AN}"
    assert len(img_ids_trans) > 0, f"No images in {PATH_TEST_A}"
    assert len(img_ids_gen) > 0, f"No images in {PATH_TEST_GEN}"

    scales = np.arange(1.1, 1.5002, 0.1)

    with torch.no_grad():
        dataset_ref = Dataset_inc_434_ref(img_ids_ori, img_ids_gen)
        dataset_defect = Dataset_inc_434_tar( img_ids_trans)
        dataset_normal = Dataset_inc_434_tar( img_ids_ori)

        dataloader_ref = torch.utils.data.DataLoader(dataset_ref, batch_size=1, shuffle=False, num_workers=1)
        dataloader_defect = torch.utils.data.DataLoader(dataset_defect, batch_size=1, shuffle=False, num_workers=1)
        dataloader_normal = torch.utils.data.DataLoader(dataset_normal, batch_size=1, shuffle=False, num_workers=1)

        for scale in scales:
            scale_str = f"{scale:.3f}"
            defect_dir = os.path.join(GENERATED_IMAGE_BASE, 'defect')
            os.makedirs(defect_dir, exist_ok=True)
            normal_dir = os.path.join(GENERATED_IMAGE_BASE, 'normal')
            os.makedirs(normal_dir, exist_ok=True)
            for (inputd, inputd_gen, meta_refer) in dataloader_ref:

                # ---  defect testAN -> testA ---
                for (inputd_trans, meta) in dataloader_defect:
                    inputd = inputd.cuda()
                    inputd_gen = inputd_gen.cuda()
                    inputd_trans = inputd_trans.cuda()
                    output = net_gen(inputd, inputd_gen, inputd_trans, scale)
                    image_numpy = tensor2im(output)
                    Image.fromarray(image_numpy).save(os.path.join(defect_dir, meta['img_id'][0]))
                print(f"[Gen] Defect images for scale {scale_str} saved.")

                # ---  normal testAN -> testAN ---
                for (inputd_trans, meta) in dataloader_normal:
                    inputd = inputd.cuda()
                    inputd_gen = inputd_gen.cuda()
                    inputd_trans = inputd_trans.cuda()
                    output = net_gen(inputd, inputd_gen, inputd_trans, scale)
                    image_numpy = tensor2im(output)
                    Image.fromarray(image_numpy).save(os.path.join(normal_dir, meta['img_id'][0]))
                print(f"[Gen] Normal images for scale {scale_str} saved.")

                evaluate_and_save_features(meta_refer['img_id'][0], scale_str, net_cls)

    print("Image generation completed.")


# ================ 2. ================
def evaluate_and_save_features(meta_refer, scale, net_cls):
    print("Starting classification and feature extraction...")


    os.makedirs(FEATURE_SAVE_BASE, exist_ok=True)
    for subdir in ['Entropy_cls', 'Energy_cls', 'Diff_cls', 'Max_cls', 'ACC']:
        os.makedirs(os.path.join(FEATURE_SAVE_BASE, scale, meta_refer, subdir), exist_ok=True)

    print(f"Processing scale: {scale}")
    FLAGS.data_dir2 = os.path.join(GENERATED_IMAGE_BASE)

    _, _, _, testloaders = get_data(
        FLAGS.data_dir, FLAGS.data_dir2, FLAGS.data, FLAGS.bs, FLAGS.net,
        train=False, max_token_length=FLAGS.max_token_length,
        desired_class_names=desired_class_names
    )


    net_cls.eval()

    Result_entropy = []
    Result_energy = []
    Result_diff = []
    Result_max = []
    Result_pre = []

    with torch.no_grad():
        for batch_idx, batch_data in enumerate(testloaders[1]):
            inputs, labels = batch_data[0].to(device), batch_data[1].to(device)
            cls_out, cls_out_fea = net_cls(inputs)

            # Softmax probabilities
            probs = F.softmax(cls_out, dim=1)

            # Energy
            T = 1.0
            energy = T * torch.logsumexp(cls_out / T, dim=1)
            Result_energy.extend(energy.cpu().tolist())

            # Entropy
            epsilon = 1e-7
            probs_clamped = torch.clamp(probs, min=epsilon, max=1.0 - epsilon)
            entropy = -torch.sum(probs_clamped * torch.log(probs_clamped), dim=1)
            Result_entropy.extend(entropy.cpu().tolist())

            # Max probability
            max_prob, _ = probs.max(dim=1)
            Result_max.extend(max_prob.cpu().tolist())

            # Difference (for binary)
            if probs.shape[1] == 2:
                diff = torch.abs(probs[:, 0] - probs[:, 1])
                Result_diff.extend(diff.cpu().tolist())

            # Accuracy (1/0)
            pred_labels = torch.argmax(probs, dim=1)
            correct = (pred_labels == labels).long()
            Result_pre.extend(correct.cpu().tolist())

    # ��������
    base_name = f"Feature_Dataset{scale}_output.txt"
    np.savetxt(os.path.join(FEATURE_SAVE_BASE, scale, meta_refer, 'Entropy_cls', base_name), Result_entropy, fmt='%.6f')
    np.savetxt(os.path.join(FEATURE_SAVE_BASE, scale, meta_refer, 'Energy_cls', base_name), Result_energy, fmt='%.6f')
    np.savetxt(os.path.join(FEATURE_SAVE_BASE, scale, meta_refer,'Diff_cls', base_name), Result_diff, fmt='%.6f')
    np.savetxt(os.path.join(FEATURE_SAVE_BASE, scale, meta_refer,'Max_cls', base_name), Result_max, fmt='%.6f')
    np.savetxt(os.path.join(FEATURE_SAVE_BASE, scale, meta_refer,'ACC', base_name), Result_pre, fmt='%d')

    print(f"Features for epoch saved.")

    print("Classification and feature extraction completed.")


def main(argv):
    del argv
    print("Starting full pipeline...")
    gpu_ids = get_gpus()
    net_cls = networks.define_C(FLAGS.net, FLAGS.numclasses, FLAGS.init_type, FLAGS.init_gain, gpu_ids)
    path_pretrained = '/home/liweifeng/PycharmProjects/Model_performance_prediction/ATC_code-master/models_checkpoint/Fusion_stage_ResNet18_0.01_0.0005_0.9_SGD_150_36_256/ckpt-116.pth'
    if isinstance(net_cls, torch.nn.DataParallel):
        net_cls = net_cls
    net_cls.load_state_dict(torch.load(path_pretrained))
    net_cls.eval()
    print('pretrained model load')
    generate_images(net_cls)
    print("Full pipeline completed. Features saved to:", FEATURE_SAVE_BASE)


if __name__ == '__main__':
    app.run(main)
