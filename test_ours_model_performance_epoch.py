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
from models.networks import ResnetGenerator_test_use_ours, ResnetGenerator, ResnetGenerator_test_use_ours_new
from models import networks
from data_loader_ours import Dataset_inc_434_new,Dataset_inc_434_ref,Dataset_inc_434_tar, Dataset_inc_434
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


GENERATED_IMAGE_BASE_TRANS = '/home/liweifeng/PycharmProjects/Datasets/Fusion_stage_mix/Fusion_stage_cyclegan_trans/test/'
GENERATED_IMAGE_BASE_DILA = '/home/liweifeng/PycharmProjects/Datasets/Fusion_stage_mix/Fusion_stage_cyclegan_gen/test/'
PATH_TEST_DEFECT = './datasets/Fusion_stage1_2/testAD'
PATH_TEST_NORMAL = './datasets/Fusion_stage1_2/testAN'

FEATURE_SAVE_BASE = 'Feature_result_Cls_mix_1/Fusion_stage1_2_cyclegan_normal'
os.makedirs(GENERATED_IMAGE_BASE_TRANS, exist_ok=True)
os.makedirs(GENERATED_IMAGE_BASE_DILA, exist_ok=True)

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



def generate_images(net_cls, GENERATOR_MODEL_PATH, RECONSTRUCTION_MODEL_PATH, epoch):
    """
    This function is used for generating images using pre-trained generator models at different scales.

    Args:
        net_cls: A classifier network for evaluating generated images and saving features.
        GENERATOR_MODEL_PATH: Path to the pre-trained generator model.
        epoch: The current epoch number for which images are being generated.
        GENERATED_IMAGE_BASE_TRANS: Base directory where transformed/generated images will be saved.
        GENERATED_IMAGE_BASE_DILA: Base directory where multi-scale generated images will be saved.
    """
    print(f"Starting image generation for epoch {epoch}...")

    # -------------------------------
    # Load Generator (Assuming CycleGAN architecture for stage 1)
    # -------------------------------
    net_gen1 = ResnetGenerator(
        input_nc=3,
        output_nc=3,
        ngf=64,
        norm_layer=get_norm_layer('instance'),
        use_dropout=False,
        n_blocks=9
    ).cuda().eval()

    state_dict = torch.load(GENERATOR_MODEL_PATH, map_location='cpu')
    for key in list(state_dict.keys()):
        __patch_instance_norm_state_dict(state_dict, net_gen1, key.split('.'))
    net_gen1.load_state_dict(state_dict)
    print("Stage 1 Generator (net_gen1) loaded successfully.")

    # -------------------------------
    # Load Generator (Assuming a customized architecture for stage 2)
    # -------------------------------
    net_gen = ResnetGenerator_test_use_ours_new(
        input_nc=3,
        output_nc=3,
        ngf=64,
        norm_layer=get_norm_layer('instance'),
        use_dropout=False,
        n_blocks=9
    ).cuda().eval()

    state_dict = torch.load(RECONSTRUCTION_MODEL_PATH, map_location='cpu')
    for key in list(state_dict.keys()):
        __patch_instance_norm_state_dict(state_dict, net_gen, key.split('.'))
    net_gen.load_state_dict(state_dict)
    print("Stage 2 Generator (net_gen) loaded successfully.")

    # -------------------------------
    # Load Image Paths for Defect and Normal Images
    # -------------------------------


    # Get sorted image IDs for defect and normal images
    img_ids_defect = sorted(glob(os.path.join(PATH_TEST_DEFECT, '*.bmp')))
    img_ids_normal = sorted(glob(os.path.join(PATH_TEST_NORMAL, '*.bmp')))

    # Create Datasets and DataLoaders for defect and normal images
    dataset_defect = Dataset_inc_434_tar(img_ids_defect)
    dataset_normal = Dataset_inc_434_tar(img_ids_normal)

    dataloader_defect = torch.utils.data.DataLoader(
        dataset_defect, batch_size=1, shuffle=False, num_workers=1)
    dataloader_normal = torch.utils.data.DataLoader(
        dataset_normal, batch_size=1, shuffle=False, num_workers=1)

    # Prepare directories for saving transformed/generated images
    defect_trans_dir = os.path.join(GENERATED_IMAGE_BASE_TRANS, 'defect')
    normal_trans_dir = os.path.join(GENERATED_IMAGE_BASE_TRANS, 'normal')
    os.makedirs(defect_trans_dir, exist_ok=True)
    os.makedirs(normal_trans_dir, exist_ok=True)

    # -------------------------------
    # Generate Transformed Images from testAD -> fake_A, testAN -> fake_AN
    # -------------------------------
    with torch.no_grad():
        # Generate transformed images for defects (testAD -> fake_A)
        # for i, (input_defect, meta) in enumerate(dataloader_defect):
        #     input_defect = input_defect.cuda()
        #     output = net_gen1(input_defect)
        #     image_numpy = tensor2im(output)
        #     save_path = os.path.join(defect_trans_dir, meta['img_id'][0])
        #     Image.fromarray(image_numpy).save(save_path)
        # print(f"[Gen] Defect images (stage 1) saved to {defect_trans_dir}.")

        # Generate transformed images for normals (testAN -> fake_AN)
        for i, (input_normal, meta) in enumerate(dataloader_normal):  # Corrected variable name from inputd_normal to input_normal
            input_normal = input_normal.cuda()
            output = net_gen1(input_normal)
            image_numpy = tensor2im(output)
            save_path = os.path.join(normal_trans_dir, meta['img_id'][0])
            Image.fromarray(image_numpy).save(save_path)
        print(f"[Gen] Normal images (stage 1) saved to {normal_trans_dir}.")

    # -------------------------------
    # Multi-scale Generation and Evaluation
    # -------------------------------
    # Load paths of generated defect and normal images
    # generated_defect_paths = sorted(glob(os.path.join(defect_trans_dir, '*.bmp')))
    generated_normal_paths = sorted(glob(os.path.join(normal_trans_dir, '*.bmp')))

    # Create Datasets and DataLoaders for evaluation including both original and generated images
    # val_dataset_defect = Dataset_inc_434(img_ids_ori=img_ids_defect, img_ids_gen=generated_defect_paths)
    # val_dataset_normal = Dataset_inc_434(img_ids_ori=img_ids_normal, img_ids_gen=generated_normal_paths)

    val_dataset_defect = Dataset_inc_434_new(img_ids_ori=img_ids_normal,img_ids_gen =generated_normal_paths,
                                             img_ids_test=img_ids_defect)
    dataloader_defect_trans = torch.utils.data.DataLoader(val_dataset_defect,batch_size=1,shuffle=False,num_workers=1,
                                                          drop_last=False)

    # dataloader_defect_trans = torch.utils.data.DataLoader(
    #     val_dataset_defect, batch_size=1, shuffle=False, num_workers=1, drop_last=False)
    val_dataset_normal = Dataset_inc_434_new(img_ids_ori=img_ids_normal,img_ids_gen =generated_normal_paths,
                                             img_ids_test=img_ids_normal)
    dataloader_normal_trans = torch.utils.data.DataLoader(
        val_dataset_normal, batch_size=1, shuffle=False, num_workers=1, drop_last=False)

    # Generate images at multiple scales
    scales = np.arange(0.5, 1.5002, 0.1)  # [0.5, 0.6, ..., 1.4, 1.5]
    with torch.no_grad():
        for scale in scales:
            scale_str = f"{scale:.3f}"
            defect_dila_dir = os.path.join(GENERATED_IMAGE_BASE_DILA, f'defect')
            normal_dila_dir = os.path.join(GENERATED_IMAGE_BASE_DILA, f'normal')
            os.makedirs(defect_dila_dir, exist_ok=True)
            os.makedirs(normal_dila_dir, exist_ok=True)

            # Process defect images with multi-scale generation
            # for input_ori, input_gen, meta in dataloader_defect_trans:
            for input_ori, inputd_gen, inputd_trans, meta in dataloader_defect_trans:
                input_ori = input_ori.cuda()
                inputd_gen = inputd_gen.cuda()
                inputd_trans = inputd_trans.cuda()
                # output = net_gen(input_ori, input_gen, scale)  # Use net_gen with scale parameter
                output = net_gen(input_ori, inputd_gen, inputd_trans, scale)
                image_numpy = tensor2im(output)
                save_path = os.path.join(defect_dila_dir, meta['img_id'][0])
                Image.fromarray(image_numpy).save(save_path)

            # Process normal images with multi-scale generation
            # for input_ori, input_gen, meta in dataloader_normal_trans:
            for input_ori, inputd_gen, inputd_trans, meta in dataloader_normal_trans:
                input_ori = input_ori.cuda()
                inputd_gen = inputd_gen.cuda()
                inputd_trans = inputd_trans.cuda()
                # output = net_gen(input_ori, input_gen, scale)
                output = net_gen(input_ori, inputd_gen, inputd_trans, scale)
                image_numpy = tensor2im(output)
                save_path = os.path.join(normal_dila_dir, meta['img_id'][0])
                Image.fromarray(image_numpy).save(save_path)
            evaluate_and_save_features(epoch, scale_str, net_cls)

            print(f"[Gen] Multi-scale images (scale={scale_str}) saved.")

    print("Image generation completed.")

# ================ 2. ================
def evaluate_and_save_features(epoch, scale, net_cls):
    print("Starting classification and feature extraction...")
    epoch = str(epoch)

    os.makedirs(FEATURE_SAVE_BASE, exist_ok=True)
    for subdir in ['Entropy_cls', 'Energy_cls', 'Diff_cls', 'Max_cls', 'ACC']:
        os.makedirs(os.path.join(FEATURE_SAVE_BASE, str(epoch), scale, subdir), exist_ok=True)

    print(f"Processing scale: {scale}")
    FLAGS.data_dir2 = os.path.join(GENERATED_IMAGE_BASE_DILA)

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

    base_name = f"Feature_Dataset_output.txt"
    np.savetxt(os.path.join(FEATURE_SAVE_BASE, epoch, scale, 'Entropy_cls', base_name), Result_entropy, fmt='%.6f')
    np.savetxt(os.path.join(FEATURE_SAVE_BASE, epoch, scale, 'Energy_cls', base_name), Result_energy, fmt='%.6f')
    np.savetxt(os.path.join(FEATURE_SAVE_BASE, epoch, scale,'Diff_cls', base_name), Result_diff, fmt='%.6f')
    np.savetxt(os.path.join(FEATURE_SAVE_BASE, epoch, scale,'Max_cls', base_name), Result_max, fmt='%.6f')
    np.savetxt(os.path.join(FEATURE_SAVE_BASE, epoch, scale,'ACC', base_name), Result_pre, fmt='%d')

    print(f"Features for epoch saved.")

    print("Classification and feature extraction completed.")


def main(argv):
    del argv
    print("Starting full pipeline...")
    gpu_ids = get_gpus()
    net_cls = networks.define_C(FLAGS.net, FLAGS.numclasses, FLAGS.init_type, FLAGS.init_gain, gpu_ids)
    path_pretrained = '/home/liweifeng/PycharmProjects/Model_performance_prediction/ATC_code-master/models_checkpoint/Fusion_stage_ResNet18_0.01_0.0005_0.9_SGD_150_36_256/ckpt-119.pth'
    if isinstance(net_cls, torch.nn.DataParallel):
        net_cls = net_cls
    net_cls.load_state_dict(torch.load(path_pretrained))
    net_cls.eval()
    print('pretrained model load')
    # epochs = [50]
    for epoch in range(50,401,50):
        GENERATOR_MODEL_PATH = os.path.join('checkpoints/Fusion_stage1_2_cyclegan_normal',f'{epoch}_net_G_A.pth')
        RECONSTRUCTION_MODEL_PATH = os.path.join('checkpoints/Fusion_stage1_2_cyclegan_rec_li',f'{epoch}_net_G_A.pth')

        generate_images(net_cls, GENERATOR_MODEL_PATH,GENERATOR_MODEL_PATH, epoch)
    print("Full pipeline completed. Features saved to:", FEATURE_SAVE_BASE)


if __name__ == '__main__':
    app.run(main)
