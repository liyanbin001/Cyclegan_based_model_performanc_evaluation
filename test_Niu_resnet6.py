from glob import glob

import os
import torch
import numpy as np
from PIL import Image
import os
import torch
import torch.nn as nn
from torch.nn import init
import functools
from torch.optim import lr_scheduler
from models.networks import ResnetGenerator_test_use_ours,ResnetGenerator_test_use_ours_initial_resnet6, ResnetGenerator_test_use_ours_Gen_resnet6
from data_loader_ours import Dataset_inc_434_initial,Dataset_inc_434,Dataset_inc_Rsdds_initial
try:
    import wandb
except ImportError:
    print('Warning: wandb package cannot be found. The option "--use_wandb" will result in error.')
def get_norm_layer(norm_type='instance'):
    """Return a normalization layer

    Parameters:
        norm_type (str) -- the name of the normalization layer: batch | instance | none

    For BatchNorm, we use learnable affine parameters and track running statistics (mean/stddev).
    For InstanceNorm, we do not use learnable affine parameters. We do not track running statistics.
    """
    if norm_type == 'batch':
        norm_layer = functools.partial(nn.BatchNorm2d, affine=True, track_running_stats=True)
    elif norm_type == 'instance':
        norm_layer = functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)
    else:
        raise NotImplementedError('normalization layer [%s] is not found' % norm_type)
    return norm_layer

def save_image(image_numpy, image_path, aspect_ratio=1.0):
    """Save a numpy image to the disk

    Parameters:
        image_numpy (numpy array) -- input numpy array
        image_path (str)          -- the path of the image
    """

    image_pil = Image.fromarray(image_numpy)
    h, w, _ = image_numpy.shape

    if aspect_ratio > 1.0:
        image_pil = image_pil.resize((h, int(w * aspect_ratio)), Image.BICUBIC)
    if aspect_ratio < 1.0:
        image_pil = image_pil.resize((int(h / aspect_ratio), w), Image.BICUBIC)
    image_pil.save(image_path)


def tensor2im(input_image, imtype=np.uint8):
    """"Converts a Tensor array into a numpy image array.

    Parameters:
        input_image (tensor) --  the input image tensor array
        imtype (type)        --  the desired type of the converted numpy array
    """
    if not isinstance(input_image, np.ndarray):
        if isinstance(input_image, torch.Tensor):  # get the data from a variable
            image_tensor = input_image.data
        else:
            return input_image
        image_numpy = image_tensor[0].cpu().float().numpy()  # convert it into a numpy array
        if image_numpy.shape[0] == 1:  # grayscale to RGB
            image_numpy = np.tile(image_numpy, (3, 1, 1))
        image_numpy = (np.transpose(image_numpy, (1, 2, 0)) + 1) / 2.0 * 255.0  # post-processing: tranpose and scaling
    else:  # if it is a numpy array, do nothing
        image_numpy = input_image
    return image_numpy.astype(imtype)

def __patch_instance_norm_state_dict(state_dict, module, keys, i=0):
    """Fix InstanceNorm checkpoints incompatibility (prior to 0.4)"""
    key = keys[i]
    if i + 1 == len(keys):  # at the end, pointing to a parameter/buffer
        if module.__class__.__name__.startswith('InstanceNorm') and \
                (key == 'running_mean' or key == 'running_var'):
            if getattr(module, key) is None:
                state_dict.pop('.'.join(keys))
        if module.__class__.__name__.startswith('InstanceNorm') and \
           (key == 'num_batches_tracked'):
            state_dict.pop('.'.join(keys))
    else:
        __patch_instance_norm_state_dict(state_dict, getattr(module, key), keys, i + 1)


if __name__ == '__main__':
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    input_nc = 3
    output_nc = 3
    ngf = 64
    norm ='instance'
    norm_layer = get_norm_layer(norm_type=norm)
    net1 = ResnetGenerator_test_use_ours_initial_resnet6(input_nc=3, output_nc=3, ngf=ngf, norm_layer=norm_layer, use_dropout=False, n_blocks=6)
    state_dict = torch.load('checkpoints/Rsdds1_cyclegan_resnet6/100_net_G_A.pth')
    if hasattr(state_dict, '_metadata'):
        del state_dict._metadata
    # patch InstanceNorm checkpoints prior to 0.4
    for key in list(state_dict.keys()):  # need to copy keys here because we mutate in loop
        __patch_instance_norm_state_dict(state_dict, net1, key.split('.'))
    net1.load_state_dict(state_dict)
    net1 = net1.cuda()


    net2 = ResnetGenerator_test_use_ours_Gen_resnet6(input_nc=3, output_nc=3, ngf=ngf, norm_layer=norm_layer, use_dropout=False, n_blocks=6)
    state_dict = torch.load('checkpoints/Rsdds1_cyclegan_resnet6/100_net_G_A.pth')
    if hasattr(state_dict, '_metadata'):
        del state_dict._metadata
    # patch InstanceNorm checkpoints prior to 0.4
    for key in list(state_dict.keys()):  # need to copy keys here because we mutate in loop
        __patch_instance_norm_state_dict(state_dict, net2, key.split('.'))
    net2.load_state_dict(state_dict)
    net2 = net2.cuda()


    path_test_ori_normal= '/home/liweifeng/PycharmProjects/Unsupervised_Learning/Ours_1_Cyclegan/datasets/Rsdd1/trainA/'
    val_img_ids_ori_normal = glob(os.path.join(path_test_ori_normal, '*' + '.bmp'))
    val_img_ids_ori_normal.sort()
    path_test_res_tar_normal= '/home/liweifeng/PycharmProjects/Unsupervised_Learning/Ours_1_Cyclegan/datasets/Rsdd1/trainB/'
    val_img_ids_tar_normal = glob(os.path.join(path_test_res_tar_normal, '*' + '.bmp'))
    val_img_ids_tar_normal.sort()

    val_dataset_ori_normal = Dataset_inc_Rsdds_initial(
        img_ids_ori=val_img_ids_ori_normal
    )
    val_loader_ori_normal = torch.utils.data.DataLoader(
        val_dataset_ori_normal,
        batch_size=1,
        shuffle=False,
        num_workers=1,
        drop_last=False)

    val_dataset_tar_normal = Dataset_inc_Rsdds_initial(
        img_ids_ori=val_img_ids_tar_normal,
    )
    val_loader_tar_normal = torch.utils.data.DataLoader(
        val_dataset_tar_normal,
        batch_size=1,
        shuffle=False,
        num_workers=1,
        drop_last=False)

    path_test_ori_defect= '/home/liweifeng/PycharmProjects/Datasets/RSDD_stage/1/test/normal/'
    val_img_ids_ori_defect = glob(os.path.join(path_test_ori_defect, '*' + '.bmp'))
    val_img_ids_ori_defect.sort()
    val_dataset_ori_defect = Dataset_inc_Rsdds_initial(
        img_ids_ori=val_img_ids_ori_defect
    )
    val_loader_ori_defect = torch.utils.data.DataLoader(
        val_dataset_ori_defect,
        batch_size=1,
        shuffle=False,
        num_workers=1,
        drop_last=False)


    net1.eval()
    outputs_middle_ori = []
    with torch.no_grad():
        for inputd, meta in val_loader_ori_normal:
            inputd = inputd.cuda()
            output = net1(inputd)  # shape: (1,3,H,W)
            outputs_middle_ori.append(output.cpu())  # ��������

    outputs_middle_ori_tensor = torch.cat(outputs_middle_ori, dim=0)  # (N,3,H,W)
    outputs_middle_ori_mean = outputs_middle_ori_tensor.mean(dim=0, keepdim=True)  # (1,3,H,W)

    outputs_middle_tar = []
    with torch.no_grad():
        for inputd, meta in val_loader_tar_normal:
            inputd = inputd.cuda()
            output = net1(inputd)
            outputs_middle_tar.append(output.cpu())

    outputs_middle_tar_tensor = torch.cat(outputs_middle_tar, dim=0)
    outputs_middle_tar_mean = outputs_middle_tar_tensor.mean(dim=0, keepdim=True)
    Direction = outputs_middle_tar_mean - outputs_middle_ori_mean  # (1,3,H,W)
    Direction = Direction.cuda()


    net2.eval()
    # scales = np.arange(5.4, 10.1, 0.2)
    # for scale in scales:
    #     for inputd, meta in val_loader_ori:
    #         inputd = inputd.cuda()
    #         output = net2(inputd, Direction, scale)
    #         im = tensor2im(output)
    #         path_dir = f'results_MPP/iteration1_testA_defect/{scale:.3f}'
    #         os.makedirs(path_dir, exist_ok=True)
    #         img_name = f"{meta['img_id'][0]}"
    #         save_path = os.path.join(path_dir, img_name)
    #         save_image(im, save_path, aspect_ratio=1)
    #     print('scale',scale)


    scales = np.arange(0, 1.2, 0.1)
    base_save_dir = 'results_MPP_Rsdds_stage/Rsdd1/normal'
    with torch.no_grad():
        for scale in scales:
            scale_val = float(scale)
            path_dir = os.path.join(base_save_dir, f'{scale_val:.3f}')
            os.makedirs(path_dir, exist_ok=True)

            for inputd, meta in val_loader_ori_defect:
                inputd = inputd.cuda()
                output = net2(inputd, Direction, scale_val)
                im = tensor2im(output)
                img_name = meta['img_id'][0]
                save_path = os.path.join(path_dir, img_name)
                if hasattr(im, 'save'):
                    im.save(save_path)
                else:
                    from PIL import Image
                    im_pil = Image.fromarray(im)
                    im_pil.save(save_path)
            print(f'Scale: {scale_val:.3f}')
