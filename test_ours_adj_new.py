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
from models.networks import ResnetGenerator_test_use_ours_new
from data_loader_ours import Dataset_inc_434_initial,Dataset_inc_434, Dataset_inc_434_new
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
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ['CUDA_LAUNCH_BLOCKING'] = '0'
    input_nc = 3
    output_nc = 3
    ngf = 64
    norm ='instance'
    norm_layer = get_norm_layer(norm_type=norm)
    net = ResnetGenerator_test_use_ours_new(input_nc=3, output_nc=3, ngf=ngf, norm_layer=norm_layer, use_dropout=False, n_blocks=9)
    # The initial phase invokes this code.
    # state_dict = torch.load('checkpoints/Fusion_stage_gen_cyclegan_rebuild_mask/400_net_G_A.pth')
    # The iteration phase invokes this code.
    # state_dict = torch.load('checkpoints/Fusion_stage_gen_cyclegan_rebuild/300_net_G_A.pth')

    # The initial phase invokes this code.
    # state_dict = torch.load('checkpoints/Fusion_stage2_3_cyclegan/latest_net_G_A.pth')
    # The iteration phase invokes this code.
    # state_dict = torch.load('checkpoints/Fusion_stage1_2_cyclegan_per_normal/170_net_G_A.pth')
    state_dict = torch.load('checkpoints_1/Fusion_stage1_2_cyclegan_mix/latest_net_G_A.pth')
    # state_dict = torch.load('checkpoints/Fusion_stage1_2_cyclegan_per_mix_rec_sem/360_net_G_A.pth')
    # state_dict = torch.load('checkpoints/Fusion_stage1_2_cyclegan_rec_li/300_net_G_A.pth')
    if hasattr(state_dict, '_metadata'):
        del state_dict._metadata
    # patch InstanceNorm checkpoints prior to 0.4
    for key in list(state_dict.keys()):  # need to copy keys here because we mutate in loop
        __patch_instance_norm_state_dict(state_dict, net, key.split('.'))
    net.load_state_dict(state_dict)
    net = net.cuda()
    # path_test= '/home/liweifeng/PycharmProjects/Datasets/Fusion_stage2/10/defect/'
    # val_img_ids_ori = glob(os.path.join(path_test, '*' + '.bmp'))
    #
    # path_test_res= 'results_ours_Fusion_stage2_mask/iteration0_normal'
    # val_img_ids_gen = glob(os.path.join(path_test_res, '*' + '.bmp'))

    path_test_ori= './datasets/Fusion_stage1_2/testAN'
    val_img_ids_ori = glob(os.path.join(path_test_ori, '*' + '.bmp'))
    val_img_ids_ori.sort()

    path_test_trans= './results/Fusion_stage1_2_cyclegan_per_normal/trans_results/normal'
    val_img_ids_gen = glob(os.path.join(path_test_trans, '*' + '.png'))
    val_img_ids_gen.sort()

    path_test= './datasets/Fusion_stage1_2/testA'
    val_img_ids_trans = glob(os.path.join(path_test, '*' + '.bmp'))
    val_img_ids_trans.sort()


    val_dataset = Dataset_inc_434_new(
        img_ids_ori=val_img_ids_ori,
        img_ids_gen =val_img_ids_gen,
        img_ids_test=val_img_ids_trans

    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=1,
        drop_last=False)
    net.eval()

    scales = np.arange(0.2, 1.8002, 0.1)
    for scale in scales:
        # C = 512
        # scale_vec = 0.7 + 0.6 * torch.rand(C).cuda()
        for inputd,  inputd_gen, inputd_trans, meta in val_loader:
            inputd = inputd.cuda()
            inputd_gen = inputd_gen.cuda()
            inputd_trans = inputd_trans.cuda()

            output = net(inputd, inputd_gen, inputd_trans, scale)
            im = tensor2im(output)
            path_dir = f'results_MPP_Fusion_stage_mix/Fusion_stage1_2_cyclegan_mix_100/defect/{scale:.3f}'
            os.makedirs(path_dir, exist_ok=True)
            img_name = f"{meta['img_id'][0]}"
            save_path = os.path.join(path_dir, img_name)
            save_image(im, save_path, aspect_ratio=1)
        print('scale',scale)

    path_test= './datasets/Fusion_stage1_2/testAN'
    val_img_ids_trans = glob(os.path.join(path_test, '*' + '.bmp'))
    val_img_ids_trans.sort()


    val_dataset = Dataset_inc_434_new(
        img_ids_ori=val_img_ids_ori,
        img_ids_gen =val_img_ids_gen,
        img_ids_test=val_img_ids_trans

    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=1,
        drop_last=False)
    net.eval()

    scales = np.arange(0.2, 1.8002, 0.1)
    for scale in scales:
        # C = 512
        # scale_vec = 0.7 + 0.6 * torch.rand(C).cuda()
        for inputd,  inputd_gen, inputd_trans, meta in val_loader:
            inputd = inputd.cuda()
            inputd_gen = inputd_gen.cuda()
            inputd_trans = inputd_trans.cuda()

            output = net(inputd, inputd_gen, inputd_trans, scale)
            im = tensor2im(output)
            path_dir = f'results_MPP_Fusion_stage_mix/Fusion_stage1_2_cyclegan_mix_100/normal/{scale:.3f}'
            os.makedirs(path_dir, exist_ok=True)
            img_name = f"{meta['img_id'][0]}"
            save_path = os.path.join(path_dir, img_name)
            save_image(im, save_path, aspect_ratio=1)
        print('scale',scale)



    # The initial phase invokes this code.
    # val_dataset = Dataset_inc_434_initial(
    #     img_ids_ori=val_img_ids_ori
    # )
    # val_loader = torch.utils.data.DataLoader(
    #     val_dataset,
    #     batch_size=1,
    #     shuffle=False,
    #     num_workers=1,
    #     drop_last=False)
    # net.eval()
    # for inputd, meta in val_loader:
    #     inputd_gen = []
    #     inputd = inputd.cuda()
    #     output = net(inputd, inputd_gen,scale=1)
    #     im = tensor2im(output)
    #     path_dir = 'results_MPP/10/iteration0_defect'
    #     os.makedirs(path_dir, exist_ok=True)
    #     save_path = os.path.join(path_dir, meta['img_id'][0])
    #     save_image(im, save_path, aspect_ratio=1)

