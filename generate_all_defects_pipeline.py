# --coding:utf-8--
import os
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from glob import glob
import functools
import time

# ==========================================
# 1. Dependency Check and Imports
# ==========================================
try:
    # Assuming these are existing files in your project
    from models.networks import ResnetGenerator_test_use_ours_initial, ResnetGenerator_test_use_ours_Gen
    from data_loader_ours import Dataset_inc_434_initial
except ImportError:
    print(
        "[Error] Local modules 'models.networks' or 'data_loader_ours' not found. Please ensure the script is run from the project root.")
    # We exit here if dependencies are missing to prevent runtime errors later
    # exit()
    pass  # Commented out exit for linting purposes, assuming user environment is correct

# ==========================================
# 2. Default Configuration
# ==========================================
DEFAULT_CONFIG = {
    # Weights and Direction Vector Config
    'ckpt_path': 'checkpoints/HXQZM_0_0.7_cyclegan_disque_youhua1_idt_que_256_lam_feat_0.01_idt_1.0/430_net_G_A.pth',
    'src_norm_path': './datasets/HXQZM_0_0.7/trainA/',
    'tgt_norm_path': './datasets/HXQZM_0_0.7/trainB/',

    # Input/Output Path Config
    'input_root_dir': './Auto_eval/dataset/HXQ_SPLIT/Stage0/test2/',
    'output_root_dir': 'AutoEvalDataGen/HXQ_SPLIT/gen_0_to_0.700_430_test2/',

    # Execution Parameters
    'defect_list': ['normal', 'inclusion', 'scratch', 'yashang', 'dirty'],
    'scales': np.arange(-1.2, 1.2001, 0.1),
    'device': 'cuda:0'
}


# ==========================================
# 3. Core Model Wrapper (VectorTranslationModel)
# ==========================================
class VectorTranslationModel:
    def __init__(self, checkpoint_path, device='cuda:0', ngf=64, input_nc=3, output_nc=3):
        """
        Initialize the model and load weights.
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.norm_layer = self._get_norm_layer('instance')

        print(f"[Model] Loading weights from: {checkpoint_path}")

        # Net1: Feature Extractor
        self.net1 = ResnetGenerator_test_use_ours_initial(
            input_nc=input_nc, output_nc=output_nc, ngf=ngf,
            norm_layer=self.norm_layer, use_dropout=False, n_blocks=9
        ).to(self.device)

        # Net2: Generator
        self.net2 = ResnetGenerator_test_use_ours_Gen(
            input_nc=input_nc, output_nc=output_nc, ngf=ngf,
            norm_layer=self.norm_layer, use_dropout=False, n_blocks=9
        ).to(self.device)

        # Load Weights
        self._load_weights(checkpoint_path)

        self.net1.eval()
        self.net2.eval()
        self.direction = None

    def _get_norm_layer(self, norm_type='instance'):
        if norm_type == 'batch':
            return functools.partial(nn.BatchNorm2d, affine=True, track_running_stats=True)
        elif norm_type == 'instance':
            return functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)
        else:
            raise NotImplementedError(f'normalization layer [{norm_type}] is not found')

    def _load_weights(self, path):
        # Robust weight loading logic to handle potential InstanceNorm version incompatibility
        state_dict = torch.load(path, map_location=self.device)
        if hasattr(state_dict, '_metadata'): del state_dict._metadata

        # Load Net1
        self._patch_instance_norm_state_dict(state_dict, self.net1, list(state_dict.keys()))
        self.net1.load_state_dict(state_dict)

        # Load Net2 (reload to ensure clean state)
        state_dict_2 = torch.load(path, map_location=self.device)
        if hasattr(state_dict_2, '_metadata'): del state_dict_2._metadata
        self._patch_instance_norm_state_dict(state_dict_2, self.net2, list(state_dict_2.keys()))
        self.net2.load_state_dict(state_dict_2)

    def _patch_instance_norm_state_dict(self, state_dict, module, keys, i=0):
        # Simple recursive fix logic to address missing keys due to PyTorch version differences
        key = keys[i]
        if i + 1 == len(keys):
            if module.__class__.__name__.startswith('InstanceNorm') and \
                    (key == 'running_mean' or key == 'running_var' or key == 'num_batches_tracked'):
                if getattr(module, key) is None or key == 'num_batches_tracked':
                    state_dict.pop('.'.join(keys), None)
        else:
            if hasattr(module, key):
                self._patch_instance_norm_state_dict(state_dict, getattr(module, key), keys, i + 1)

    def _tensor2im(self, input_image, imtype=np.uint8):
        # Convert Tensor to numpy image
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

    def compute_direction_vector(self, src_normal_dir, tgt_normal_dir):
        """
        Compute direction vector: Mean(Target Normal) - Mean(Source Normal)
        """
        print(f"[Direction] Computing vector...")
        print(f"   - Source Normal: {src_normal_dir}")
        print(f"   - Target Normal: {tgt_normal_dir}")

        def get_mean_features(dir_path):
            img_ids = sorted(glob(os.path.join(dir_path, '*.bmp')))  # Supports bmp, modify as needed
            if not img_ids:
                # Try other formats
                img_ids = sorted(glob(os.path.join(dir_path, '*.png')) + glob(os.path.join(dir_path, '*.jpg')))

            if not img_ids:
                raise ValueError(f"No images found in {dir_path}")

            # Read using existing DataLoader
            dataset = Dataset_inc_434_initial(img_ids_ori=img_ids)
            loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=1)

            features = []
            with torch.no_grad():
                for inputd, _ in loader:
                    inputd = inputd.to(self.device)
                    output = self.net1(inputd)  # Extract features
                    features.append(output.cpu())

            features_tensor = torch.cat(features, dim=0)
            return features_tensor.mean(dim=0, keepdim=True).to(self.device)

        mean_src = get_mean_features(src_normal_dir)
        mean_tgt = get_mean_features(tgt_normal_dir)

        self.direction = mean_tgt - mean_src
        print("[Direction] Computation Done.")
        return self.direction

    def generate_single_folder(self, input_dir, output_root, scales=None):
        """
        Generate images for a single folder
        """
        if self.direction is None:
            raise RuntimeError("Direction vector not computed. Call compute_direction_vector() first.")

        if scales is None:
            scales = np.arange(-1.2, 1.2001, 0.1)

        # Get image list
        img_ids = sorted(glob(os.path.join(input_dir, '*.bmp')))
        if not img_ids:
            img_ids = sorted(glob(os.path.join(input_dir, '*.png')) + glob(os.path.join(input_dir, '*.jpg')))

        if not img_ids:
            print(f"   [Skip] No images found in {input_dir}")
            return

        print(f"   > Processing {len(img_ids)} images in: {input_dir}")
        dataset = Dataset_inc_434_initial(img_ids_ori=img_ids)
        loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4)

        with torch.no_grad():
            for scale in scales:
                scale_val = float(scale)
                # Structure: Output_Root / scale / image.bmp
                # Note: Here we assume output_root already contains the class name path
                save_dir = os.path.join(output_root, f'{scale_val:.3f}')
                os.makedirs(save_dir, exist_ok=True)

                # print(f"      - Generating scale {scale_val:.3f}...")

                for inputd, meta in loader:
                    inputd = inputd.to(self.device)

                    # Generation: Content + Direction * Scale
                    output = self.net2(inputd, self.direction, scale_val)

                    im_numpy = self._tensor2im(output)
                    im_pil = Image.fromarray(im_numpy)

                    img_name = meta['img_id'][0]
                    save_path = os.path.join(save_dir, img_name)
                    im_pil.save(save_path)
        print(f"   > Saved to {output_root}")


# ==========================================
# 4. Batch Processing Logic (Run Batch)
# ==========================================
def run_batch_generation(
        model_ckpt,
        src_norm_path,
        tgt_norm_path,
        input_root_dir,
        output_root_dir,
        defect_list=['normal', 'inclusion', 'scratch', 'yashang', 'dirty'],
        scales=np.arange(-1.2, 1.2001, 0.1),
        device='cuda:0'
):
    """
    Automatically iterate through defect_list and generate images for each defect type.
    """
    print("=" * 60)
    print("Batch Generation Started")
    print(f"Defect Types: {defect_list}")
    print("=" * 60)

    # 1. Initialize model
    generator = VectorTranslationModel(checkpoint_path=model_ckpt, device=device)

    # 2. Compute direction vector (compute once, share across all defects)
    generator.compute_direction_vector(src_norm_path, tgt_norm_path)

    # 3. Iterate through each defect type
    for defect_name in defect_list:
        print(f"\n[{defect_name.upper()}] Processing...")

        # Construct input path: e.g., .../Stage0/test1/yashang/
        # Note: Assumes input_root_dir directly contains the defect_name folder
        curr_input_dir = os.path.join(input_root_dir, defect_name)

        # Construct output path: e.g., .../gen_output/yashang/
        curr_output_dir = os.path.join(output_root_dir, defect_name)

        if not os.path.exists(curr_input_dir):
            print(f"   [Warning] Input directory does not exist: {curr_input_dir}")
            continue

        # Execute generation
        start_time = time.time()
        generator.generate_single_folder(curr_input_dir, curr_output_dir, scales)
        print(f"   > Done in {time.time() - start_time:.2f}s")

    print("\n" + "=" * 60)
    print("All tasks completed.")
    print("=" * 60)


# ==========================================
# 5. External Call Entry Point
# ==========================================
def run_generation(user_config=None):
    """
    External entry point to run the generation pipeline with optional custom config.
    """
    # 1. Merge Config
    cfg = DEFAULT_CONFIG.copy()
    if user_config:
        cfg.update(user_config)

    print("\n" + "=" * 40)
    print(f"Starting Generation with Config:")
    for k, v in cfg.items():
        if k == 'scales':
            print(f"  {k}: [Min: {v.min():.2f}, Max: {v.max():.2f}, Step: {v[1] - v[0]:.2f}]")
        else:
            print(f"  {k}: {v}")
    print("=" * 40 + "\n")

    # 2. Call Batch Generation
    run_batch_generation(
        model_ckpt=cfg['ckpt_path'],
        src_norm_path=cfg['src_norm_path'],
        tgt_norm_path=cfg['tgt_norm_path'],
        input_root_dir=cfg['input_root_dir'],
        output_root_dir=cfg['output_root_dir'],
        defect_list=cfg['defect_list'],
        scales=cfg['scales'],
        device=cfg.get('device', 'cuda:0')
    )


if __name__ == '__main__':
    # Default execution using DEFAULT_CONFIG
    run_generation()