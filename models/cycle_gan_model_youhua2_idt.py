# --coding:utf-8--
import torch
import torch.nn as nn
import itertools
from util.image_pool import ImagePool
from .base_model import BaseModel
from . import networks
import torch.nn.functional as F
from torchvision import models


# =========================================================================
# Helper Class 1: Feature Extractor Wrapper
# Wrapper to make ResNet18 return both penultimate layer features and final classification logits
# =========================================================================
class FeatureExtractorWrapper(nn.Module):
    def __init__(self, original_model):
        super(FeatureExtractorWrapper, self).__init__()
        # Extract all layers except the final fully connected layer
        self.features = nn.Sequential(*list(original_model.children())[:-1])
        self.fc = original_model.fc

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)  # (Batch, 512)
        feat = x
        logits = self.fc(x)  # (Batch, Num_Classes)
        return feat, logits


# =========================================================================
# Helper Class 2: Sinkhorn Loss (Wasserstein Distance Approximation)
# Implements efficient optimal transport for distribution alignment
# =========================================================================
class SinkhornDistance(nn.Module):
    r"""
    Given two empirical measures each with :math:`P` points,
    outputs an approximation of the Regularized OT cost using Sinkhorn algorithm.
    """

    def __init__(self, eps=0.1, max_iter=100, reduction='none'):
        super(SinkhornDistance, self).__init__()
        self.eps = eps
        self.max_iter = max_iter
        self.reduction = reduction

    def forward(self, x, y):
        # x: (Batch_Size, Dim), y: (Batch_Size, Dim)
        # The Sinkhorn algorithm takes as input two distributions (histograms).
        # Here we treat the feature/logit vectors themselves as samples from the distribution.

        # Calculate cost matrix (Euclidean distance)
        C = self._cost_matrix(x, y)  # (B, B)

        x_points = x.shape[-2]
        y_points = y.shape[-2]
        if x.dim() == 2:
            batch_size = 1
        else:
            batch_size = x.shape[0]

        # Initialize probability vectors (uniform weights)
        mu = torch.empty(batch_size, x_points, dtype=torch.float,
                         requires_grad=False).fill_(1.0 / x_points).squeeze().to(x.device)
        nu = torch.empty(batch_size, y_points, dtype=torch.float,
                         requires_grad=False).fill_(1.0 / y_points).squeeze().to(y.device)

        u = torch.zeros_like(mu)
        v = torch.zeros_like(nu)

        # Sinkhorn iterations
        P = self._sinkhorn(C, mu, nu)

        # Calculate Sinkhorn distance (inner product of Cost and Transport Plan)
        cost = torch.sum(P * C)
        return cost

    def _cost_matrix(self, x, y, p=2):
        "Returns the matrix of $|x_i - y_j|^p$."
        x_col = x.unsqueeze(1)
        y_lin = y.unsqueeze(0)
        c = torch.sum((torch.abs(x_col - y_lin)) ** p, 2)
        return c

    def _sinkhorn(self, C, mu, nu):
        # The Sinkhorn algorithm
        u = torch.ones_like(mu)
        v = torch.ones_like(nu)

        # K = exp(-C/eps)
        thresh = 10 ** (-1)  # small threshold to stop
        K = torch.exp(-C / self.eps)

        for i in range(self.max_iter):
            u1 = u
            u = mu / (torch.matmul(K, v) + 1e-8)
            v = nu / (torch.matmul(K.t(), u) + 1e-8)
            err = (u - u1).abs().sum()
            if err < thresh:
                break

        return u.unsqueeze(1) * K * v.unsqueeze(0)


# =========================================================================
# Core Model Class: CycleGAN + Sinkhorn Distribution Alignment
# =========================================================================
class CycleGANModel1(BaseModel):
    # CycleGAN + Sinkhorn Distribution Alignment(feature,logit)
    @staticmethod
    def modify_commandline_options(parser, is_train=True):
        parser.set_defaults(no_dropout=True)
        if is_train:
            parser.add_argument('--lambda_A', type=float, default=10.0, help='weight for cycle loss (A -> B -> A)')
            parser.add_argument('--lambda_B', type=float, default=10.0, help='weight for cycle loss (B -> A -> B)')
            parser.add_argument('--lambda_identity', type=float, default=0.5, help='use identity mapping.')

            # Weight for Logits Distribution Alignment (Sinkhorn)
            parser.add_argument('--lambda_dist', type=float, default=0.05,
                                help='weight for Logits Distribution Alignment (Wasserstein/Sinkhorn)')

            # Weight for Feature-level Alignment (Sinkhorn)
            parser.add_argument('--lambda_feat', type=float, default=0.01,
                                help='weight for Feature Distribution Alignment (Wasserstein/Sinkhorn)')

        return parser

    def __init__(self, opt):
        BaseModel.__init__(self, opt)
        self.loss_names = ['D_A', 'G_A', 'cycle_A', 'idt_A', 'D_B', 'G_B', 'cycle_B', 'idt_B', 'dist', 'feat']

        visual_names_A = ['real_A', 'fake_B', 'rec_A']
        visual_names_B = ['real_B', 'fake_A', 'rec_B']
        if self.isTrain and self.opt.lambda_identity > 0.0:
            visual_names_A.append('idt_B')
            visual_names_B.append('idt_A')

        self.visual_names = visual_names_A + visual_names_B

        if self.isTrain:
            self.model_names = ['G_A', 'G_B', 'D_A', 'D_B']
        else:
            self.model_names = ['G_A', 'G_B']

        # Generators
        self.netG_A = networks.define_G(opt.input_nc, opt.output_nc, opt.ngf, opt.netG, opt.norm,
                                        not opt.no_dropout, opt.init_type, opt.init_gain, self.gpu_ids)
        self.netG_B = networks.define_G(opt.output_nc, opt.input_nc, opt.ngf, opt.netG, opt.norm,
                                        not opt.no_dropout, opt.init_type, opt.init_gain, self.gpu_ids)

        # =========================================================================
        # 1. Build Task Network & Initialize Sinkhorn Loss
        # =========================================================================
        if self.isTrain:
            print('==> Building Task Network for Response Distribution Alignment...')
            base_model = models.resnet18(pretrained=False)
            num_ftrs = base_model.fc.in_features
            base_model.fc = torch.nn.Linear(num_ftrs, opt.numclasses)

            # Load pretrained weights
            path_pretrained = './Auto_eval/models/best_model_stage0.pth'
            if not opt.pretrain:
                try:
                    state_dict = torch.load(path_pretrained, map_location=self.device)
                    new_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
                    base_model.load_state_dict(new_state_dict)
                    print(f'Pretrained classifier loaded from {path_pretrained}')
                except Exception as e:
                    print(f"Error loading classifier: {e}")

            # Wrap model
            self.netC = FeatureExtractorWrapper(base_model).to(self.device)
            self.netC.eval()

            for param in self.netC.parameters():
                param.requires_grad = False

            # Initialize Queues
            self.queue_size = 100  # Sinkhorn is computationally expensive, keep queue size moderate (e.g., 100-200)

            # A. Probability Distribution Queue
            self.real_B_prob_queue = torch.zeros(self.queue_size, opt.numclasses).to(self.device)
            self.fake_B_prob_queue = torch.zeros(self.queue_size, opt.numclasses).to(self.device)

            # B. Feature Distribution Queue
            self.feat_dim = 512
            self.real_B_feat_queue = torch.zeros(self.queue_size, self.feat_dim).to(self.device)
            self.fake_B_feat_queue = torch.zeros(self.queue_size, self.feat_dim).to(self.device)

            self.real_ptr = 0
            self.fake_ptr = 0
            self.is_real_queue_full = False
            self.is_fake_queue_full = False

            # [New] Initialize Sinkhorn Loss (Wasserstein Distance)
            self.criterionSinkhorn = SinkhornDistance(eps=0.1, max_iter=100)

        if self.isTrain:
            self.netD_A = networks.define_D(opt.output_nc, opt.ndf, opt.netD,
                                            opt.n_layers_D, opt.norm, opt.init_type, opt.init_gain, self.gpu_ids)
            self.netD_B = networks.define_D(opt.input_nc, opt.ndf, opt.netD,
                                            opt.n_layers_D, opt.norm, opt.init_type, opt.init_gain, self.gpu_ids)

            if opt.lambda_identity > 0.0:
                assert (opt.input_nc == opt.output_nc)
            self.fake_A_pool = ImagePool(opt.pool_size)
            self.fake_B_pool = ImagePool(opt.pool_size)

            self.criterionGAN = networks.GANLoss(opt.gan_mode).to(self.device)
            self.criterionCycle = torch.nn.L1Loss()
            self.criterionIdt = torch.nn.L1Loss()

            self.optimizer_G = torch.optim.Adam(itertools.chain(self.netG_A.parameters(), self.netG_B.parameters()),
                                                lr=opt.lr, betas=(opt.beta1, 0.999))
            self.optimizer_D = torch.optim.Adam(itertools.chain(self.netD_A.parameters(), self.netD_B.parameters()),
                                                lr=opt.lr, betas=(opt.beta1, 0.999))
            self.optimizers.append(self.optimizer_G)
            self.optimizers.append(self.optimizer_D)

    def preprocess_for_classifier(self, img_tensor):
        img_0_1 = (img_tensor * 0.5) + 0.5
        img_0_1 = torch.clamp(img_0_1, 0, 1)
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        return (img_0_1 - mean) / std

    def update_queue(self, data, queue, ptr, is_full):
        with torch.no_grad():
            batch_size = data.shape[0]
            curr_ptr = int(ptr)
            data = data.detach()

            if curr_ptr + batch_size <= self.queue_size:
                queue[curr_ptr: curr_ptr + batch_size] = data
                new_ptr = (curr_ptr + batch_size) % self.queue_size
            else:
                tail = self.queue_size - curr_ptr
                queue[curr_ptr:] = data[:tail]
                queue[:batch_size - tail] = data[tail:]
                new_ptr = batch_size - tail
                is_full = True

            if new_ptr == 0:
                is_full = True

            return new_ptr, is_full

    def set_input(self, input):
        AtoB = self.opt.direction == 'AtoB'
        self.real_A = input['A' if AtoB else 'B'].to(self.device)
        self.real_B = input['B' if AtoB else 'A'].to(self.device)
        self.image_paths = input['A_paths' if AtoB else 'B_paths']

    def forward(self):
        self.fake_B = self.netG_A(self.real_A)
        self.rec_A = self.netG_B(self.fake_B)
        self.fake_A = self.netG_B(self.real_B)
        self.rec_B = self.netG_A(self.fake_A)

    def backward_D_basic(self, netD, real, fake):
        pred_real = netD(real)
        loss_D_real = self.criterionGAN(pred_real, True)
        pred_fake = netD(fake.detach())
        loss_D_fake = self.criterionGAN(pred_fake, False)
        loss_D = (loss_D_real + loss_D_fake) * 0.5
        loss_D.backward()
        return loss_D

    def backward_D_A(self):
        fake_B = self.fake_B_pool.query(self.fake_B)
        self.loss_D_A = self.backward_D_basic(self.netD_A, self.real_B, fake_B)

    def backward_D_B(self):
        fake_A = self.fake_A_pool.query(self.fake_A)
        self.loss_D_B = self.backward_D_basic(self.netD_B, self.real_A, fake_A)

    def backward_G(self):
        lambda_idt = self.opt.lambda_identity
        lambda_A = self.opt.lambda_A
        lambda_B = self.opt.lambda_B
        lambda_dist = self.opt.lambda_dist
        lambda_feat = self.opt.lambda_feat

        if lambda_idt > 0:
            self.idt_A = self.netG_A(self.real_B)
            self.loss_idt_A = self.criterionIdt(self.idt_A, self.real_B) * lambda_B * lambda_idt
            self.idt_B = self.netG_B(self.real_A)
            self.loss_idt_B = self.criterionIdt(self.idt_B, self.real_A) * lambda_A * lambda_idt
        else:
            self.loss_idt_A = 0
            self.loss_idt_B = 0

        self.loss_G_A = self.criterionGAN(self.netD_A(self.fake_B), True)
        self.loss_G_B = self.criterionGAN(self.netD_B(self.fake_A), True)
        self.loss_cycle_A = self.criterionCycle(self.rec_A, self.real_A) * lambda_A
        self.loss_cycle_B = self.criterionCycle(self.rec_B, self.real_B) * lambda_B

        # =========================================================================
        # 3. Distribution Alignment Logic (Sinkhorn / Wasserstein)
        # =========================================================================

        img_real_B = self.preprocess_for_classifier(self.real_B)
        img_fake_B = self.preprocess_for_classifier(self.fake_B)

        # --- A. Extract Features and Logits ---
        with torch.no_grad():
            feat_real_B, logits_real_B = self.netC(img_real_B)
            probs_real_B = F.softmax(logits_real_B, dim=1)

            # Update Real Queues
            self.real_ptr, self.is_real_queue_full = \
                self.update_queue(probs_real_B, self.real_B_prob_queue, self.real_ptr, self.is_real_queue_full)
            self.update_queue(feat_real_B, self.real_B_feat_queue, self.real_ptr - probs_real_B.shape[0], False)

        # Fake B (Requires gradients)
        feat_fake_B, logits_fake_B = self.netC(img_fake_B)
        probs_fake_B = F.softmax(logits_fake_B, dim=1)

        # Update Fake Queues (Stores history for stable distribution matching)
        self.fake_ptr, self.is_fake_queue_full = \
            self.update_queue(probs_fake_B, self.fake_B_prob_queue, self.fake_ptr, self.is_fake_queue_full)
        self.update_queue(feat_fake_B, self.fake_B_feat_queue, self.fake_ptr - probs_fake_B.shape[0], False)

        # --- B. Calculate Distribution Loss (Sinkhorn) ---
        if self.is_real_queue_full and self.is_fake_queue_full:

            # Note: For Sinkhorn, we compare the entire population (Queue) of Real vs Fake
            # We don't need the Gradient Trick anymore because we are directly optimizing the current batch
            # against the Real Queue, OR optimizing the Fake Queue against Real Queue.

            # Strategy: Optimize current batch to match the Real Queue distribution
            # This is more stable and computationally efficient than comparing Queue vs Queue

            # === Loss 1: Logits Distribution (Sinkhorn) ===
            # Compare current Fake Batch Probs vs Real Queue Probs
            # This forces current batch to fall into the high-density regions of Real B distribution
            self.loss_dist = self.criterionSinkhorn(probs_fake_B, self.real_B_prob_queue) * lambda_dist * 10.0

            # === Loss 2: Feature Distribution (Sinkhorn) ===
            # Compare current Fake Batch Features vs Real Queue Features
            self.loss_feat = self.criterionSinkhorn(feat_fake_B, self.real_B_feat_queue) * lambda_feat * 10.0

        else:
            self.loss_dist = torch.tensor(0.0).to(self.device)
            self.loss_feat = torch.tensor(0.0).to(self.device)

        # =========================================================================

        self.loss_G = self.loss_G_A + self.loss_G_B + \
                      self.loss_cycle_A + self.loss_cycle_B + \
                      self.loss_idt_A + self.loss_idt_B + \
                      self.loss_dist + self.loss_feat

        self.loss_G.backward()

    def optimize_parameters(self):
        self.forward()
        self.set_requires_grad([self.netD_A, self.netD_B], False)
        self.optimizer_G.zero_grad()
        self.backward_G()
        self.optimizer_G.step()
        self.set_requires_grad([self.netD_A, self.netD_B], True)
        self.optimizer_D.zero_grad()
        self.backward_D_A()
        self.backward_D_B()
        self.optimizer_D.step()


# =========================================================================
# Core Model Class: CycleGAN + Sinkhorn Distribution Alignment + Task-Based Identity Loss
# =========================================================================
class CycleGANModel(BaseModel):
    # CycleGAN + Sinkhorn Distribution Alignment(feature,logit)+ Task-Based Identity Loss
    @staticmethod
    def modify_commandline_options(parser, is_train=True):
        parser.set_defaults(no_dropout=True)
        if is_train:
            parser.add_argument('--lambda_A', type=float, default=10.0, help='weight for cycle loss (A -> B -> A)')
            parser.add_argument('--lambda_B', type=float, default=10.0, help='weight for cycle loss (B -> A -> B)')
            parser.add_argument('--lambda_identity', type=float, default=0.5, help='use identity mapping.')

            # Weight for Logits Distribution Alignment (Sinkhorn)
            parser.add_argument('--lambda_dist', type=float, default=0.05,
                                help='weight for Logits Distribution Alignment (Wasserstein/Sinkhorn)')

            # Weight for Feature-level Alignment (Sinkhorn)
            parser.add_argument('--lambda_feat', type=float, default=0.01,
                                help='weight for Feature Distribution Alignment (Wasserstein/Sinkhorn)')

            # [New] Weight for Task-Based Identity Consistency Loss
            parser.add_argument('--lambda_identity_dist', type=float, default=1.0,
                                help='weight for Task-Based Identity Feature Consistency')

        return parser

    def __init__(self, opt):
        BaseModel.__init__(self, opt)
        # Added 'idt_dist' to loss names
        self.loss_names = ['D_A', 'G_A', 'cycle_A', 'idt_A', 'D_B', 'G_B', 'cycle_B', 'idt_B', 'dist', 'feat',
                           'idt_dist']

        visual_names_A = ['real_A', 'fake_B', 'rec_A']
        visual_names_B = ['real_B', 'fake_A', 'rec_B']
        if self.isTrain and self.opt.lambda_identity > 0.0:
            visual_names_A.append('idt_B')
            visual_names_B.append('idt_A')

        self.visual_names = visual_names_A + visual_names_B

        if self.isTrain:
            self.model_names = ['G_A', 'G_B', 'D_A', 'D_B']
        else:
            self.model_names = ['G_A', 'G_B']

        # Generators
        self.netG_A = networks.define_G(opt.input_nc, opt.output_nc, opt.ngf, opt.netG, opt.norm,
                                        not opt.no_dropout, opt.init_type, opt.init_gain, self.gpu_ids)
        self.netG_B = networks.define_G(opt.output_nc, opt.input_nc, opt.ngf, opt.netG, opt.norm,
                                        not opt.no_dropout, opt.init_type, opt.init_gain, self.gpu_ids)

        # =========================================================================
        # 1. Build Task Network & Initialize Sinkhorn Loss
        # =========================================================================
        if self.isTrain:
            print('==> Building Task Network for Response Distribution Alignment...')
            base_model = models.resnet18(pretrained=False)
            num_ftrs = base_model.fc.in_features
            base_model.fc = torch.nn.Linear(num_ftrs, opt.numclasses)

            # Load pretrained weights
            path_pretrained = './Auto_eval/models/best_model_stage0.pth'
            if not opt.pretrain:
                try:
                    state_dict = torch.load(path_pretrained, map_location=self.device)
                    new_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
                    base_model.load_state_dict(new_state_dict)
                    print(f'Pretrained classifier loaded from {path_pretrained}')
                except Exception as e:
                    print(f"Error loading classifier: {e}")

            # Wrap model
            self.netC = FeatureExtractorWrapper(base_model).to(self.device)
            self.netC.eval()

            for param in self.netC.parameters():
                param.requires_grad = False

            # Initialize Queues
            self.queue_size = 100

            # A. Probability Distribution Queue
            self.real_B_prob_queue = torch.zeros(self.queue_size, opt.numclasses).to(self.device)
            self.fake_B_prob_queue = torch.zeros(self.queue_size, opt.numclasses).to(self.device)

            # B. Feature Distribution Queue
            self.feat_dim = 512
            self.real_B_feat_queue = torch.zeros(self.queue_size, self.feat_dim).to(self.device)
            self.fake_B_feat_queue = torch.zeros(self.queue_size, self.feat_dim).to(self.device)

            self.real_ptr = 0
            self.fake_ptr = 0
            self.is_real_queue_full = False
            self.is_fake_queue_full = False

            # Initialize Sinkhorn Loss (Wasserstein Distance)
            self.criterionSinkhorn = SinkhornDistance(eps=0.1, max_iter=100)

            # [New] Initialize MSE Loss for Identity Feature Consistency
            self.criterionIdentityDist = torch.nn.MSELoss()

        if self.isTrain:
            self.netD_A = networks.define_D(opt.output_nc, opt.ndf, opt.netD,
                                            opt.n_layers_D, opt.norm, opt.init_type, opt.init_gain, self.gpu_ids)
            self.netD_B = networks.define_D(opt.input_nc, opt.ndf, opt.netD,
                                            opt.n_layers_D, opt.norm, opt.init_type, opt.init_gain, self.gpu_ids)

            if opt.lambda_identity > 0.0:
                assert (opt.input_nc == opt.output_nc)
            self.fake_A_pool = ImagePool(opt.pool_size)
            self.fake_B_pool = ImagePool(opt.pool_size)

            self.criterionGAN = networks.GANLoss(opt.gan_mode).to(self.device)
            self.criterionCycle = torch.nn.L1Loss()
            self.criterionIdt = torch.nn.L1Loss()

            self.optimizer_G = torch.optim.Adam(itertools.chain(self.netG_A.parameters(), self.netG_B.parameters()),
                                                lr=opt.lr, betas=(opt.beta1, 0.999))
            self.optimizer_D = torch.optim.Adam(itertools.chain(self.netD_A.parameters(), self.netD_B.parameters()),
                                                lr=opt.lr, betas=(opt.beta1, 0.999))
            self.optimizers.append(self.optimizer_G)
            self.optimizers.append(self.optimizer_D)

    def preprocess_for_classifier(self, img_tensor):
        img_0_1 = (img_tensor * 0.5) + 0.5
        img_0_1 = torch.clamp(img_0_1, 0, 1)
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        return (img_0_1 - mean) / std

    def update_queue(self, data, queue, ptr, is_full):
        with torch.no_grad():
            batch_size = data.shape[0]
            curr_ptr = int(ptr)
            data = data.detach()

            if curr_ptr + batch_size <= self.queue_size:
                queue[curr_ptr: curr_ptr + batch_size] = data
                new_ptr = (curr_ptr + batch_size) % self.queue_size
            else:
                tail = self.queue_size - curr_ptr
                queue[curr_ptr:] = data[:tail]
                queue[:batch_size - tail] = data[tail:]
                new_ptr = batch_size - tail
                is_full = True

            if new_ptr == 0:
                is_full = True

            return new_ptr, is_full

    def set_input(self, input):
        AtoB = self.opt.direction == 'AtoB'
        self.real_A = input['A' if AtoB else 'B'].to(self.device)
        self.real_B = input['B' if AtoB else 'A'].to(self.device)
        self.image_paths = input['A_paths' if AtoB else 'B_paths']

    def forward(self):
        self.fake_B = self.netG_A(self.real_A)
        self.rec_A = self.netG_B(self.fake_B)
        self.fake_A = self.netG_B(self.real_B)
        self.rec_B = self.netG_A(self.fake_A)

    def backward_D_basic(self, netD, real, fake):
        pred_real = netD(real)
        loss_D_real = self.criterionGAN(pred_real, True)
        pred_fake = netD(fake.detach())
        loss_D_fake = self.criterionGAN(pred_fake, False)
        loss_D = (loss_D_real + loss_D_fake) * 0.5
        loss_D.backward()
        return loss_D

    def backward_D_A(self):
        fake_B = self.fake_B_pool.query(self.fake_B)
        self.loss_D_A = self.backward_D_basic(self.netD_A, self.real_B, fake_B)

    def backward_D_B(self):
        fake_A = self.fake_A_pool.query(self.fake_A)
        self.loss_D_B = self.backward_D_basic(self.netD_B, self.real_A, fake_A)

    def backward_G(self):
        lambda_idt = self.opt.lambda_identity
        lambda_A = self.opt.lambda_A
        lambda_B = self.opt.lambda_B
        lambda_dist = self.opt.lambda_dist
        lambda_feat = self.opt.lambda_feat
        lambda_identity_dist = self.opt.lambda_identity_dist  # [New]

        if lambda_idt > 0:
            self.idt_A = self.netG_A(self.real_B)
            self.loss_idt_A = self.criterionIdt(self.idt_A, self.real_B) * lambda_B * lambda_idt
            self.idt_B = self.netG_B(self.real_A)
            self.loss_idt_B = self.criterionIdt(self.idt_B, self.real_A) * lambda_A * lambda_idt
        else:
            self.loss_idt_A = 0
            self.loss_idt_B = 0

        self.loss_G_A = self.criterionGAN(self.netD_A(self.fake_B), True)
        self.loss_G_B = self.criterionGAN(self.netD_B(self.fake_A), True)
        self.loss_cycle_A = self.criterionCycle(self.rec_A, self.real_A) * lambda_A
        self.loss_cycle_B = self.criterionCycle(self.rec_B, self.real_B) * lambda_B

        # =========================================================================
        # 3. Distribution Alignment Logic (Sinkhorn / Wasserstein)
        # =========================================================================

        img_real_B = self.preprocess_for_classifier(self.real_B)
        img_fake_B = self.preprocess_for_classifier(self.fake_B)

        # --- A. Extract Features and Logits ---
        with torch.no_grad():
            feat_real_B, logits_real_B = self.netC(img_real_B)
            probs_real_B = F.softmax(logits_real_B, dim=1)

            # Update Real Queues
            self.real_ptr, self.is_real_queue_full = \
                self.update_queue(probs_real_B, self.real_B_prob_queue, self.real_ptr, self.is_real_queue_full)
            self.update_queue(feat_real_B, self.real_B_feat_queue, self.real_ptr - probs_real_B.shape[0], False)

        # Fake B (Requires gradients)
        feat_fake_B, logits_fake_B = self.netC(img_fake_B)
        probs_fake_B = F.softmax(logits_fake_B, dim=1)

        # Update Fake Queues (Stores history for stable distribution matching)
        self.fake_ptr, self.is_fake_queue_full = \
            self.update_queue(probs_fake_B, self.fake_B_prob_queue, self.fake_ptr, self.is_fake_queue_full)
        self.update_queue(feat_fake_B, self.fake_B_feat_queue, self.fake_ptr - probs_fake_B.shape[0], False)

        # --- B. Calculate Distribution Loss (Sinkhorn) ---
        if self.is_real_queue_full and self.is_fake_queue_full:

            # === Loss 1: Logits Distribution (Sinkhorn) ===
            self.loss_dist = self.criterionSinkhorn(probs_fake_B, self.real_B_prob_queue) * lambda_dist * 10.0

            # === Loss 2: Feature Distribution (Sinkhorn) ===
            self.loss_feat = self.criterionSinkhorn(feat_fake_B, self.real_B_feat_queue) * lambda_feat * 10.0

        else:
            self.loss_dist = torch.tensor(0.0).to(self.device)
            self.loss_feat = torch.tensor(0.0).to(self.device)

        # =========================================================================
        # 4. Task-Based Identity Consistency Loss
        # =========================================================================
        # Apply Identity mapping: G_A(Real_B) -> Identity_A (Ideally should be Real_B)
        # We want the features of Identity_A to match the features of Real_B

        img_idt_A = self.preprocess_for_classifier(self.idt_A)  # idt_A is G_A(Real_B)

        # We already have features of Real_B (feat_real_B) from step 3.A

        # Extract features of Identity_A
        feat_idt_A, _ = self.netC(img_idt_A)

        # Calculate MSE loss between features
        self.loss_idt_dist = self.criterionIdentityDist(feat_idt_A, feat_real_B) * lambda_identity_dist

        # =========================================================================

        self.loss_G = self.loss_G_A + self.loss_G_B + \
                      self.loss_cycle_A + self.loss_cycle_B + \
                      self.loss_idt_A + self.loss_idt_B + \
                      self.loss_dist + self.loss_feat + \
                      self.loss_idt_dist

        self.loss_G.backward()

    def optimize_parameters(self):
        self.forward()
        self.set_requires_grad([self.netD_A, self.netD_B], False)
        self.optimizer_G.zero_grad()
        self.backward_G()
        self.optimizer_G.step()
        self.set_requires_grad([self.netD_A, self.netD_B], True)
        self.optimizer_D.zero_grad()
        self.backward_D_A()
        self.backward_D_B()
        self.optimizer_D.step()

