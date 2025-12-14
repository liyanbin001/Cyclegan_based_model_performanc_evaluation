import torch
import torchvision.transforms.functional as TF
from glob import glob
import cv2
import random

import torchvision
import torchvision.transforms as transforms
from torchvision import datasets
import shutil
import numpy as np
from datasets import *
from PIL import Image
# from wilds.datasets.fmow_dataset import FMoWDataset
# from wilds.datasets.rxrx1_dataset import RxRx1Dataset
# from wilds.datasets.amazon_dataset import AmazonDataset
# from wilds.datasets.civilcomments_dataset import CivilCommentsDataset
# from wilds.datasets.camelyon17_dataset import Camelyon17Dataset
from transformers import BertTokenizerFast, DistilBertTokenizerFast
# from wilds.datasets.wilds_dataset import WILDSSubset
from torch.utils.data import ConcatDataset
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import os
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from pathlib import Path


class CustomHXQImageDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir_A, data_dir_B, transform=None):
        self.transform = transform

        self.data_dir_A = Path(data_dir_A)
        self.data_dir_B = Path(data_dir_B)

        self.a_files = [
            str(f) for f in self.data_dir_A.glob('*')
            if f.suffix.lower() in ['.jpg', '.png', '.jpeg']
        ]
        self.a_labels = [0] * len(self.a_files)

        self.b_files = [
            str(f) for f in self.data_dir_B.glob('*')
            if f.suffix.lower() in ['.jpg', '.png', '.jpeg']
        ]

        self.b_files.sort()
        self.b_files = self.b_files[166:]
        self.b_labels = [1] * len(self.b_files)

        self.all_files = self.a_files + self.b_files
        self.all_labels = self.a_labels + self.b_labels

    def __len__(self):
        return len(self.all_files)

    def __getitem__(self, idx):
        image_path = self.all_files[idx]
        image = Image.open(image_path).convert("RGB")
        label = self.all_labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label


def get_data(data_dir, data_dir2, data, bs, net, train=True, eval=True, max_token_length=None,
             desired_class_names=None):
    if data == "CIFAR":
        return get_cifar(bs, data_dir)

    if data == "CIFAR-100":
        return get_cifar100(bs, data_dir)

    if data == "MNIST":
        return get_mnist(bs, data_dir)

    if data == "Ours":
        return get_ours(bs, data_dir, data_dir2)
    if data == "HXQ_niu":
        return get_HXQ_niu(bs, data_dir, data_dir2)
    if data == "Ours_segment":
        return get_ours_segment(bs, data_dir, data_dir2)
    if data == "Fusion_stage":
        return get_Fusion_stage(bs, data_dir, data_dir2)
    if data == "Fusion_stage_ori":
        return get_Fusion_stage_custom_classis(bs, data_dir, data_dir2, desired_class_names)
    if data == "RSDD_stage":
        return get_RSDD(bs, data_dir, data_dir2)

    elif data == "ImageNet":
        return get_imagenet(bs, data_dir, train, eval)

    elif data == "ImageNet-200":
        return get_imagenet200(bs, data_dir, train, eval)


def get_data_ori(data_dir, data, bs, net, train=True, eval=True, max_token_length=None):
    if data == "CIFAR":
        return get_cifar(bs, data_dir)

    if data == "CIFAR-100":
        return get_cifar100(bs, data_dir)

    if data == "MNIST":
        return get_mnist(bs, data_dir)


    elif data == "ImageNet":
        return get_imagenet(bs, data_dir, train, eval)

    elif data == "ImageNet-200":
        return get_imagenet200(bs, data_dir, train, eval)


def get_ours(batch_size, data_dir, data_dir2):
    from torch.utils.data import DataLoader
    cifar_c = ["defect", "normal"]
    severities = [1, 2, 3, 4, 5]
    transform_train = transforms.Compose([
        # transforms.Resize((256,256)),
        transforms.RandomCrop(256),
        # transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        # transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))

    ])

    transform_test = transforms.Compose([
        # transforms.Resize((256,256)),
        transforms.RandomCrop(256),
        transforms.ToTensor(),
        # transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))

    ])

    trainset = datasets.ImageFolder(root=f'{data_dir}/train', transform=transform_train)
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True)

    # trainset = torchvision.datasets.CIFAR10(root=f"{data_dir}/", train=True, download=True,\
    # 	 transform=transform_train)
    # trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True,\
    # 	 num_workers=2)

    testsets = []
    testloaders = []

    testsetv1 = datasets.ImageFolder(root=f'{data_dir}/test', transform=transform_test)
    testloaderv1 = DataLoader(testsetv1, batch_size=batch_size, shuffle=False)

    # CIFARv1x
    # testsetv1 = torchvision.datasets.CIFAR10(root=f"{data_dir}/", train=False, download=True,\
    # 	 transform=transform_test)
    # testloaderv1 = torch.utils.data.DataLoader(testsetv1, batch_size=batch_size, shuffle=True,\
    # 	 num_workers=2)

    # CIFARv2
    testsetv2 = datasets.ImageFolder(root=f'{data_dir2}/test', transform=transform_test)
    testloaderv2 = DataLoader(testsetv2, batch_size=batch_size, shuffle=False)

    # testsetv2 = CIFAR10v2(root=f"{data_dir}/cifar10v2/", train=True, download=True,\
    # 	 transform=transform_test) 											# Train is true to get 10k points
    # testloaderv2 = torch.utils.data.DataLoader(testsetv2, batch_size=batch_size, shuffle=True,\
    # 	 num_workers=2)

    testsets.append(testsetv1)
    testsets.append(testsetv2)

    testloaders.append(testloaderv1)
    testloaders.append(testloaderv2)

    return trainset, trainloader, testsets, testloaders


def get_HXQ_niu(batch_size, data_dir, data_defect_test1, data_normal_test1, data_defect_test2, data_normal_test2):
    from torch.utils.data import DataLoader
    transform_train = transforms.Compose([
        # transforms.Resize((256,256)),
        transforms.RandomCrop(256),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    transform_test = transforms.Compose([
        # transforms.Resize((256,256)),
        transforms.RandomCrop(256),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    trainset = datasets.ImageFolder(root=data_dir, transform=transform_train)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)

    testsets = []
    testloaders = []

    # data_dir_A = f"/home/liweifeng/PycharmProjects/Drift_detection_uncertatin/data/Stage_data/Data_Normal0/images/"
    # data_dir_B = f"/home/liweifeng/PycharmProjects/Drift_detection_uncertatin/data/Stage_data/Dataset0/test/images/"
    data_dir_A = data_defect_test1
    data_dir_B = data_normal_test1
    testsetv1 = CustomHXQImageDataset(data_dir_A=data_dir_A, data_dir_B=data_dir_B, transform=transform_test)
    testloaderv1 = torch.utils.data.DataLoader(testsetv1, batch_size=batch_size, shuffle=True,
                                               num_workers=2)
    testsets.append(testsetv1)
    testloaders.append(testloaderv1)

    # data_dir_A = f"/home/liweifeng/PycharmProjects/Drift_detection_uncertatin/data/Stage_data/Data_Normal1/images/"
    # data_dir_B = f"/home/liweifeng/PycharmProjects/Drift_detection_uncertatin/data/Stage_data/Dataset1/test/images/"
    data_dir_A = data_defect_test2
    data_dir_B = data_normal_test2
    testsetv2 = CustomHXQImageDataset(data_dir_A=data_dir_A, data_dir_B=data_dir_B, transform=transform_test)
    testloaderv2 = torch.utils.data.DataLoader(testsetv2, batch_size=batch_size, shuffle=True,
                                               num_workers=2)
    testsets.append(testsetv2)
    testloaders.append(testloaderv2)

    # trainset = datasets.ImageFolder(root=f'{data_dir}/train', transform=transform_train)
    # trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True)

    # testsets = []
    # testloaders = []
    # testsetv1 = datasets.ImageFolder(root=f'{data_dir}/test', transform=transform_test)
    # testloaderv1 = DataLoader(testsetv1, batch_size=batch_size, shuffle=False)
    #
    # # CIFARv2
    # testsetv2 = datasets.ImageFolder(root=f'{data_dir2}/test', transform=transform_test)
    # testloaderv2 = DataLoader(testsetv2, batch_size=batch_size, shuffle=False)
    #
    #
    # testsets.append(testsetv1)
    # testsets.append(testsetv2)
    #
    # testloaders.append(testloaderv1)
    # testloaders.append(testloaderv2)

    return trainset, trainloader, testsets, testloaders


def get_ours_segment(batch_size, data_dir, data_dir2):
    from albumentations.augmentations import transforms
    from albumentations.core.composition import Compose, OneOf

    transform_test = Compose([
        # transforms.Resize(config['input_h'], config['input_w']),
        transforms.Normalize(),
    ])
    # Data loading code
    path = '/home/liweifeng/PycharmProjects/Datasets/Fusion_stage1_gen/'
    img_ids = glob(os.path.join(data_dir, 'images', '*' + '.png'))
    val_img_ids1 = [os.path.splitext(os.path.basename(p))[0] for p in img_ids]
    img_ids = glob(os.path.join(data_dir2, 'images', '*' + '.png'))
    val_img_ids2 = [os.path.splitext(os.path.basename(p))[0] for p in img_ids]

    val_transform = Compose([
        transforms.Normalize(),
    ])

    testsetv1 = Dataset(
        img_ids=val_img_ids1,
        img_dir=os.path.join(data_dir, 'images', ),
        mask_dir=os.path.join(data_dir, 'masks', ),
        img_ext='.png',
        mask_ext='.png',
        num_classes=2,
        transform=val_transform)

    testloaderv1 = torch.utils.data.DataLoader(
        testsetv1,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        drop_last=False)

    testsetv2 = Dataset(
        img_ids=val_img_ids2,
        img_dir=os.path.join(data_dir, 'images'),
        mask_dir=os.path.join(data_dir, 'masks'),
        img_ext='.png',
        mask_ext='.png',
        num_classes=2,
        transform=val_transform)

    testloaderv2 = torch.utils.data.DataLoader(
        testsetv2,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        drop_last=False)

    testsets = []
    testloaders = []

    testsets.append(testsetv1)
    testsets.append(testsetv2)

    testloaders.append(testloaderv1)
    testloaders.append(testloaderv2)

    return testsets, testloaders


class Dataset(torch.utils.data.Dataset):
    """Crop datasets"""

    def __init__(self, img_ids, img_dir, mask_dir, img_ext, mask_ext, num_classes, transform=None):
        """
        Args:
            img_ids (list): Image ids.
            img_dir (str): Image file directory.
            mask_dir (str): Mask file directory.
            img_ext (str): Image file extension.
            mask_ext (str): Mask file extension.
            num_classes (int): Number of classes.
            transform (albumentations.Compose, optional): Compose transforms. Defaults to None.

        Note:
            Make sure to put the files as the following structure:
            <dataset name>
            ������ images
                ������ 0a7e06.jpg
                ������ 0aab0a.jpg
                ������ 0b1761.jpg
                ������ ...
            ������ masks
                ������ 0
                ��   ������ 0a7e06.png
                ��   ������ 0aab0a.png
                ��   ������ ...
                ������ 1
                ��   ������ 0a7e06.png
                ��   ������ 0aab0a.png
                ��   ������ ...
                ������ ...
        """
        self.img_ids = img_ids
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_ext = img_ext
        self.mask_ext = mask_ext
        self.num_classes = num_classes
        self.transform = transform

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        img_id = self.img_ids[idx]

        # Read image
        img = cv2.imread(os.path.join(self.img_dir, img_id + self.img_ext))
        img = cv2.resize(img, (256, 256))  # DAGM dataset resized to 256x256

        # Clean up image ID
        img_id = img_id.replace('_434', '')
        img_id = img_id.replace('_x50_SR', '')

        # Read and process mask
        label = cv2.imread(os.path.join(self.mask_dir, img_id + self.mask_ext), cv2.IMREAD_GRAYSCALE)
        label = cv2.resize(label, (256, 256))

        label[label >= 128] = 255
        label[label < 128] = 0

        mask = [label[..., None]]  # Add channel dimension
        mask = np.dstack(mask)  # Stack along depth

        # Apply augmentations if available
        if self.transform is not None:
            augmented = self.transform(image=img, mask=mask)
            img = augmented['image']
            mask = augmented['mask']

        # Normalize and transpose to CHW format
        img = img.astype('float32') / 255
        img = img.transpose(2, 0, 1)  # HWC -> CHW

        mask = mask.astype('float32') / 255
        mask = mask.transpose(2, 0, 1)  # HWC -> CHW

        return img, mask, {'img_id': img_id}


def get_Fusion_stage(batch_size, data_dir, data_dir2):
    from torch.utils.data import DataLoader
    cifar_c = ["defect", "normal"]
    severities = [1, 2, 3, 4, 5]
    # transform_train = transforms.Compose([
    # 	transforms.Resize((256,512)),
    # 	transforms.RandomHorizontalFlip(),
    # 	transforms.ToTensor(),
    # 	transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    #
    # ])
    # transform_test = transforms.Compose([
    # 	transforms.Resize((256,512)),
    # 	transforms.ToTensor(),
    # 	transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    #
    # ])

    transform_train = transforms.Compose([
        transforms.Resize((256, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))

    ])
    transform_test = transforms.Compose([
        transforms.Resize((256, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))

    ])

    trainset = datasets.ImageFolder(root=f'{data_dir}/train', transform=transform_train)
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True)

    testsets = []
    testloaders = []

    testsetv1 = datasets.ImageFolder(root=f'{data_dir}/test', transform=transform_test)
    testloaderv1 = DataLoader(testsetv1, batch_size=batch_size, shuffle=False)

    # CIFARv2
    testsetv2 = datasets.ImageFolder(root=f'{data_dir2}/test/', transform=transform_test)
    testloaderv2 = DataLoader(testsetv2, batch_size=batch_size, shuffle=False)

    testsets.append(testsetv1)
    testsets.append(testsetv2)

    testloaders.append(testloaderv1)
    testloaders.append(testloaderv2)

    return trainset, trainloader, testsets, testloaders


class CustomImageFolder(Dataset):
    def __init__(self, root_dir, transform=None, desired_classes=None):
        self.root_dir = root_dir
        self.transform = transform
        self.desired_classes = desired_classes if desired_classes else sorted(os.listdir(root_dir))
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.desired_classes)}
        self.samples = []
        for target_class in self.desired_classes:
            class_dir = os.path.join(self.root_dir, target_class)
            if not os.path.isdir(class_dir):
                raise ValueError(f"Directory does not exist: {class_dir}")
            for fname in os.listdir(class_dir):
                path = os.path.join(class_dir, fname)
                if path.lower().endswith(('.png', '.jpg', '.jpeg', '.tiff', '.bmp')):
                    self.samples.append((path, self.class_to_idx[target_class]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert('RGB')  # ������ PIL ����
        if self.transform:
            image = self.transform(image)
        return image, label


class CustomImageFolder2(Dataset):
    def __init__(self, root_dir, transform=None, desired_classes=None, samples_per_class=None):
        """
        Args:
            root_dir (str): ������������������������������������
            transform (callable, optional): ������������
            desired_classes (list, optional): �������������������� ['class1', 'class2']
            samples_per_class (dict, optional): ������������������������ {'class1': 85, 'class2': 94}
        """
        self.root_dir = root_dir
        self.transform = transform
        self.desired_classes = desired_classes if desired_classes else sorted(os.listdir(root_dir))
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.desired_classes)}
        self.samples_per_class = samples_per_class or {}

        self.samples = []

        for target_class in self.desired_classes:
            class_dir = os.path.join(root_dir, target_class)
            if not os.path.isdir(class_dir):
                raise ValueError(f"Directory does not exist: {class_dir}")

            # ��������������������������
            all_files = [
                fname for fname in os.listdir(class_dir)
                if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.tiff', '.bmp'))
            ]

            # ������������������������������������
            num_samples = self.samples_per_class.get(target_class, len(all_files))
            selected_files = random.sample(all_files, min(num_samples, len(all_files)))

            # ��������������
            for fname in selected_files:
                path = os.path.join(class_dir, fname)
                self.samples.append((path, self.class_to_idx[target_class]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, target = self.samples[idx]
        image = Image.open(path).convert('RGB')  # ����������
        if self.transform:
            image = self.transform(image)
        return image, target


def get_Fusion_stage_custom_classis(batch_size, data_dir, data_dir2, desired_class_names):
    from torch.utils.data import DataLoader
    # transform_train = transforms.Compose([
    # 	# transforms.Resize((512,256)),
    # 	transforms.Resize((256, 512)),
    # 	# transforms.RandomCrop(256),
    # 	# transforms.RandomHorizontalFlip(),
    # 	transforms.ToTensor(),
    # 	transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    # ])
    # transform_test = transforms.Compose([
    # 	# transforms.Resize((512,256)),
    # 	transforms.Resize((256, 512)),
    # 	# transforms.RandomCrop(256),
    # 	transforms.ToTensor(),
    # 	transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    # ])

    transform_train = transforms.Compose([
        transforms.Resize((256, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))

    ])
    transform_test = transforms.Compose([
        transforms.Resize((256, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))

    ])

    trainset = datasets.ImageFolder(root=f'{data_dir}/train', transform=transform_train)
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True)

    testsets = []
    testloaders = []

    testsetv1 = datasets.ImageFolder(root=f'{data_dir}/test', transform=transform_test)
    testloaderv1 = DataLoader(testsetv1, batch_size=batch_size, shuffle=False)

    # testsetv2 = datasets.ImageFolder(root=f'{data_dir2}/test_base', transform=transform_test)
    # testloaderv2 = DataLoader(testsetv2, batch_size=batch_size, shuffle=False)
    # testsetv2 = CustomImageFolder(
    # 	root_dir=f'{data_dir2}/test',
    # 	transform=transform_test,
    # 	desired_classes=desired_class_names
    # )
    # testsetv2 = CustomImageFolder(
    # 	root_dir=f'{data_dir2}',
    # 	transform=transform_test,
    # 	desired_classes=desired_class_names
    # )
    testsetv2 = CustomImageFolder2(
        root_dir=f'{data_dir2}',
        transform=transform_test,
        desired_classes=desired_class_names,
        samples_per_class={'defect': 125, 'normal': 125}  # 2:125,125;3:125,125; 4:120,132 ; 5:109,112 ; 6:85,94
    )

    testloaderv2 = DataLoader(testsetv2, batch_size=batch_size, shuffle=False)

    # CIFARv2
    # testsetv2 = datasets.ImageFolder(root=f'{data_dir2}/test/', transform=transform_test)
    # testloaderv2 = DataLoader(testsetv2, batch_size=batch_size, shuffle=False)

    testsets.append(testsetv1)
    testsets.append(testsetv2)

    testloaders.append(testloaderv1)
    testloaders.append(testloaderv2)

    return trainset, trainloader, testsets, testloaders


def get_Fusion_stage_256(batch_size, data_dir, data_dir2):
    from torch.utils.data import DataLoader
    cifar_c = ["defect", "normal"]
    severities = [1, 2, 3, 4, 5]
    transform_train = transforms.Compose([
        transforms.Resize((256, 256)),
        # transforms.RandomCrop(256),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    transform_test = transforms.Compose([
        transforms.Resize((256, 256)),
        # transforms.RandomCrop(256),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    trainset = datasets.ImageFolder(root=f'{data_dir}/train', transform=transform_train)
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True)

    # trainset = torchvision.datasets.CIFAR10(root=f"{data_dir}/", train=True, download=True,\
    # 	 transform=transform_train)
    # trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True,\
    # 	 num_workers=2)

    testsets = []
    testloaders = []

    testsetv1 = datasets.ImageFolder(root=f'{data_dir}/test', transform=transform_test)
    testloaderv1 = DataLoader(testsetv1, batch_size=batch_size, shuffle=False)

    # CIFARv1x
    # testsetv1 = torchvision.datasets.CIFAR10(root=f"{data_dir}/", train=False, download=True,\
    # 	 transform=transform_test)
    # testloaderv1 = torch.utils.data.DataLoader(testsetv1, batch_size=batch_size, shuffle=True,\
    # 	 num_workers=2)

    # CIFARv2
    testsetv2 = datasets.ImageFolder(root=f'{data_dir2}/test', transform=transform_test)
    testloaderv2 = DataLoader(testsetv2, batch_size=batch_size, shuffle=False)

    # testsetv2 = CIFAR10v2(root=f"{data_dir}/cifar10v2/", train=True, download=True,\
    # 	 transform=transform_test) 											# Train is true to get 10k points
    # testloaderv2 = torch.utils.data.DataLoader(testsetv2, batch_size=batch_size, shuffle=True,\
    # 	 num_workers=2)

    testsets.append(testsetv1)
    testsets.append(testsetv2)

    testloaders.append(testloaderv1)
    testloaders.append(testloaderv2)

    return trainset, trainloader, testsets, testloaders


def get_RSDD(batch_size, data_dir, data_dir2):
    from torch.utils.data import DataLoader
    RSDD_c = ["defect", "normal"]
    transform_train = transforms.Compose([
        transforms.Resize((64, 64)),
        # transforms.RandomCrop(256),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    transform_test = transforms.Compose([
        transforms.Resize((64, 64)),
        # transforms.RandomCrop(256),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    trainset = datasets.ImageFolder(root=f'{data_dir}/train', transform=transform_train)
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True)

    # trainset = torchvision.datasets.CIFAR10(root=f"{data_dir}/", train=True, download=True,\
    # 	 transform=transform_train)
    # trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True,\
    # 	 num_workers=2)

    testsets = []
    testloaders = []

    testsetv1 = datasets.ImageFolder(root=f'{data_dir}/test', transform=transform_test)
    testloaderv1 = DataLoader(testsetv1, batch_size=batch_size, shuffle=False)

    # CIFARv1x
    # testsetv1 = torchvision.datasets.CIFAR10(root=f"{data_dir}/", train=False, download=True,\
    # 	 transform=transform_test)
    # testloaderv1 = torch.utils.data.DataLoader(testsetv1, batch_size=batch_size, shuffle=True,\
    # 	 num_workers=2)

    # CIFARv2
    testsetv2 = datasets.ImageFolder(root=f'{data_dir2}/test', transform=transform_test)
    testloaderv2 = DataLoader(testsetv2, batch_size=batch_size, shuffle=False)

    # testsetv2 = CIFAR10v2(root=f"{data_dir}/cifar10v2/", train=True, download=True,\
    # 	 transform=transform_test) 											# Train is true to get 10k points
    # testloaderv2 = torch.utils.data.DataLoader(testsetv2, batch_size=batch_size, shuffle=True,\
    # 	 num_workers=2)

    testsets.append(testsetv1)
    testsets.append(testsetv2)

    testloaders.append(testloaderv1)
    testloaders.append(testloaderv2)

    return trainset, trainloader, testsets, testloaders


def get_mnist(batch_size, data_dir):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))])

    transform_gray = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize(28),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))])

    trainset = torchvision.datasets.MNIST(root=f"{data_dir}/", train=True, download=True, transform=transform)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=False, \
                                              num_workers=2)

    testsetv1 = torchvision.datasets.MNIST(root=f"{data_dir}/", train=False, download=True, transform=transform)
    testloaderv1 = torch.utils.data.DataLoader(testsetv1, batch_size=batch_size, shuffle=False, \
                                               num_workers=2)

    testsetv2_1 = torchvision.datasets.SVHN(root=f"{data_dir}/", split='train', download=True, transform=transform_gray)
    testsetv2_2 = torchvision.datasets.SVHN(root=f"{data_dir}/", split='test', download=True, transform=transform_gray)
    testsetv2 = torch.utils.data.ConcatDataset([testsetv2_1, testsetv2_2])

    testloaderv2 = torch.utils.data.DataLoader(testsetv2, batch_size=batch_size, shuffle=True, \
                                               num_workers=2)

    testsetv3_1 = USPS(root=f"{data_dir}/", train=True, download=True, transform=transform)
    testsetv3_2 = USPS(root=f"{data_dir}/", train=False, download=True, transform=transform)
    testsetv3 = torch.utils.data.ConcatDataset([testsetv3_1, testsetv3_2])

    testloaderv3 = torch.utils.data.DataLoader(testsetv3, batch_size=batch_size, shuffle=True, \
                                               num_workers=2)

    testsetv4 = torchvision.datasets.QMNIST(root=f"{data_dir}/", train=False, download=True, transform=transform)
    testloaderv4 = torch.utils.data.DataLoader(testsetv4, batch_size=batch_size, shuffle=True, \
                                               num_workers=2)

    testsets = []
    testloaders = []

    testsets.append(testsetv1)
    testsets.append(testsetv2)
    testsets.append(testsetv3)
    testsets.append(testsetv4)

    testloaders.append(testloaderv1)
    testloaders.append(testloaderv2)
    testloaders.append(testloaderv3)
    testloaders.append(testloaderv4)

    return trainset, trainloader, testsets, testloaders


def get_cifar(batch_size, data_dir):
    cifar_c = ["fog", "frost", "motion_blur", "brightness", "zoom_blur", "snow", "defocus_blur", "glass_blur", \
               "gaussian_noise", "shot_noise", "impulse_noise", "contrast", "elastic_transform", "pixelate", \
               "jpeg_compression", "speckle_noise", "spatter", "gaussian_blur", "saturate"]
    severities = [1, 2, 3, 4, 5]

    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    trainset = torchvision.datasets.CIFAR10(root=f"{data_dir}/", train=True, download=True, \
                                            transform=transform_train)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, \
                                              num_workers=2)

    testsets = []
    testloaders = []

    # CIFARv1x
    testsetv1 = torchvision.datasets.CIFAR10(root=f"{data_dir}/", train=False, download=True, \
                                             transform=transform_test)
    testloaderv1 = torch.utils.data.DataLoader(testsetv1, batch_size=batch_size, shuffle=True, \
                                               num_workers=2)

    # CIFARv2
    testsetv2 = CIFAR10v2(root=f"{data_dir}/cifar10v2/", train=True, download=True, \
                          transform=transform_test)  # Train is true to get 10k points
    testloaderv2 = torch.utils.data.DataLoader(testsetv2, batch_size=batch_size, shuffle=True, \
                                               num_workers=2)

    testsets.append(testsetv1)
    testsets.append(testsetv2)

    testloaders.append(testloaderv1)
    testloaders.append(testloaderv2)

    # for data in cifar_c:
    # 	for severity in severities:
    # 		testset = CIFAR10_C(root=f"{data_dir}/CIFAR-10-C/", data_type=data, severity=severity, transform=transform_test)
    # 		testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=True,\
    # 			 num_workers=2)

    # 		testsets.append(testset)
    # 		testloaders.append(testloader)

    return trainset, trainloader, testsets, testloaders


def get_cifar100(batch_size, data_dir):
    cifar_c = ["fog", "frost", "motion_blur", "brightness", "zoom_blur", "snow", "defocus_blur", "glass_blur", \
               "gaussian_noise", "shot_noise", "impulse_noise", "contrast", "elastic_transform", "pixelate", \
               "jpeg_compression", "speckle_noise", "spatter", "gaussian_blur", "saturate"]
    severities = [1, 2, 3, 4, 5]

    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    trainset = torchvision.datasets.CIFAR100(root=f"{data_dir}/", train=True, download=True, \
                                             transform=transform_train)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, \
                                              num_workers=2)

    testsets = []
    testloaders = []

    # CIFARv1x
    testsetv1 = torchvision.datasets.CIFAR100(root=f"{data_dir}/", train=False, download=True, \
                                              transform=transform_test)
    testloaderv1 = torch.utils.data.DataLoader(testsetv1, batch_size=batch_size, shuffle=True, \
                                               num_workers=2)

    # CIFARv2
    testsets.append(testsetv1)

    testloaders.append(testloaderv1)

    for data in cifar_c:
        for severity in severities:
            testset = CIFAR10_C(root=f"{data_dir}/CIFAR-100-C/", data_type=data, severity=severity,
                                transform=transform_test)
            testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=True, \
                                                     num_workers=2)

            testsets.append(testset)
            testloaders.append(testloader)

    return trainset, trainloader, testsets, testloaders


# def get_camelyon17(batch_size, data_dir):
#
#
# 	dataset = Camelyon17Dataset(download=True, root_dir=f"{data_dir}/")
#
# 	transform = transforms.Compose([
# 		transforms.ToTensor(),
# 		transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
# 		])
#
# 	trainset = dataset.get_subset('train', transform = transform)
# 	trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True,\
# 		 num_workers=2)
#
#
# 	testsets = []
# 	testloaders = []
#
# 	testsetv1 = dataset.get_subset('id_val', transform = transform)
# 	testloaderv1 = torch.utils.data.DataLoader(testsetv1, batch_size=batch_size, shuffle=True,\
# 		 num_workers=2)
#
#
# 	testsetv2 = dataset.get_subset('val', transform = transform)
# 	testloaderv2 = torch.utils.data.DataLoader(testsetv2, batch_size=batch_size, shuffle=True,\
# 		 num_workers=2)
#
# 	testsetv3 = dataset.get_subset('test', transform = transform)
# 	testloaderv3 = torch.utils.data.DataLoader(testsetv3, batch_size=batch_size, shuffle=True,\
# 		 num_workers=2)
#
# 	testsets.append(testsetv1)
# 	testsets.append(testsetv2)
# 	testsets.append(testsetv3)
#
# 	testloaders.append(testloaderv1)
# 	testloaders.append(testloaderv2)
# 	testloaders.append(testloaderv3)
#
# 	return trainset, trainloader, testsets, testloaders

# def get_fmow(batch_size, data_dir):
#
# 	dataset = FMoWDataset(download=True, root_dir=f"{data_dir}", use_ood_val=True)
#
# 	transform = transforms.Compose([
# 		transforms.ToTensor(),
# 		transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
# 		])
#
# 	trainset = dataset.get_subset('train', transform = transform)
# 	trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True,\
# 		 num_workers=2)
#
# 	testsets = []
# 	testloaders = []
#
# 	testsetv1 = dataset.get_subset('id_val', transform = transform)
# 	testsetv2 = dataset.get_subset('val', transform = transform)
# 	testsetv3 = dataset.get_subset('test', transform = transform)
#
# 	testsets.append(testsetv1)
# 	testsets.append(testsetv2)
# 	testsets.append(testsetv3)
#
# 	def get_groups(testset):
# 		groups = dataset._eval_groupers['region'].metadata_to_group(testset.metadata_array)
# 		group_testset = []
# 		for i in range(5):
# 			idx = np.where(groups==i)[0]
# 			group_testset.append(WILDSSubset(testset, idx, None))
#
# 		return group_testset
#
# 	testsetv2_groups = get_groups(testsetv2)
# 	testsetv3_groups = get_groups(testsetv3)
#
# 	testsets.extend(testsetv2_groups)
# 	testsets.extend(testsetv3_groups)
#
#
# 	for set in testsets:
# 		testloaders.append(torch.utils.data.DataLoader(set, batch_size=batch_size, shuffle=True,\
# 			 num_workers=2))
#
# 	return trainset, trainloader, testsets, testloaders

def initialize_rxrx1_transform(is_training):
    def standardize(x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=(1, 2))
        std = x.std(dim=(1, 2))
        std[std == 0.] = 1.
        return TF.normalize(x, mean, std)

    t_standardize = transforms.Lambda(lambda x: standardize(x))

    angles = [0, 90, 180, 270]

    def random_rotation(x: torch.Tensor) -> torch.Tensor:
        angle = angles[torch.randint(low=0, high=len(angles), size=(1,))]
        if angle > 0:
            x = TF.rotate(x, angle)
        return x

    t_random_rotation = transforms.Lambda(lambda x: random_rotation(x))

    if is_training:
        transforms_ls = [
            t_random_rotation,
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            t_standardize,
        ]
    else:
        transforms_ls = [
            transforms.ToTensor(),
            t_standardize,
        ]
    transform = transforms.Compose(transforms_ls)
    return transform


# def get_rxrx1(batch_size, data_dir):
#
# 	dataset = RxRx1Dataset(download=True, root_dir=f"{data_dir}")
#
#
# 	trainset = dataset.get_subset('train', transform = initialize_rxrx1_transform(True))
# 	trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True,\
# 		 num_workers=2)
#
# 	testsets = []
# 	testloaders = []
#
# 	testsetv1 = dataset.get_subset('id_test', transform = initialize_rxrx1_transform(False))
# 	testloaderv1 = torch.utils.data.DataLoader(testsetv1, batch_size=batch_size, shuffle=True,\
# 		 num_workers=2)
#
#
# 	testsetv2 = dataset.get_subset('val', transform = initialize_rxrx1_transform(False))
# 	testloaderv2 = torch.utils.data.DataLoader(testsetv2, batch_size=batch_size, shuffle=True,\
# 		 num_workers=2)
#
# 	testsetv3 = dataset.get_subset('test', transform = initialize_rxrx1_transform(False))
# 	testloaderv3 = torch.utils.data.DataLoader(testsetv3, batch_size=batch_size, shuffle=True,\
# 		 num_workers=2)
#
# 	testsets.append(testsetv1)
# 	testsets.append(testsetv2)
# 	testsets.append(testsetv3)
#
# 	testloaders.append(testloaderv1)
# 	testloaders.append(testloaderv2)
# 	testloaders.append(testloaderv3)
#
# 	return trainset, trainloader, testsets, testloaders

def getBertTokenizer(model):
    if model == 'bert-base-uncased':
        tokenizer = BertTokenizerFast.from_pretrained(model)
    elif model == 'distilbert-base-uncased':
        tokenizer = DistilBertTokenizerFast.from_pretrained(model)
    else:
        raise ValueError(f'Model: {model} not recognized.')

    return tokenizer


def initialize_bert_transform(net, max_token_length=512):
    # assert 'bert' in config.model
    # assert config.max_token_length is not None

    tokenizer = getBertTokenizer(net)

    def transform(text):
        tokens = tokenizer(
            text,
            padding='max_length',
            truncation=True,
            max_length=max_token_length,
            return_tensors='pt')
        if net == 'bert-base-uncased':
            x = torch.stack(
                (tokens['input_ids'],
                 tokens['attention_mask'],
                 tokens['token_type_ids']),
                dim=2)
        elif net == 'distilbert-base-uncased':
            x = torch.stack(
                (tokens['input_ids'],
                 tokens['attention_mask']),
                dim=2)
        x = torch.squeeze(x, dim=0)  # First shape dim is always 1
        return x

    return transform


# def get_amazon(batch_size, data_dir, net, max_token_length):
#
#
# 	dataset = AmazonDataset(download=True, root_dir=f"{data_dir}")
#
#
# 	trainset = dataset.get_subset('train', transform = initialize_bert_transform(net, max_token_length))
# 	trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True,\
# 		 num_workers=2)
#
# 	testsets = []
# 	testloaders = []
#
# 	testsetv1 = dataset.get_subset('id_val', transform =  initialize_bert_transform(net, max_token_length) )
# 	testloaderv1 = torch.utils.data.DataLoader(testsetv1, batch_size=batch_size, shuffle=True,\
# 		 num_workers=2)
#
#
# 	testsetv2 = dataset.get_subset('val', transform =  initialize_bert_transform(net, max_token_length) )
# 	testloaderv2 = torch.utils.data.DataLoader(testsetv2, batch_size=batch_size, shuffle=True,\
# 		 num_workers=2)
#
# 	testsetv3 = dataset.get_subset('test', transform =  initialize_bert_transform(net, max_token_length))
# 	testloaderv3 = torch.utils.data.DataLoader(testsetv3, batch_size=batch_size, shuffle=True,\
# 		 num_workers=2)
#
# 	testsets.append(testsetv1)
# 	testsets.append(testsetv2)
# 	testsets.append(testsetv3)
#
# 	testloaders.append(testloaderv1)
# 	testloaders.append(testloaderv2)
# 	testloaders.append(testloaderv3)
#
# 	return trainset, trainloader, testsets, testloaders
#
#
# def get_civilcomments(batch_size, data_dir, net, max_token_length):
#
# 	dataset = CivilCommentsDataset(download=True, root_dir=f"{data_dir}")
#
# 	trainset = dataset.get_subset('train', transform = initialize_bert_transform(net, max_token_length) )
# 	trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True,\
# 		 num_workers=2)
#
# 	testsets = []
# 	testloaders = []
#
# 	testsetv2 = dataset.get_subset('val', transform = initialize_bert_transform(net, max_token_length) )
#
# 	testsetv3 = dataset.get_subset('test', transform = initialize_bert_transform(net, max_token_length) )
#
# 	# testsets.append(testsetv1)
# 	testsets.append(testsetv2)
# 	testsets.append(testsetv3)
#
# 	def get_groups(testset):
# 		group_testset = []
# 		for i in range(7):
# 			groups = dataset._eval_groupers[i].metadata_to_group(testset.metadata_array)
#
# 			idx = np.where(groups==1)[0]
# 			group_testset.append(WILDSSubset(testset, idx, transform = None ))
#
# 			idx = np.where(groups==3)[0]
# 			group_testset.append(WILDSSubset(testset, idx, transform = None ))
#
# 		return group_testset
#
# 	testsetv3_groups = get_groups(testsetv3)
#
# 	testsets.extend(testsetv3_groups)
#
# 	for set in testsets:
# 		testloaders.append(torch.utils.data.DataLoader(set, batch_size=batch_size, shuffle=True,\
# 			 num_workers=2))
#
# 	return trainset, trainloader, testsets, testloaders


def get_imagenet(batch_size, data_dir, train=False, eval=True):
    imagenet_c = ["fog", "frost", "motion_blur", "brightness", "zoom_blur", "snow", "defocus_blur", "glass_blur", \
                  "gaussian_noise", "shot_noise", "impulse_noise", "contrast", "elastic_transform", "pixelate", \
                  "jpeg_compression", "speckle_noise", "spatter", "gaussian_blur", "saturate"]
    severities = [1, 2, 3, 4, 5]

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    trainset = None
    trainloader = None

    if train:
        trainset = torchvision.datasets.ImageFolder(f"{data_dir}/imagenetv1/train/", transform=transform)
        trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, \
                                                  num_workers=2)

    testsets = []
    testloaders = []

    if eval:
        testsetv1 = torchvision.datasets.ImageFolder(f"{data_dir}/imagenetv1/val/", transform=transform)
        testloaderv1 = torch.utils.data.DataLoader(testsetv1, batch_size=batch_size, shuffle=True, \
                                                   num_workers=2)

        testsetv2 = torchvision.datasets.ImageFolder(f"{data_dir}/imagenetv2/imagenetv2-matched-frequency-format-val/",
                                                     transform=transform)
        testloaderv2 = torch.utils.data.DataLoader(testsetv2, batch_size=batch_size, shuffle=True, \
                                                   num_workers=2)

        testsetv2_1 = torchvision.datasets.ImageFolder(f"{data_dir}/imagenetv2/imagenetv2-threshold0.7-format-val/",
                                                       transform=transform)
        testloaderv2_1 = torch.utils.data.DataLoader(testsetv2_1, batch_size=batch_size, shuffle=True, \
                                                     num_workers=2)

        testsetv2_2 = torchvision.datasets.ImageFolder(f"{data_dir}/imagenetv2/imagenetv2-top-images-format-val",
                                                       transform=transform)
        testloaderv2_2 = torch.utils.data.DataLoader(testsetv2_2, batch_size=batch_size, shuffle=True, \
                                                     num_workers=2)

        testsetv3 = torchvision.datasets.ImageFolder(f"{data_dir}/imagenet-sketch/", transform=transform)
        testloaderv3 = torch.utils.data.DataLoader(testsetv3, batch_size=batch_size, shuffle=True, \
                                                   num_workers=2)

        testsets.append(testsetv1)
        testsets.append(testsetv2)
        testsets.append(testsetv2_1)
        testsets.append(testsetv2_2)
        testsets.append(testsetv3)

        testloaders.append(testloaderv1)
        testloaders.append(testloaderv2)
        testloaders.append(testloaderv2_1)
        testloaders.append(testloaderv2_2)
        testloaders.append(testloaderv3)

        for data in imagenet_c:
            for severity in severities:
                testset = torchvision.datasets.ImageFolder(root=f"{data_dir}/imagenet-c/" + data + "/" + str(severity), \
                                                           transform=transform)
                testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=True, \
                                                         num_workers=2)

                testsets.append(testset)
                testloaders.append(testloader)

    return trainset, trainloader, testsets, testloaders


def get_imagenet200(batch_size, data_dir, train=False, eval=True):
    imagenet_c = ["fog", "frost", "motion_blur", "brightness", "zoom_blur", "snow", "defocus_blur", "glass_blur", \
                  "gaussian_noise", "shot_noise", "impulse_noise", "contrast", "elastic_transform", "pixelate", \
                  "jpeg_compression", "speckle_noise", "spatter", "gaussian_blur", "saturate"]
    severities = [1, 2, 3, 4, 5]

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    trainset = None
    trainloader = None

    if train:
        trainset = torchvision.datasets.ImageFolder(f"{data_dir}/imagenetv1/train/", transform=transform)
        trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, \
                                                  num_workers=2)

    testsets = []
    testloaders = []

    if eval:
        testsetv1 = torchvision.datasets.ImageFolder(f"{data_dir}/imagenetv1/val/", transform=transform)
        testloaderv1 = torch.utils.data.DataLoader(testsetv1, batch_size=batch_size, shuffle=True, \
                                                   num_workers=2)

        testsetv2 = torchvision.datasets.ImageFolder(f"{data_dir}/imagenetv2/imagenetv2-matched-frequency-format-val/",
                                                     transform=transform)
        testloaderv2 = torch.utils.data.DataLoader(testsetv2, batch_size=batch_size, shuffle=True, \
                                                   num_workers=2)

        testsetv2_1 = torchvision.datasets.ImageFolder(f"{data_dir}/imagenetv2/imagenetv2-threshold0.7-format-val/",
                                                       transform=transform)
        testloaderv2_1 = torch.utils.data.DataLoader(testsetv2_1, batch_size=batch_size, shuffle=True, \
                                                     num_workers=2)

        testsetv2_2 = torchvision.datasets.ImageFolder(f"{data_dir}/imagenetv2/imagenetv2-top-images-format-val",
                                                       transform=transform)
        testloaderv2_2 = torch.utils.data.DataLoader(testsetv2_2, batch_size=batch_size, shuffle=True, \
                                                     num_workers=2)

        testsetv3 = torchvision.datasets.ImageFolder(f"{data_dir}/imagenet-sketch/", transform=transform)
        testloaderv3 = torch.utils.data.DataLoader(testsetv3, batch_size=batch_size, shuffle=True, \
                                                   num_workers=2)

        testsetv4 = torchvision.datasets.ImageFolder(f"{data_dir}/imagenet-r/", transform=transform)
        testloaderv4 = torch.utils.data.DataLoader(testsetv4, batch_size=batch_size, shuffle=True, \
                                                   num_workers=2)

        testsets.append(testsetv1)
        testsets.append(testsetv2)
        testsets.append(testsetv2_1)
        testsets.append(testsetv2_2)
        testsets.append(testsetv3)
        testsets.append(testsetv4)

        testloaders.append(testloaderv1)
        testloaders.append(testloaderv2)
        testloaders.append(testloaderv2_1)
        testloaders.append(testloaderv2_2)
        testloaders.append(testloaderv3)
        testloaders.append(testloaderv4)

        for data in imagenet_c:
            for severity in severities:
                testset = torchvision.datasets.ImageFolder(root=f"{data_dir}/imagenet-c/" + data + "/" + str(severity), \
                                                           transform=transform)
                testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=True, \
                                                         num_workers=2)

                testsets.append(testset)
                testloaders.append(testloader)

    return trainset, trainloader, testsets, testloaders

# def get_imagenet_breeds(batch_size, data_dir, name = None):
#
# 	from robustness.tools.helpers import get_label_mapping
# 	from robustness.tools import folder
# 	from robustness.tools.breeds_helpers import make_living17, make_entity13, make_entity30, make_nonliving26
#
#
# 	if name == "living17":
# 		ret = make_living17(f"{data_dir}/imagenet_class_hierarchy/", split="good")
# 	elif name == "entity13":
# 		ret = make_entity13(f"{data_dir}/imagenet_class_hierarchy/", split="good")
# 	elif name == "entity30":
# 		ret = make_entity30(f"{data_dir}/imagenet_class_hierarchy/", split="good")
# 	elif name == "nonliving26":
# 		ret = make_nonliving26(f"{data_dir}/imagenet_class_hierarchy/", split="good")
#
# 	keep_ids = np.array(ret[1]).reshape((-1))
#
# 	# merge_label_mapping = get_label_mapping('custom_imagenet', np.concatenate((ret[1][0], ret[1][1]), axis=1))
# 	source_label_mapping = get_label_mapping('custom_imagenet', ret[1][0])
# 	target_label_mapping = get_label_mapping('custom_imagenet', ret[1][1])
#
# 	transform = transforms.Compose([
# 		transforms.Resize(256),
# 		transforms.CenterCrop(224),
# 		transforms.ToTensor(),
# 		transforms.Normalize([0.4717, 0.4499, 0.3837], [0.2600, 0.2516, 0.2575])
# 		])
#
# 	trainset = None
# 	trainloader = None
#
# 	trainset = folder.ImageFolder(root=f"{data_dir}/imagenetv1/train/", transform = transform, label_mapping = source_label_mapping)
# 	testset = folder.ImageFolder(root=f"{data_dir}/imagenetv1/train/", transform = transform, label_mapping = target_label_mapping)
#
# 	imagenet_c = ["fog", "frost", "motion_blur", "brightness", "zoom_blur", "snow", "defocus_blur", "glass_blur",\
# 				 "gaussian_noise", "shot_noise", "impulse_noise", "contrast", "elastic_transform", "pixelate",\
# 				  "jpeg_compression", "speckle_noise", "spatter", "gaussian_blur", "saturate" ]
# 	severities = [1, 2, 3, 4 ,5]
#
#
# 	idx = np.arange(len(trainset))
# 	np.random.seed(42)
# 	np.random.shuffle(idx)
#
# 	train_idx = idx[:len(idx)-10000]
# 	val_idx = idx[len(idx)-10000:]
#
# 	train_subset = torch.utils.data.Subset(trainset, train_idx)
# 	test_subset = torch.utils.data.Subset(trainset, val_idx)
#
# 	trainloader = torch.utils.data.DataLoader(train_subset, batch_size=batch_size, shuffle=True,\
# 		num_workers=2)
#
# 	testsets = []
# 	testloaders = []
#
# 	testloaderv0_1 = torch.utils.data.DataLoader(test_subset, batch_size=batch_size, shuffle=True,\
# 		num_workers=2)
#
# 	testloaderv0_2 = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=True,\
# 		num_workers=2)
#
#
# 	testsetv1 = folder.ImageFolder(f"{data_dir}/imagenetv1/val/", transform = transform, label_mapping = source_label_mapping)
# 	testloaderv1 = torch.utils.data.DataLoader(testsetv1, batch_size=batch_size, shuffle=True,\
# 		num_workers=2)
#
# 	testsetv2 = folder.ImageFolder(f"{data_dir}/imagenetv2/imagenetv2-matched-frequency-format-val/", transform = transform, label_mapping = source_label_mapping)
# 	testloaderv2 = torch.utils.data.DataLoader(testsetv2, batch_size=batch_size, shuffle=True,\
# 		num_workers=2)
#
# 	testsetv2_1 = folder.ImageFolder(f"{data_dir}/imagenetv2/imagenetv2-threshold0.7-format-val/", transform = transform, label_mapping = source_label_mapping)
# 	testloaderv2_1 = torch.utils.data.DataLoader(testsetv2_1, batch_size=batch_size, shuffle=True,\
# 		num_workers=2)
#
# 	testsetv2_2 = folder.ImageFolder(f"{data_dir}/imagenetv2/imagenetv2-top-images-format-val", transform = transform, label_mapping = source_label_mapping)
# 	testloaderv2_2 = torch.utils.data.DataLoader(testsetv2_2, batch_size=batch_size, shuffle=True,\
# 		num_workers=2)
#
# 	testsets.append(test_subset)
# 	testsets.append(testset)
# 	testsets.append(testsetv1)
# 	testsets.append(testsetv2)
# 	testsets.append(testsetv2_1)
# 	testsets.append(testsetv2_2)
#
# 	testloaders.append(testloaderv0_1)
# 	testloaders.append(testloaderv0_2)
# 	testloaders.append(testloaderv1)
# 	testloaders.append(testloaderv2)
# 	testloaders.append(testloaderv2_1)
# 	testloaders.append(testloaderv2_2)
#
# 	for data in imagenet_c:
# 		for severity in severities:
# 			testset = folder.ImageFolder(root=f"{data_dir}/imagenet-c/" + data + "/" + str(severity),\
# 				transform=transform, label_mapping = source_label_mapping)
# 			testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=True,\
# 				num_workers=2)
#
# 			testsets.append(testset)
# 			testloaders.append(testloader)
#
# 	testsetv1_t = folder.ImageFolder(f"{data_dir}/imagenetv1/val/", transform = transform, label_mapping = target_label_mapping)
# 	testloaderv1_t = torch.utils.data.DataLoader(testsetv1_t, batch_size=batch_size, shuffle=True,\
# 		num_workers=2)
#
# 	testsetv2_t = folder.ImageFolder(f"{data_dir}/imagenetv2/imagenetv2-matched-frequency-format-val/", transform = transform, label_mapping = target_label_mapping)
# 	testloaderv2_t = torch.utils.data.DataLoader(testsetv2_t, batch_size=batch_size, shuffle=True,\
# 		num_workers=2)
#
# 	testsetv2_1_t = folder.ImageFolder(f"{data_dir}/imagenetv2/imagenetv2-threshold0.7-format-val/", transform = transform, label_mapping = target_label_mapping)
# 	testloaderv2_1_t = torch.utils.data.DataLoader(testsetv2_1_t, batch_size=batch_size, shuffle=True,\
# 		num_workers=2)
#
# 	testsetv2_2_t = folder.ImageFolder(f"{data_dir}/imagenetv2/imagenetv2-top-images-format-val", transform = transform, label_mapping = target_label_mapping)
# 	testloaderv2_2_t = torch.utils.data.DataLoader(testsetv2_2_t, batch_size=batch_size, shuffle=True,\
# 		num_workers=2)
#
# 	testsets.append(testsetv1_t)
# 	testsets.append(testsetv2_t)
# 	testsets.append(testsetv2_1_t)
# 	testsets.append(testsetv2_2_t)
#
# 	testloaders.append(testloaderv1_t)
# 	testloaders.append(testloaderv2_t)
# 	testloaders.append(testloaderv2_1_t)
# 	testloaders.append(testloaderv2_2_t)
#
# 	for data in imagenet_c:
# 		for severity in severities:
# 			testset_t = folder.ImageFolder(root=f"{data_dir}/imagenet-c/" + data + "/" + str(severity),\
# 				transform=transform, label_mapping = target_label_mapping)
# 			testloader_t = torch.utils.data.DataLoader(testset_t, batch_size=batch_size, shuffle=True,\
# 				num_workers=2)
#
# 			testsets.append(testset_t)
# 			testloaders.append(testloader_t)
#
# 	return trainset, trainloader, testsets, testloaders


