import torchvision.transforms as transforms
from PIL import Image
import torch
class Dataset_inc_434(torch.utils.data.Dataset):  # crop datasets
    def __init__(self, img_ids_ori, img_ids_gen):

        self.img_ids_ori = img_ids_ori
        self.img_ids_gen = img_ids_gen

        self.transform_A = transforms.Compose([
            transforms.Resize(size=(256, 512), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomCrop(size=(256, 512)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        ])

    def __len__(self):
        return len(self.img_ids_ori)

    def __getitem__(self, idx):
        A_path = self.img_ids_ori[idx]
        img_id_ori = A_path.split('/')[-1]
        A_img = Image.open(A_path).convert('RGB')
        A = self.transform_A(A_img)

        B_path = self.img_ids_gen[idx]
        B_img = Image.open(B_path).convert('RGB')
        B = self.transform_A(B_img)

        return A, B, {'img_id': img_id_ori}

class Dataset_inc_434_initial(torch.utils.data.Dataset):  # crop datasets
    def __init__(self, img_ids_ori):

        self.img_ids_ori = img_ids_ori

        self.transform_A = transforms.Compose([
            transforms.Resize(size=(256, 512), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomCrop(size=(256, 512)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        ])

    def __len__(self):
        return len(self.img_ids_ori)

    def __getitem__(self, idx):
        A_path = self.img_ids_ori[idx]
        img_id_ori = A_path.split('/')[-1]
        A_img = Image.open(A_path).convert('RGB')
        A = self.transform_A(A_img)
        return A, {'img_id': img_id_ori}


class Dataset_inc_Rsdds_initial(torch.utils.data.Dataset):  # crop datasets
    def __init__(self, img_ids_ori):

        self.img_ids_ori = img_ids_ori

        self.transform_A = transforms.Compose([
            transforms.Resize(size=(64, 64), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomCrop(size=(64, 64)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        ])

    def __len__(self):
        return len(self.img_ids_ori)

    def __getitem__(self, idx):
        A_path = self.img_ids_ori[idx]
        img_id_ori = A_path.split('/')[-1]
        A_img = Image.open(A_path).convert('RGB')
        A = self.transform_A(A_img)
        return A, {'img_id': img_id_ori}


class Dataset_inc_434_new(torch.utils.data.Dataset):  # crop datasets
    def __init__(self, img_ids_ori, img_ids_gen, img_ids_test):

        self.img_ids_ori = img_ids_ori
        self.img_ids_gen = img_ids_gen
        self.img_ids_test = img_ids_test

        self.transform_A = transforms.Compose([
            transforms.Resize(size=(256, 512), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomCrop(size=(256, 512)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        ])

    def __len__(self):
        return min(len(self.img_ids_ori),len(self.img_ids_test))

    def __getitem__(self, idx):
        A_path = self.img_ids_ori[idx]
        # img_id_ori = A_path.split('/')[-1]
        A_img = Image.open(A_path).convert('RGB')
        A = self.transform_A(A_img)

        B_path = self.img_ids_gen[idx]
        B_img = Image.open(B_path).convert('RGB')
        B = self.transform_A(B_img)

        C_path = self.img_ids_test[idx]
        img_id_ori = C_path.split('/')[-1]

        C_img = Image.open(C_path).convert('RGB')
        C = self.transform_A(C_img)

        return A, B, C, {'img_id': img_id_ori}


class Dataset_inc_434_ref(torch.utils.data.Dataset):  # crop datasets
    def __init__(self, img_ids_ori, img_ids_gen):

        self.img_ids_ori = img_ids_ori
        self.img_ids_gen = img_ids_gen

        self.transform_A = transforms.Compose([
            transforms.Resize(size=(256, 512), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomCrop(size=(256, 512)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        ])

    def __len__(self):
        return len(self.img_ids_ori)

    def __getitem__(self, idx):
        A_path = self.img_ids_ori[idx]
        img_id_ref = A_path.split('/')[-1]
        A_img = Image.open(A_path).convert('RGB')
        A = self.transform_A(A_img)

        B_path = self.img_ids_gen[idx]
        B_img = Image.open(B_path).convert('RGB')
        B = self.transform_A(B_img)


        return A, B, {'img_id': img_id_ref}


class Dataset_inc_434_tar(torch.utils.data.Dataset):  # crop datasets
    def __init__(self,  img_ids_test):

        self.img_ids_test = img_ids_test

        self.transform_A = transforms.Compose([
            transforms.Resize(size=(256, 512), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomCrop(size=(256, 512)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        ])

    def __len__(self):
        return len(self.img_ids_test)

    def __getitem__(self, idx):

        C_path = self.img_ids_test[idx]
        img_id_ori = C_path.split('/')[-1]

        C_img = Image.open(C_path).convert('RGB')
        C = self.transform_A(C_img)

        return  C, {'img_id': img_id_ori}
