import os
import nibabel as nib
import numpy as np

import torch
# torch.manual_seed(0)
# torch.cuda.manual_seed(0)
# np.random.seed(0)
# import random
# random.seed(0)
# torch.backends.cudnn.benchmark = False

import torch.utils.data as data
from glob import glob
import os
os.environ['HF_HUB_OFFLINE'] = '1'
import os.path
# import SimpleITK as sitk
import pandas as pd
import matplotlib.pyplot as plt
import torchio as tio

from open_clip import create_model_from_pretrained
# 加载预训练模型的预处理方式
_, preprocess = create_model_from_pretrained('hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')

# for ct
PREPROCESSING_TRANSORMS = tio.Compose([
    tio.RescaleIntensity(out_min_max=(-1, 1)),
    tio.CropOrPad(target_shape=(128, 128, 128))
])

class BiplaneCTPADataset(data.Dataset):
    def __init__(self, root='.', target=None, mode="train", augmentation=False):
        if target is None and mode != "infer":
            raise(RuntimeError("both images and targets must be set if mode is not 'infer'"))

        if target is not None:
            self.data = pd.read_csv(os.path.join(root, target))
        self.mode = mode
        self.root = root if str(root).endswith('/') else str(root) + '/'

        # CSV stores relative paths like "images/ct/000005/volume.nii.gz" and
        # "images/xray/000005_xray1.png" and "images/xray/000005_xray2.png"
        self.cts = self.root
        self.xrays = self.root
        self.augmentation = augmentation
        self.VAE = False
        self.text_label = False

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        ct_accession = self.data.loc[idx, 'CT_Accession_number']
        cxr1_accession = self.data.loc[idx, "cxr1_Accession_number"]
        cxr2_accession = self.data.loc[idx, "cxr2_Accession_number"]

        # Load the CTPA 3D scan
        # ct_accession is expected to be a relative path (from CSV), e.g. "images/ct/000005/volume.nii.gz"
        ct_path = os.path.join(self.cts, str(ct_accession))

        # ctout的读取完全与vqgan训练时一致除了不使用randomflip
        ctout = tio.ScalarImage(ct_path)
        ctout = PREPROCESSING_TRANSORMS(ctout)
        # ctout = self.transforms(ctout)
        ctout = ctout.data.permute(0, -1, 1, 2)


        # if ct_path.endswith('.npy') and os.path.isfile(ct_path):
        #     raise NotImplementedError('Do not load from npy.')
        #     ct_arr = np.load(ct_path)
        # else:
        #     # try loading .nii / .nii.gz
        #     if not os.path.isfile(ct_path):
        #         # try appending common extensions
        #         if os.path.isfile(ct_path + '.nii.gz'):
        #             ct_path = ct_path + '.nii.gz'
        #         elif os.path.isfile(ct_path + '.nii'):
        #             ct_path = ct_path + '.nii'
        #     ct_nii = nib.load(ct_path)
        #     ct_arr = ct_nii.get_fdata()
        # ct = ct_arr.astype(np.float32)

        # # if not self.VAE:
        # #     if self.augmentation:
        # #         raise NotImplementedError('Do not use data augmentation now.')
        # #         random_n = torch.rand(1)
        # #         if random_n[0] > 0.5:
        # #             ct = np.flip(ct, 0)

        # ctout = torch.from_numpy(ct.copy()).float()

        # ctout = ctout.unsqueeze(0)
        # # ctout = ctout.permute(0,3,1,2)
        # # ctout = np.clip(ctout, 0., 1.) * 2 -1
        # ctout = PREPROCESSING_TRANSORMS(ctout)

        # Load matching Xray 2D images (cxr1 and cxr2)
        cxr1_path = os.path.join(self.xrays, str(cxr1_accession))  # CSV 中已经包含 .png 后缀
        cxr2_path = os.path.join(self.xrays, str(cxr2_accession))  # CSV 中已经包含 .png 后缀

        if not os.path.isfile(cxr1_path):
            raise FileNotFoundError(f"Xray file not found: {cxr1_path}")
        if not os.path.isfile(cxr2_path):
            raise FileNotFoundError(f"Xray file not found: {cxr2_path}")

        # 使用 PIL 读取 .png 文件并转换为张量
        from PIL import Image
        im1 = Image.open(cxr1_path).convert('RGB')  # 确保是 RGB 格式
        im2 = Image.open(cxr2_path).convert('RGB')  # 确保是 RGB 格式
        # im1 = im1.resize((224, 224), Image.BICUBIC)  # 调整到 224x224，因为要用预训练的open clip模型
        # im2 = im2.resize((224, 224), Image.BICUBIC)  # 调整到 224x224，因为要用预训练的open clip模型
        # cxr1 = np.array(im1).astype(np.float32) / 255.0  # 归一化到 [0, 1]
        # cxr2 = np.array(im2).astype(np.float32) / 255.0  # 归一化到 [0, 1]
        # cxr1 = cxr1.transpose(2, 0, 1)  # 转换为 (C, H, W)
        # cxr2 = cxr2.transpose(2, 0, 1)  # 转换为 (C, H, W)
        # cxr1 = torch.from_numpy(cxr1).float()  # 转换为 PyTorch 张量
        # cxr2 = torch.from_numpy(cxr2).float()  # 转换为 PyTorch 张量
        cxr1 = preprocess(im1)  # 使用 open clip 的预处理
        cxr2 = preprocess(im2)  # 使用 open clip 的预处理
        # print(ctout.shape)
        # print(ctout.min(), ctout.max())
        # print(cxr1.shape)
        # print(cxr1.min(), cxr1.max())
        # print(cxr2.shape)
        # print(cxr2.min(), cxr2.max())
        # exit(0)


        if self.mode == "train" or self.mode == "test":
            return {'ct': ctout, 'cxr1': cxr1, 'cxr2': cxr2} 
        else: #if self.mode == "infer"
            return {'ct': ctout, 'cxr1': cxr1, 'cxr2': cxr2, 'ct_accession': ct_accession, 'cxr1_accession': cxr1_accession, 'cxr2_accession': cxr2_accession}

if __name__ == '__main__':
    from torch.utils.data import DataLoader
    def cycle(dl):
        while True:
            for data in dl:
                yield data

    TRAIN_LABELS = "labels_csv/cross_validation_ct_xray/fold0/y_train.csv"
    root_dir = "/mnt/sda/wenjie/X-ray2CTPA/datasets/ctpa_biplane/"
    train_dataset = BiplaneCTPADataset(root=root_dir, target=TRAIN_LABELS, mode="train", augmentation=False)
    dl = DataLoader(train_dataset, batch_size=1,
                        shuffle=True, pin_memory=True, num_workers=1)
    dl = cycle(dl)
    data_get = next(dl)
    print(data_get['cxr1'].shape, data_get['cxr1'].min(), data_get['cxr1'].max())