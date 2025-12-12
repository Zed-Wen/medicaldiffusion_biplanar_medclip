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
# os.environ['HF_HUB_OFFLINE'] = '1'
# from open_clip import create_model_from_pretrained
# # 加载预训练模型的预处理方式
# _, preprocess = create_model_from_pretrained('hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
import os.path
# import SimpleITK as sitk
import pandas as pd
import matplotlib.pyplot as plt
import torchio as tio
from torchvision import transforms

# for ct
PREPROCESSING_TRANSORMS = tio.Compose([
    tio.RescaleIntensity(out_min_max=(-1, 1)),
    tio.CropOrPad(target_shape=(128, 128, 128))
])

TRAIN_TRANSFORMS = tio.Compose([
    tio.RandomFlip(axes=(1), flip_probability=0.5),
])

# for xray
# Compose(
#     Resize(size=224, interpolation=bicubic, max_size=None, antialias=True)
#     CenterCrop(size=(224, 224))
#     <function _convert_to_rgb at 0x718fad1916c0>
#     ToTensor()
#     Normalize(mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711])
# )
XRAY_PREPROCESSING_TRANSORMS = transforms.Compose([
    transforms.Resize(
        size=224,
        interpolation=transforms.InterpolationMode.BICUBIC,
        max_size=None,
        antialias=True
    ),
    transforms.CenterCrop((224, 224)),
    # transforms.Lambda(_convert_to_rgb),  # 去掉
    # transforms.ToTensor(),               # 去掉
    transforms.Normalize(
        mean=[0.48145466, 0.4578275, 0.40821073],
        std=[0.26862954, 0.26130258, 0.27577711]
    )
])


# 线性拉伸到0-1
def normalize_to_01(tensor):
    min_val = tensor.min()
    max_val = tensor.max()
    # 避免除以零
    if max_val - min_val > 0:
        tensor = (tensor - min_val) / (max_val - min_val)
    return tensor

# 用于现场生成xray投影
def generate_xray_projection(ct_volume, direction='PA'):
    """
    从CT volume生成X-ray投影
    
    Args:
        ct_volume: 3D CT数据 (H, W, D)
        direction: 'PA' (posterior-anterior) 或 'Lateral' (侧位)
    
    Returns:
        2D X-ray投影图像
    """
    if direction == 'PA':
        # PA投影: 沿着深度维度(D)求平均，模拟前后投影
        xray = torch.mean(ct_volume, dim=2)
    elif direction == 'Lateral':
        # Lateral投影: 沿着宽度维度(W)求平均，模拟侧位投影
        xray = torch.mean(ct_volume, dim=1)
    else:
        raise ValueError("direction must be 'PA' or 'Lateral'")
    return xray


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
        self.augmentation = augmentation
        self.VAE = False
        self.text_label = False

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        ct_accession = self.data.loc[idx, 'CT_Accession_number']

        # Load the CTPA 3D scan
        # ct_accession is expected to be a relative path (from CSV), e.g. "images/ct/000005/volume.nii.gz"
        ct_path = os.path.join(self.cts, str(ct_accession))

        # ctout的读取完全与vqgan训练时一致除了不使用randomflip
        ctout = tio.ScalarImage(ct_path)
        ctout = PREPROCESSING_TRANSORMS(ctout)
        ctout = TRAIN_TRANSFORMS(ctout)
        ctout = ctout.data.permute(0, -1, 1, 2)

        # 生成X-ray投影
        cxr1 = generate_xray_projection(ctout[0], 'PA')  # when ct_volume is -1 to 1, cxr1 is also -1 to 1
        cxr2 = generate_xray_projection(ctout[0], 'Lateral')

        # 如果需要再交给medclip处理
        cxr1 = (cxr1+1)/2  # to original range (align with 01 ct)
        cxr2 = (cxr2+1)/2  # to original range (align with 01 ct)
        # print(cxr1.max(), cxr1.min())
        cxr1 = normalize_to_01(cxr1)  # to 0to1
        cxr2 = normalize_to_01(cxr2)  # to 0to1
        # print(cxr1.max(), cxr1.min())
        cxr1 = cxr1.unsqueeze(0).repeat(3, 1, 1) # H,W -> C=3,H,W
        cxr2 = cxr2.unsqueeze(0).repeat(3, 1, 1) # H,W -> C=3,H,W
        cxr1 = XRAY_PREPROCESSING_TRANSORMS(cxr1)
        cxr2 = XRAY_PREPROCESSING_TRANSORMS(cxr2)

        # print(ctout.shape)
        # print(ctout.min(), ctout.max())
        # print(cxr1.shape)
        # print(cxr1.min(), cxr1.max())
        # print(cxr2.shape)
        # print(cxr2.min(), cxr2.max())
        # plt.imshow(cxr1[0])
        # plt.savefig('cxr1.png')
        # plt.close()
        # plt.imshow(cxr2[0])
        # plt.savefig('cxr2.png')
        # plt.close()
        # exit(0)


        if self.mode == "train" or self.mode == "test":
            return {'ct': ctout, 'cxr1': cxr1, 'cxr2': cxr2} 
        else: #if self.mode == "infer"
            return {'ct': ctout, 'cxr1': cxr1, 'cxr2': cxr2, 'ct_accession': ct_accession}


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
    # data_get = next(dl)
    # print(data_get['cxr1'].shape, data_get['cxr1'].min(), data_get['cxr1'].max())
    # data_get = next(dl)
    # print(data_get['cxr1'].shape, data_get['cxr1'].min(), data_get['cxr1'].max())
    # data_get = next(dl)
    # print(data_get['cxr1'].shape, data_get['cxr1'].min(), data_get['cxr1'].max())
    # data_get = next(dl)
    # print(data_get['cxr1'].shape, data_get['cxr1'].min(), data_get['cxr1'].max())
    # data_get = next(dl)
    # print(data_get['cxr1'].shape, data_get['cxr1'].min(), data_get['cxr1'].max())
    # data_get = next(dl)
    # print(data_get['cxr1'].shape, data_get['cxr1'].min(), data_get['cxr1'].max())
    