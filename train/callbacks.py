# Copyright (c) Meta Platforms, Inc. All Rights Reserved

import os
import numpy as np
from PIL import Image

import torch
import torchvision
from pytorch_lightning.callbacks import Callback
from pytorch_lightning.utilities.distributed import rank_zero_only

# from vq_gan_3d.utils import save_video_grid
import SimpleITK as sitk

class ImageLogger(Callback):
    def __init__(self, batch_frequency, max_images, clamp=True, save_interval=None, increase_log_steps=True):
        super().__init__()
        self.batch_freq = batch_frequency
        self.max_images = max_images
        self.save_interval = save_interval  # 新增参数
        self.log_steps = [
            2 ** n for n in range(int(np.log2(self.batch_freq)) + 1)]
        if not increase_log_steps:
            self.log_steps = [self.batch_freq]
        self.clamp = clamp

    @rank_zero_only
    def log_local(self, save_dir, split, images,
                  global_step, current_epoch, batch_idx):
        root = os.path.join(save_dir, "images", split)
        # print(root)
        #mean = images.pop('mean_org')
        #mean = mean[(None,)*3].swapaxes(0, -1)
        #std = images.pop('std_org')
        #std = std[(None,)*3].swapaxes(0, -1)
        for k in images:
            images[k] = (images[k] + 1.0) * 127.5  # std + mean
            torch.clamp(images[k], 0, 255)
            grid = torchvision.utils.make_grid(images[k], nrow=4)
            grid = grid
            grid = grid.transpose(0, 1).transpose(1, 2).squeeze(-1)
            grid = grid.numpy()
            grid = (grid).astype(np.uint8)
            # filename = "{}_gs-{:06}_e-{:06}_b-{:06}.png".format(
            #     k,
            #     global_step,
            #     current_epoch,
            #     batch_idx)
            filename = "{}_epoch{:06}.png".format(
                k,
                current_epoch)
            path = os.path.join(root, filename)
            os.makedirs(os.path.split(path)[0], exist_ok=True)
            Image.fromarray(grid).save(path)

    def log_img(self, pl_module, batch, batch_idx, split="train"):
        # if (self.check_frequency(batch_idx) and  # batch_idx % self.batch_freq == 0
        if ((batch_idx % self.batch_freq == 0) and
            pl_module.current_epoch % (self.save_interval if self.save_interval is not None else 1) == 0 and
                hasattr(pl_module, "log_images") and
                callable(pl_module.log_images) and
                self.max_images > 0):
            logger = type(pl_module.logger)

            is_train = pl_module.training
            if is_train:
                pl_module.eval()

            with torch.no_grad():
                images = pl_module.log_images(batch, split=split)

            for k in images:
                N = min(images[k].shape[0], self.max_images)
                images[k] = images[k][:N]
                if isinstance(images[k], torch.Tensor):
                    images[k] = images[k].detach().cpu()

            self.log_local(pl_module.logger.save_dir, split, images,
                           pl_module.global_step, pl_module.current_epoch, batch_idx)

            if is_train:
                pl_module.train()

    # def check_frequency(self, batch_idx):
    #     if (batch_idx % self.batch_freq) == 0 or (batch_idx in self.log_steps):
    #         try:
    #             self.log_steps.pop(0)
    #         except IndexError:
    #             pass
    #         return True
    #     return False

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx):
        self.log_img(pl_module, batch, batch_idx, split="train")

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx):
        self.log_img(pl_module, batch, batch_idx, split="val")


# class VideoLogger(Callback):
#     def __init__(self, batch_frequency, max_videos, clamp=True, increase_log_steps=True):
#         super().__init__()
#         self.batch_freq = batch_frequency
#         self.max_videos = max_videos
#         self.log_steps = [
#             2 ** n for n in range(int(np.log2(self.batch_freq)) + 1)]
#         if not increase_log_steps:
#             self.log_steps = [self.batch_freq]
#         self.clamp = clamp

#     @rank_zero_only
#     def log_local(self, save_dir, split, videos,
#                   global_step, current_epoch, batch_idx):
#         root = os.path.join(save_dir, "videos", split)
#         # print(root)
#         #mean = videos.pop('mean_org')
#         #mean = mean[(None,)*4].swapaxes(0, -1)
#         #std = videos.pop('std_org')
#         #std = std[(None,)*4].swapaxes(0, -1)
#         for k in videos:
#             videos[k] = (videos[k] + 1.0) * 127.5  # std + mean
#             torch.clamp(videos[k], 0, 255)
#             videos[k] = videos[k] / 255.0
#             grid = videos[k]
#             filename = "{}_gs-{:06}_e-{:06}_b-{:06}.mp4".format(
#                 k,
#                 global_step,
#                 current_epoch,
#                 batch_idx)
#             path = os.path.join(root, filename)
#             os.makedirs(os.path.split(path)[0], exist_ok=True)
#             save_video_grid(grid, path)

#     def log_vid(self, pl_module, batch, batch_idx, split="train"):
#         # print(batch_idx, self.batch_freq, self.check_frequency(batch_idx) and hasattr(pl_module, "log_videos") and callable(pl_module.log_videos) and self.max_videos > 0)
#         if (self.check_frequency(batch_idx) and  # batch_idx % self.batch_freq == 0
#                 hasattr(pl_module, "log_videos") and
#                 callable(pl_module.log_videos) and
#                 self.max_videos > 0):
#             # print(batch_idx, self.batch_freq,  self.check_frequency(batch_idx))
#             logger = type(pl_module.logger)

#             is_train = pl_module.training
#             if is_train:
#                 pl_module.eval()

#             with torch.no_grad():
#                 videos = pl_module.log_videos(
#                     batch, split=split, batch_idx=batch_idx)

#             for k in videos:
#                 N = min(videos[k].shape[0], self.max_videos)
#                 videos[k] = videos[k][:N]
#                 if isinstance(videos[k], torch.Tensor):
#                     videos[k] = videos[k].detach().cpu()

#             self.log_local(pl_module.logger.save_dir, split, videos,
#                            pl_module.global_step, pl_module.current_epoch, batch_idx)

#             if is_train:
#                 pl_module.train()

#     def check_frequency(self, batch_idx):
#         if (batch_idx % self.batch_freq) == 0 or (batch_idx in self.log_steps):
#             try:
#                 self.log_steps.pop(0)
#             except IndexError:
#                 pass
#             return True
#         return False

#     def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx):
#         self.log_vid(pl_module, batch, batch_idx, split="train")

#     def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx):
#         self.log_vid(pl_module, batch, batch_idx, split="val")




class VolumeLogger(Callback):
    def __init__(self, batch_frequency, max_volumes, clamp=True, save_interval=None, increase_log_steps=True):
        super().__init__()
        self.batch_freq = batch_frequency
        self.max_volumes = max_volumes
        self.log_steps = [
            2 ** n for n in range(int(np.log2(self.batch_freq)) + 1)]
        if not increase_log_steps:
            self.log_steps = [self.batch_freq]
        self.clamp = clamp
        self.save_interval = save_interval

    @rank_zero_only
    def log_local(self, save_dir, split, volumes, global_step, current_epoch, batch_idx):
        root = os.path.join(save_dir, "volumes", split)
        os.makedirs(root, exist_ok=True)

        for k, vol in volumes.items():
            for i in range(min(vol.shape[0], self.max_volumes)):
                # 将 Tensor 转换为 NumPy 数组，并移除通道维度
                vol_np = vol[i].cpu().numpy()  # (C, H, W, D)
                if vol_np.shape[0] > 1:
                    raise ValueError("Volume has multiple channels, expected single channel data.")
                vol_np = vol_np.squeeze(0)  # 去掉通道维度，变为 (H, W, D)

                # 转置为 (D, H, W)，符合 SimpleITK 的要求
                vol_np = vol_np.transpose(2, 0, 1)

                # 保存为 .nii.gz 文件
                nii_volume = sitk.GetImageFromArray(vol_np)  # (D, H, W)
                # filename = f"{k}_global{global_step:06}_epoch{current_epoch:06}_batch{batch_idx:06}_sample{i}.nii.gz"
                filename = f"{k}_epoch{current_epoch:06}_sample{i}.nii.gz"
                sitk.WriteImage(nii_volume, os.path.join(root, filename))

    # def check_frequency(self, batch_idx):
    #     # 与 ImageLogger 的逻辑保持一致
    #     if (batch_idx % self.batch_freq) == 0 or (batch_idx in self.log_steps):
    #         try:
    #             self.log_steps.pop(0)
    #         except IndexError:
    #             pass
    #         return True
    #     return False

    def log_volumes(self, pl_module, batch, batch_idx, split="train"):
        # if (self.check_frequency(batch_idx) and
        if ((batch_idx % self.batch_freq == 0) and
                pl_module.current_epoch % (self.save_interval if self.save_interval is not None else 1) == 0 and
                hasattr(pl_module, "log_volumes") and
                callable(pl_module.log_volumes) and
                self.max_volumes > 0):
            logger = type(pl_module.logger)

            is_train = pl_module.training
            if is_train:
                pl_module.eval()

            with torch.no_grad():
                volumes = pl_module.log_volumes(batch, split=split, batch_idx=batch_idx)

            for k in volumes:
                N = min(volumes[k].shape[0], self.max_volumes)
                volumes[k] = volumes[k][:N]
                if isinstance(volumes[k], torch.Tensor):
                    volumes[k] = volumes[k].detach().cpu()

            self.log_local(pl_module.logger.save_dir, split, volumes,
                           pl_module.global_step, pl_module.current_epoch, batch_idx)

            if is_train:
                pl_module.train()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx):
        self.log_volumes(pl_module, batch, batch_idx, split="train")

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx):
        self.log_volumes(pl_module, batch, batch_idx, split="val")