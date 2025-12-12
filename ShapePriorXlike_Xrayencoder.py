import torch.nn as nn
import torch.nn.functional as F
from timm.models.vision_transformer import PatchEmbed
import torch

############################################################################################################################################################
# ShapePriorX-like
class PlanePatchEncoderWithPos(nn.Module):
    def __init__(self, img_size=128, patch_size=8, in_chans=1, embed_dim=512, pos_dim=128):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        grid_size = img_size // patch_size
        coords = torch.stack(torch.meshgrid(
            torch.arange(grid_size), torch.arange(grid_size), indexing='ij'
        ), dim=-1).reshape(-1, 2)  # (N_patch, 2)
        self.register_buffer('patch_coords', coords.float(), persistent=False)
        self.pa_pos_mlp = nn.Sequential(
            nn.Linear(2, pos_dim), nn.ReLU(), nn.Linear(pos_dim, embed_dim)
        )
        self.lat_pos_mlp = nn.Sequential(
            nn.Linear(2, pos_dim), nn.ReLU(), nn.Linear(pos_dim, embed_dim)
        )

    def forward(self, pa_img, lat_img):
        pa_patch = self.patch_embed(pa_img)  # (B, N_patch, embed_dim)
        lat_patch = self.patch_embed(lat_img)  # (B, N_patch, embed_dim)
        pa_pos = self.pa_pos_mlp(self.patch_coords)  # (N_patch, embed_dim)
        lat_pos = self.lat_pos_mlp(self.patch_coords)  # (N_patch, embed_dim)
        pa_patch = pa_patch + pa_pos.unsqueeze(0)
        lat_patch = lat_patch + lat_pos.unsqueeze(0)
        return pa_patch, lat_patch  # (B, N_patch, embed_dim), (B, N_patch, embed_dim)

class BiplaneTransformerEncoder(nn.Module):
    def __init__(self, img_size=128, patch_size=8, embed_dim=512, pos_dim=128, trans_layers=2, trans_heads=8):
        super().__init__()
        trans_dim = 2*embed_dim
        self.encoder = PlanePatchEncoderWithPos(
            img_size=img_size, patch_size=patch_size, in_chans=1, embed_dim=embed_dim, pos_dim=pos_dim
        )
        # 如果 trans_dim = embed_dim*2，可以不用 concat_fc
        # self.concat_fc = nn.Linear(embed_dim * 2, trans_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=trans_dim, nhead=trans_heads, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=trans_layers)
        self.out_fc = nn.Linear(trans_dim, trans_dim)

    def forward(self, cond1, cond2):
        # cond1, cond2: (B, 128, 128)
        pa_img = cond1.unsqueeze(1)  # (B, 1, 128, 128)
        lat_img = cond2.unsqueeze(1)  # (B, 1, 128, 128)
        pa_patch, lat_patch = self.encoder(pa_img, lat_img)  # (B, N_patch, embed_dim)
        fea = torch.cat([pa_patch, lat_patch], dim=-1)  # (B, N_patch, embed_dim*2)
        # 如果 trans_dim != embed_dim*2, 需要 fc 投影
        # fea = self.concat_fc(fea)  # (B, N_patch, trans_dim)
        # 这里 trans_dim = embed_dim*2，直接用
        fea = self.transformer(fea)  # (B, N_patch, trans_dim)
        out = fea.mean(dim=1)  # (B, trans_dim)
        out = self.out_fc(out)
        return out  # (B, trans_dim)
############################################################################################################################################################


if __name__ == '__main__':
    from PIL import Image
    import torch
    import os
    from torchvision import transforms

    xray1 = Image.open('/mnt/sda/public/00_Projects/2510-INRisAYN/BipLUCY8H128/Compared_methods/PerX2CT/data/NII-HDF5-128_ct128_synthetic_xray/000000_xray1.png')
    xray2 = Image.open('/mnt/sda/public/00_Projects/2510-INRisAYN/BipLUCY8H128/Compared_methods/PerX2CT/data/NII-HDF5-128_ct128_synthetic_xray/000000_xray2.png')
    
    # 2. 定义基础转换流程
    preprocess_basic = transforms.Compose([
        # transforms.Resize((128, 128)),          # 调整大小为128x128
        transforms.ToTensor(),                   # 转换为Tensor (形状: [C, H, W], 值域: [0, 1])
    ])

    cond1 = preprocess_basic(xray1).squeeze(0) # (H, W)
    cond2 = preprocess_basic(xray2).squeeze(0) # (H, W)
    cond1 = cond1.unsqueeze(0)  # (B, H, W)
    cond2 = cond2.unsqueeze(0)  # (B, H, W)
    print(cond1.shape, cond2.shape)

    # # 用于将条件输入的图像（2，128, 128）  output:(B, 512=2*embed_dim)
    biplane_encoder = BiplaneTransformerEncoder(embed_dim=256)
    control_cond = biplane_encoder(cond1, cond2)   # (B, 2*embed_dim=512)
    print(control_cond.shape)