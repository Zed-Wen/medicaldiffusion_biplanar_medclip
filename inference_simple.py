import torch
import numpy as np
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '2'
os.environ['HF_HUB_OFFLINE'] = '1'
import sys
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from ddpm import Unet3D, GaussianDiffusion
from PIL import Image
import SimpleITK as sitk
import nibabel as nib
from torchvision import transforms
import torchio as tio
from dataset.biplane_ctpa import generate_xray_projection


# for ct
PREPROCESSING_TRANSORMS = tio.Compose([
    tio.RescaleIntensity(out_min_max=(-1, 1)),
    tio.CropOrPad(target_shape=(128, 128, 128))
])

def load_ct_volume(ct_path):
    """加载 CT volume"""
    ctout = tio.ScalarImage(ct_path)
    ctout = PREPROCESSING_TRANSORMS(ctout)
    # ctout = self.transforms(ctout)
    ctout = ctout.data.permute(0, -1, 1, 2)
    return ctout

def load_xray_image(xray_path, target_size=(224, 224)):
    """加载并预处理 X-ray 图像"""
    img = Image.open(xray_path).convert('RGB')
    
    # 定义变换
    transform = transforms.Compose([
        transforms.Resize(target_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                           std=[0.26862954, 0.26130258, 0.27577711])
    ])
    
    img_tensor = transform(img)
    return img_tensor

def main():
    # checkpoint_path = "/mnt/sda/wenjie/X-ray2CTPA/checkpoints/ddpm/BIPLANE_CTPA_downsample2/lora_finetune/model-247.pt"
    # vqgan_ckpt = "/mnt/sda/public/00_Projects/2510-INRisAYN/BipLUCY8H128/Compared_methods/medicaldiffusion_biplane_conditioned/vqgan_128_epoch644.ckpt"
    # checkpoint_path = "/mnt/sda/wenjie/X-ray2CTPA/checkpoints/ddpm/BIPLANE_CTPA_downsample4_ct-1to1/lora_finetune/model-step_220000.pt"
    checkpoint_path = "./logs_ddpm/BIPLANE_CTPA/lora_finetune/model-step_90000.pt"
    vqgan_ckpt = "/mnt/sda/wenjie/X-ray2CTPA/vqgan_128_downsample4.ckpt"

    torch.random.manual_seed(42)
    # 数据路径
    data_root = "/mnt/sda/wenjie/X-ray2CTPA/datasets/ctpa_biplane/"
    sample_id = "000004"
    cond_scale = 1.0
    
    ct_path = os.path.join(data_root, f"images/ct/{sample_id}/volume.nii.gz")
    
    output_dir = "./inference_results"
    os.makedirs(output_dir, exist_ok=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("=== 双平面 X-ray 到 CT 重建推理 ===")
    print(f"使用设备: {device}")
    print(f"样本 ID: {sample_id}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"VQGAN checkpoint: {vqgan_ckpt}")
    
    # 检查文件是否存在
    if not os.path.exists(ct_path):
        print(f"错误: CT 文件不存在: {ct_path}")
        return
    
    # 1. 构建模型
    print("\n1. 构建 U-Net 模型...")
    model = Unet3D(
        dim=32,
        cond_dim=512,
        dim_mults=[1, 2, 4, 8],
        channels=8,
        resnet_groups=8,
    ).to(device)
    
    # 2. 构建 GaussianDiffusion
    print("2. 构建 Gaussian Diffusion...")
    diffusion = GaussianDiffusion(
        model,
        vqgan_ckpt=vqgan_ckpt,
        image_size=32,
        num_frames=32,
        channels=8,
        timesteps=1000,
        loss_type='l1',
    ).to(device)
    
    # 3. 加载权重
    print("3. 加载模型权重...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # 查看 checkpoint 的 keys
    print(f"   Checkpoint keys: {checkpoint.keys()}")
    
    # 尝试加载模型权重
    # if 'ema' in checkpoint:
    #     try:
    #         diffusion.load_state_dict(checkpoint['ema'], strict=False)
    #         print("   ✓ 已加载 EMA 模型权重")
    #     except Exception as e:
    #         print(f"   加载 EMA 权重失败: {e}")
    #         if 'model' in checkpoint:
    #             diffusion.load_state_dict(checkpoint['model'], strict=False)
    #             print("   ✓ 已加载模型权重")
    if 'model' in checkpoint:
        diffusion.load_state_dict(checkpoint['model'], strict=False)
        print("   ✓ 已加载模型权重")
    else:
        diffusion.load_state_dict(checkpoint, strict=False)
        print("   ✓ 已加载权重")
    
    diffusion.eval()
    
    # 4. 加载输入数据
    print(f"\n4. 加载输入数据...")
    print(f"   加载 Ground Truth CT: {ct_path}")
    gt_ct = load_ct_volume(ct_path)
    print(f"   Ground Truth CT shape: {gt_ct.shape}")
    
    cxr1 = generate_xray_projection(gt_ct[0], 'PA').unsqueeze(0)  # when ct_volume is -1 to 1, cxr1 is also -1 to 1
    cxr2 = generate_xray_projection(gt_ct[0], 'Lateral').unsqueeze(0)

    # 5. 执行推理
    print("\n5. 执行推理...")
    print("   这可能需要几分钟时间...")
    
    try:
        with torch.no_grad():
            generated_ct = diffusion.sample(
                cond1=cxr1,
                cond2=cxr2,
                cond_scale=cond_scale,
                batch_size=1
            )
        print(f"   ✓ 生成完成! CT shape: {generated_ct.shape}")
    except Exception as e:
        print(f"   ✗ 推理失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 6. 保存结果
    print("\n6. 保存结果...")
    
    # 生成的 CT
    gen_volume = generated_ct[0, 0].cpu().numpy()
    
    # Ground truth CT
    if gt_ct.dim() == 4:
        gt_volume = gt_ct[0].cpu().numpy()
    else:
        gt_volume = gt_ct.cpu().numpy()
    
    # 保存 .nii.gz
    sitk.WriteImage(sitk.GetImageFromArray(gen_volume), 
                    os.path.join(output_dir, f"generated_ct_{sample_id}.nii.gz"))
    sitk.WriteImage(sitk.GetImageFromArray(gt_volume),
                    os.path.join(output_dir, f"groundtruth_ct_{sample_id}.nii.gz"))
    print(f"   ✓ 已保存 .nii.gz 文件")
    
    # 7. 保存可视化
    print("\n7. 保存可视化切片...")
    
    # 确定中间切片索引
    gen_mid = gen_volume.shape[0] // 2
    gt_mid = gt_volume.shape[0] // 2
    
    for offset in [-10, 0, 10]:
        gen_idx = gen_mid + offset
        gt_idx = gt_mid + offset
        
        if 0 <= gen_idx < gen_volume.shape[0] and 0 <= gt_idx < gt_volume.shape[0]:
            # 生成的切片
            gen_slice = gen_volume[gen_idx]
            gen_slice = ((gen_slice - gen_slice.min()) / (gen_slice.max() - gen_slice.min() + 1e-8) * 255).astype(np.uint8)
            Image.fromarray(gen_slice).save(
                os.path.join(output_dir, f"{sample_id}_generated_slice_{gen_idx:03d}.png"))
            
            # Ground truth 切片
            gt_slice = gt_volume[gt_idx]
            gt_slice = ((gt_slice - gt_slice.min()) / (gt_slice.max() - gt_slice.min() + 1e-8) * 255).astype(np.uint8)
            Image.fromarray(gt_slice).save(
                os.path.join(output_dir, f"{sample_id}_groundtruth_slice_{gt_idx:03d}.png"))
            
            print(f"   ✓ 已保存切片对比: slice_{gen_idx:03d}")
    
    # 保存输入的 X-ray
    cxr1 = cxr1.cpu().numpy()
    cxr1_path = os.path.join(output_dir, f"{sample_id}_input_xray1.nii.gz")
    sitk.WriteImage(sitk.GetImageFromArray(cxr1), cxr1_path)
    cxr2 = cxr2.cpu().numpy()
    cxr2_path = os.path.join(output_dir, f"{sample_id}_input_xray2.nii.gz")
    sitk.WriteImage(sitk.GetImageFromArray(cxr2), cxr2_path)
    
    print(f"   ✓ 已保存输入 X-ray 图像")
    
    print("\n=== 推理完成 ===")
    print(f"✓ 结果保存在: {output_dir}")
    print(f"✓ Generated CT shape: {gen_volume.shape}")
    print(f"✓ Generated CT value range: [{gen_volume.min():.4f}, {gen_volume.max():.4f}]")
    print(f"✓ Ground truth CT shape: {gt_volume.shape}")
    print(f"✓ Ground truth CT value range: [{gt_volume.min():.4f}, {gt_volume.max():.4f}]")

if __name__ == '__main__':
    main()
