使用以下命令训练，torch环境：
(需要先禁用huggingface联网（不然会自动检测config有无更新，浪费时间):
export HF_HUB_OFFLINE=1
备选：为huggingface换源：export HF_ENDPOINT=https://hf-mirror.com
 python train/train_ddpm.py model=ddpm dataset=biplanectpa  model.results_folder_postfix='cross_attention_fusion' model.vqgan_ckpt=/mnt/sda/wenjie/X-ray2CTPA/vqgan_128_downsample4.ckpt  model.diffusion_img_size=32 model.diffusion_depth_size=32 model.diffusion_num_channels=8 model.dim_mults='[1,2,4,8]' model.batch_size=10 model.gpus=2 
可选断点继续训练：model.load_milestone=-1