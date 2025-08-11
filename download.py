from huggingface_hub import hf_hub_download, snapshot_download
# export HF_ENDPOINT=https://hf-mirror.com
# huggingface-cli login
# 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
# file_path = hf_hub_download(
#     repo_id="OpenGVLab/InternVideo2-CLIP-1B-224p-f8",     # 仓库名
#     filename="1B_clip.pth",          # 想要的文件名
#     cache_dir="/root/InternVideo/InternVideo2/multi_modality/model_cache"    # 存储路径
# )
# file_path = hf_hub_download(
#     repo_id="OpenGVLab/InternVideo2-Stage2_1B-224p-f4",     # 仓库名
#     filename="InternVideo2-stage2_1b-224p-f4.pt",          # 想要的文件名
#     cache_dir="/root/InternVideo/InternVideo2/multi_modality/model_cache"    # 存储路径
# )
# snapshot_download(
#     repo_id="google-bert/bert-large-uncased",
#     cache_dir="/root/InternVideo/InternVideo2/multi_modality/model_cache",
#     # local_dir="/root/InternVideo/InternVideo2/multi_modality/model_cache/bert-large-uncased",  # 可选：强制保存到这个目录
#     local_dir_use_symlinks=False  # 禁用符号链接，拷贝实际文件
# )


# file_path = hf_hub_download(
#     repo_id="OpenGVLab/InternVideo2_distillation_models",     # 仓库名
#     filename="stage1/L14/L14_dist_1B_stage2/pytorch_model.bin",          # 想要的文件名
#     cache_dir="/root/InternVideo/InternVideo2/multi_modality/model_cache"    # 存储路径
# )
file_path = hf_hub_download(
    repo_id="OpenGVLab/InternVideo2_distillation_models",     # 仓库名
    filename="stage1/L14/L14_ft_k710_f8/pytorch_model.bin",          # 想要的文件名
    cache_dir="/root/InternVideo/InternVideo2/multi_modality/model_cache"    # 存储路径
)
# print(f"Downloaded file saved at: {file_path}")
