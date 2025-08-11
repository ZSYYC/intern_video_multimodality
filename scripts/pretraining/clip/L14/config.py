from configs.data import *
from configs.model import *

# ========================= data ==========================
# train_corpus = "data_25m"
# train_file = "${available_corpus[${train_corpus}]}"  # for lazy evaluation
# test_file = dict(act_val=available_corpus["k400_act_val"])
# test_types = ["act_val"]

# 数据集下载 https://huggingface.co/datasets/friedrichor/MSR-VTT/tree/main 
# train_file = dict(
#     anno_path="/root/MSRVTT/webvid_split/train.json",
#     data_root="/root/MSRVTT/MSRVTT_Videos",
#     media_type="video",
# )  
# test_file = dict(ret_test=dict(
#     anno_path="/root/MSRVTT/webvid_split/msrvtt_ret_test1k.json",
#     data_root="/root/MSRVTT/MSRVTT_Videos",
#     media_type="video"
# ))
# test_types = ["ret_test"]
# num_workers = 4
# stop_key = None
# best_key = ["ret_test_match", "txt_r1"]

train_file = dict(
    anno_path="/root/tiny-Kinetics-400/train_anno.json", 
    data_root="/root/tiny-Kinetics-400/train_webvid_videos",
    media_type="video",
    is_act_rec=True,
    min_caption_length=1,  # 最小的caption长度
    has_multi_vision_gt=False,  # 是否有多个视觉ground truth
)
test_file = dict(act_val=dict(
    anno_path="/root/tiny-Kinetics-400/val_anno.json",
    data_root="/root/tiny-Kinetics-400/val_webvid_videos",
    media_type="video",
    is_act_rec=True,
    min_caption_length=1,  # 最小的caption长度
    has_multi_vision_gt=False,  # 是否有多个视觉ground truth
))
test_types = ["act_val"]
num_workers = 4
stop_key = None
best_key = ["act_val_match", "txt_r1"]
# ========================= input ==========================
num_frames = 8
num_frames_test = 8
batch_size = 256 # 256
batch_size_test = 64 # 64
max_txt_l = 32

inputs = dict(
    image_res=224,
    video_input=dict(
        num_frames="${num_frames}",
        sample_type="rand",
        num_frames_test="${num_frames_test}",
        sample_type_test="middle",
        random_aug=False,
    ),
    max_txt_l=dict(image="${max_txt_l}", video="${max_txt_l}"),
    batch_size=dict(image="${batch_size}", video="${batch_size}"),
    batch_size_test=dict(image="${batch_size_test}", video="${batch_size_test}"),
)

# ========================= model ==========================
model = dict(
    model_cls="InternVideo2_CLIP_small",
    vision_encoder=dict(
        name="internvideo2",
        in_chans=3,
        patch_size=14,
        img_size=224,
        qkv_bias=False,
        drop_path_rate=0.,
        head_drop_path_rate=0.,
        embed_dim=1024,
        num_heads=16,
        mlp_ratio=4,
        init_values=0.1,
        qk_normalization=True,
        depth=24,
        use_flash_attn=True,
        use_fused_rmsnorm=True,
        use_fused_mlp=True,
        fused_mlp_heuristic=1,
        drop_cls_token=False,
        attn_pool_num_heads=16,
        clip_embed_dim=768,
        layerscale_no_force_fp32=True,
        num_frames=8,
        tubelet_size=1,
        sep_pos_embed=False,
        use_checkpoint=False,
        checkpoint_num=0,
        align_dim=512,
    ),
    text_encoder=dict(
        name="mobileclip_b"
    ),
    temp=1 / 100.0,
    temp_min=1 / 100.0,
    freeze_vision=True,
    open_vision_clip_projector=True,
    freeze_text=True,
    open_text_projection=False,
    open_text_lora=False,
    vision_ckpt_path="/root/InternVideo/InternVideo2/multi_modality/model_cache/L14/L14_ft_k710_ft_k700_f8.bin",
    # vision_ckpt_path="/root/InternVideo/InternVideo2/multi_modality/model_cache/L14/L14_ft_k710_f8.bin",
    # vision_ckpt_path="/root/InternVideo/InternVideo2/multi_modality/model_cache/L14/L14_dist_1B_stage2.bin",
    load_vision_ckpt_from_internvideo2_stage2=False,
    text_ckpt_path="/root/InternVideo/InternVideo2/multi_modality/model_cache/s14/mobileclip_blt.pt",
    # https://huggingface.co/OpenGVLab/InternVideo2_distillation_models/tree/main/clip/L14
    extra_ckpt_path="/root/InternVideo/InternVideo2/multi_modality/model_cache/L14/InternVideo2_distillation_models_l14.bin" # 加载额外的检查点，微调后被调整后的权重，通常直接覆盖原权重
)

criterion = dict(
    loss_weight=dict(
        vtc=1.0, 
    ),  # 0: disabled.
)

optimizer = dict(
    opt="adamW",
    lr=4e-4,
    opt_betas=[0.9, 0.98],  # default
    weight_decay=0.2,
    max_grad_norm=-1,  # requires a positive float, use -1 to disable
    # use a different lr for some modules, e.g., larger lr for new modules
    different_lr=dict(enable=False, module_names=[], lr=1e-3),
)

scheduler = dict(sched="cosine", epochs=3, min_lr_multi=0.01, warmup_epochs=0.6)

evaluate = True
deep_fusion = False
evaluation = dict(
    eval_frame_ensemble="concat",  # [concat, max, mean, lse]
    eval_x_only=False,
    k_test=32,
    eval_offload=True,  # offload gpu tensors to cpu to save memory.
)

use_half_precision = True
use_bf16 = True
gradient_checkpointing = True

# ========================= wandb ==========================
wandb = dict(
    enable=True,
    entity="2865244661-sholl",  # username or team name to store the runs, see https://docs.wandb.ai/ref/python/init
    project="InternVideo2_CLIP",  # setup in your command line
)
dist_url = "env://"
device = "cuda"
mode = "pt"

# ========================= others ==========================
output_dir = None  # output dir
resume = False  # if True, load optimizer and scheduler states as well
debug = False
log_freq = 1
seed = 42

save_latest = True
save_iter = 500
auto_resume = True
pretrained_path = ""  # path to pretrained model weights, for resume only?

deepspeed = dict(
    enable=True,
    stage=1,
)

# chmod +x /root/InternVideo/InternVideo2/multi_modality/scripts/pretraining/clip/L14/run.sh
# ./scripts/pretraining/clip/L14/run.sh
# sed -i 's/\r$//' ./scripts/pretraining/clip/L14/run.sh