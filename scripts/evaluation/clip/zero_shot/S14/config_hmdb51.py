from configs.data import *
from configs.model import *

# ========================= data ==========================
train_file = dict(
    anno_path="/root/hmdb51_webvid/train.json", 
    data_root="/root/hmdb51_webvid/train",
    media_type="video",
    is_act_rec=True,
)
test_file = dict(act_val=dict(
    anno_path="/root/hmdb51_webvid/val.json", 
    data_root="/root/hmdb51_webvid/val",
    media_type="video",
    is_act_rec=True,
))
test_types = ["act_val"]
num_workers = 4

stop_key = "act_val_emb/" # act_val/, act_val_emb/  有效

# ========================= input ==========================
num_frames = 8
num_frames_test = 8
batch_size = 32
batch_size_test = 64
max_txt_l = 32

inputs = dict(
    image_res=224,
    video_input=dict(
        num_frames="${num_frames}",
        sample_type="rand", # 随机采样 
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
        embed_dim=384,
        num_heads=6,
        mlp_ratio=4,
        init_values=0.1,
        qk_normalization=True,
        depth=12,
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
    vision_ckpt_path="/root/InternVideo/InternVideo2/multi_modality/model_cache/s14/S14_dist_1B_stage2.bin",
    load_vision_ckpt_from_internvideo2_stage2=False,
    text_ckpt_path="/root/InternVideo/InternVideo2/multi_modality/model_cache/s14/mobileclip_blt.pt",
    # extra_ckpt_path="/root/InternVideo/InternVideo2/multi_modality/model_cache/s14/InternVideo2-stage2-clip.bin" # 加载额外的检查点，微调后被调整后的权重，通常直接覆盖原权重
)

criterion = dict(
    loss_weight=dict(
        vtc=1.0, 
    ),  # 0: disabled.
)

optimizer = dict(
    opt="adamW",
    lr=8e-4,
    opt_betas=[0.9, 0.999],  # default
    weight_decay=0.05,
    max_grad_norm=3.,  # requires a positive float, use -1 to disable
    # use a different lr for some modules, e.g., larger lr for new modules
    different_lr=dict(enable=False, module_names=[], lr=1e-3),
)

scheduler = dict(sched="cosine", epochs=10, min_lr_multi=0.01, warmup_epochs=1)

evaluate = True
deep_fusion = False
evaluation = dict(
    eval_frame_ensemble="concat",  # [concat, max, mean, lse]
    eval_x_only=False,
    k_test=128,
    eval_offload=True,  # offload gpu tensors to cpu to save memory.
)

use_half_precision = True
use_bf16 = True
gradient_checkpointing = True

# ========================= wandb ==========================
wandb = dict(
    enable=False,
    entity="likunchang",  # username or team name to store the runs, see https://docs.wandb.ai/ref/python/init
    project="InternVideo2_CLIP",  # setup in your command line
)
dist_url = "env://"
device = "cuda"
mode = "pt"

# ========================= others ==========================
output_dir = None  # output dir
resume = False  # if True, load optimizer and scheduler states as well
debug = False
log_freq = 10
seed = 42

save_latest = True
save_iter = 500
auto_resume = True

pretrained_path = "/root/InternVideo/InternVideo2/multi_modality/scripts/evaluation/clip/zero_shot/S14/zs_hmdb51_stage2/ckpt_best.pth"  # path to pretrained model weights, for resume only?
# pretrained_path = "/root/InternVideo/InternVideo2/multi_modality/scripts/evaluation/clip/zero_shot/S14/zs_hmdb51_train_visison/ckpt_latest.pth"  # path to pretrained model weights, for resume only?

deepspeed = dict(
    enable=False,
    stage=0,
)