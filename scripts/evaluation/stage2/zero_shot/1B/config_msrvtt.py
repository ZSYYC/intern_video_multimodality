from configs.data import *
from configs.model import *

# chmod +x /root/InternVideo/InternVideo2/multi_modality/scripts/evaluation/stage2/zero_shot/1B/eval_msrvtt.sh
# ./scripts/evaluation/stage2/zero_shot/1B/eval_msrvtt.sh
# sed -i 's/\r$//' ./scripts/evaluation/stage2/zero_shot/1B/eval_msrvtt.sh


# ========================= data ==========================
# NOTE The train_file will not be used during the evaluation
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


num_workers = 4

best_key = ["act_val_match","v2t_r1"]

# ========================= input ==========================
num_frames = 4
num_frames_test = 4
batch_size = 64
batch_size_test = 64
max_txt_l = 40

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
text_enc = "bert_large"
model = dict(
    model_cls="InternVideo2_Stage2",
    vision_encoder=dict(
        # backbone
        name="pretrain_internvideo2_1b_patch14_224",
        img_size=224, 
        num_frames="${num_frames}",
        tubelet_size=1,
        patch_size=14, 
        d_model=1408,
        clip_embed_dim=768,
        clip_teacher_embed_dim=3200,
        clip_teacher_final_dim=768,
        clip_norm_type='l2',
        clip_return_layer=6,
        clip_student_return_interval=1,
        pretrained=None,
        use_checkpoint=False,
        checkpoint_num=40,
        use_flash_attn=True,
        use_fused_rmsnorm=True,
        use_fused_mlp=True,
        # clip teacher
        clip_teacher=None,
        clip_input_resolution=224,
        clip_teacher_return_interval=1,
        # mask
        video_mask_type="random",
        video_mask_ratio=0.8,
        image_mask_type="random",
        image_mask_ratio=0.5,
        sep_image_video_pos_embed=True,
        keep_temporal=False,
        only_mask=True
    ),
    text_encoder="${TextEncoders[${text_enc}]}",
    multimodal=dict(enable=True),
    embed_dim=512,
    temp=0.07,
    freeze_vision=True,
    open_vision_clip_projector=True, # 是否训练vision_encoder的clip_projector，仅在freeze_vision=True时生效
    freeze_text=True,
    open_text_projection=False, # 是否训练text_encoder的projection_layer，仅在freeze_text=True时生效
    find_unused_parameters=False # DDP 会追踪哪些参数被用到了，未用到的参数会跳过梯度同步，避免报错。
)

criterion = dict(
    loss_weight=dict(
        vtc=1.0, # 视觉-文本对比损失（类似 CLIP loss）
        mlm=0.0, # 1.0 Masked Language Modeling
        vtm=0.1, # 1.0 视觉-文本匹配（ITM loss） 当设置为0，find_unused_parameters=True。
        mvm=0.0,
        uta=0.0,
    ),  # 0: disabled.
    vtm_hard_neg=True, # 优先训练粗排分数较高但不匹配的 pair，这能提高匹配区分能力。
    mlm_masking_prob=0.5,
    distill_final_features=True,
    clip_loss_ratio=[1., 1.]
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

evaluate = False # 是否是仅评估模式
deep_fusion = False
evaluation = dict(
    eval_frame_ensemble="concat",  # [concat, max, mean, lse]
    eval_x_only=False, # eval_x = ret_test_match
    k_test=32, # 128 重排序使用。为了加速，不会对所有文本/视频做 cross-encoder，而是只重排 top-k 候选（默认 k=128）。
    eval_offload=True,  # offload gpu tensors to cpu to save memory.
)

use_half_precision = True
use_bf16 = True

gradient_checkpointing = True # for text encoder
use_flash_sdp = False
use_mem_efficient_sdp = False and not use_flash_sdp
compile_model = False

# ========================= wandb ==========================
wandb = dict(
    enable=False,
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
log_freq = 10
seed = 42

save_latest = True
auto_resume = True
jump_evaluate = False
pretrained_path = "/root/InternVideo/InternVideo2/multi_modality/model_cache/models--OpenGVLab--InternVideo2-Stage2_1B-224p-f4/snapshots/4362e1f88a992e7edbfd7696f7f78b7f79426dfd/InternVideo2-stage2_1b-224p-f4.pt"

deepspeed = dict(
    enable=True,
    stage=1,
)
