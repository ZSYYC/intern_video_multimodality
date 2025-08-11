import torch
import sys

def list_ckpt_keys(ckpt_path, show_shapes=False):
    # 加载 checkpoint
    ckpt = torch.load(ckpt_path, map_location='cpu')

    # 如果包含 'module' 或 'model' 字段，取出对应的字典
    if 'module' in ckpt:
        ckpt = ckpt['module']
    elif 'model' in ckpt:
        ckpt = ckpt['model']

    print(f"Total params: {len(ckpt)}\n")
    for name, param in ckpt.items():
        if show_shapes and hasattr(param, 'shape'):
            print(f"{name} \t {tuple(param.shape)}")
        else:
            print(name)

if __name__ == "__main__":
    # if len(sys.argv) < 2:
    #     print("Usage: python list_ckpt_keys.py <ckpt_path> [--shapes]")
    # else:
    #     ckpt_path = sys.argv[1]
    #     show_shapes = "--shapes" in sys.argv
    #     list_ckpt_keys(ckpt_path, show_shapes)

    # ckpt_path = "/root/InternVideo/InternVideo2/multi_modality/model_cache/L14/L14_ft_k710_f8.bin"
    # ckpt_path = "/root/InternVideo/InternVideo2/multi_modality/model_cache/s14/InternVideo2-stage2-clip.bin"
    # ckpt_path = "/root/InternVideo/InternVideo2/multi_modality/model_cache/s14/S14_ft_k710_f8.bin"
    ckpt_path = "/root/InternVideo/InternVideo2/multi_modality/model_cache/s14/mobileclip_blt.pt"
    # ckpt_path = "/root/InternVideo/InternVideo2/multi_modality/model_cache/models--OpenGVLab--InternVideo2-Stage2_1B-224p-f4/snapshots/4362e1f88a992e7edbfd7696f7f78b7f79426dfd/InternVideo2-stage2_1b-224p-f4.pt"
    list_ckpt_keys(ckpt_path, show_shapes=False)
