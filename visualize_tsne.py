import os
import cv2
import torch
import numpy as np
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from sklearn.manifold import TSNE
from matplotlib.lines import Line2D
# Assuming these utilities are in the PYTHONPATH or current directory
# You may need to adjust the import paths based on your project structure.
from demo.utils import (
    _frame_from_video,
    setup_internvideo2,
    frames2tensor,
)
from demo_config import Config, eval_dict_leaf

# Suppress harmless warnings from matplotlib
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module='matplotlib')


def get_video_features(video_path, model, config, device):
    """
    Extracts features for a single video file.
    """
    video = cv2.VideoCapture(video_path)
    frames = [x for x in _frame_from_video(video)]
    video.release()

    if not frames:
        return None

    fn = config.get('num_frames', 8)
    size_t = config.get('size_t', 224)
    frames_tensor = frames2tensor(frames, fnum=fn, target_size=(size_t, size_t), device=device)

    with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16):
        vid_feat = model.get_vid_feat(frames_tensor)

    # vid_feat = vid_feat / vid_feat.norm(dim=-1, keepdim=True)

    return vid_feat.squeeze().to(torch.float32).cpu().numpy()



def get_text_features(texts, model, tokenizer, device):
    """
    Extracts features for a list of text strings.
    """
    text_feats = []
    with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16):
        for text in texts:
            # Tokenize and encode text 在函数内部处理了
            # text_tokens = tokenizer(text, return_tensors="pt", padding=True, truncation=True).to(device)
            # Get text features
            text_feat = model.get_txt_feat(text)
            # text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)
            text_feats.append(text_feat.squeeze().to(torch.float32).cpu().numpy())
    return np.array(text_feats)


def visualize_features_tsne(features, labels, sources, font_path, output_path, title):
    """
    Performs t-SNE and visualizes the features, saving the plot to a file.
    """
    print("Performing t-SNE dimensionality reduction...")
    tsne = TSNE(n_components=2, perplexity=min(30, len(features)-1), n_iter=1000, random_state=42)
    tsne_results = tsne.fit_transform(features)

    print("Generating plot...")
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(15, 15))
    ax.set_aspect('equal', adjustable='box')
    # Setup custom font for Chinese characters
    try:
        font_prop = fm.FontProperties(fname=font_path, size=12)
    except FileNotFoundError:
        print(f"Warning: Font file not found at {font_path}. Using default font.")
        font_prop = fm.FontProperties(size=12)

    # Get unique video labels and assign colors and markers
    video_labels = sorted(list(set(l for l, s in zip(labels, sources) if s == 'video')))
    colors = plt.cm.get_cmap('tab20', len(video_labels))
    markers = ['o', 's', '^', 'P', 'D', 'X', 'v', '<', '>']
    video_style_map = {label: (colors(i), markers[i % len(markers)]) for i, label in enumerate(video_labels)}

    # Plot each point
    for i in range(len(tsne_results)):
        x, y = tsne_results[i]
        label = labels[i]
        source = sources[i]
        if source == 'video':
            color, marker = video_style_map[label]
            ax.scatter(x, y, color=color, marker=marker, s=4, alpha=0.8, label=label if i < len(video_labels) else "")
            # <-- 修改点：减小图上视频标签的字体大小 (例如从10改为7)
            ax.text(x + .1, y + .1, label, fontproperties=font_prop, fontsize=3)
        
        elif source == 'text':
            # <-- 修改点：减小文本五角星的大小 (例如从250改为150)
            ax.scatter(x, y, color='black', marker='*', s=4, alpha=1.0, zorder=1)
            # <-- 修改点：减小图上文本标签的字体大小 (例如从14改为10)
            ax.text(x + .1, y + .1, label, fontproperties=font_prop, fontsize=3, weight='bold', color='black')
    
    # Create a clean legend
    # handles, legend_labels = ax.get_legend_handles_labels()
    # by_label = dict(zip(legend_labels, handles)) # remove duplicates
    # ax.legend(by_label.values(), by_label.keys(), prop=font_prop, title="Video Classes", bbox_to_anchor=(1.05, 1), loc='upper left')
    
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles)) # 移除重复的标签
    # 将字典转换为列表，以便我们可以切片
    legend_items = list(by_label.items())
    # 如果标签数量超过40，则进行截断
    if len(legend_items) > 40:
        display_items = legend_items[:40]
        # 创建一个虚拟的handle用于显示省略号
        ellipsis_handle = Line2D([0], [0], marker='None', color='None', label='...')
        
        final_labels = [item[0] for item in display_items] + ['...']
        final_handles = [item[1] for item in display_items] + [ellipsis_handle]
    else:
        final_labels = list(by_label.keys())
        final_handles = list(by_label.values())
    # 为图例设置更小的字体
    legend_font_prop = font_prop.copy()
    legend_font_prop.set_size(6) # <-- 修改点：在这里减小图例文字大小 (例如从12改为9)
    ax.legend(final_handles, final_labels, prop=legend_font_prop, title="Video Classes", bbox_to_anchor=(1.05, 1), loc='upper left')
    
    ax.set_title(title, fontproperties=font_prop, fontsize=20, weight='bold')
    ax.set_xticks([])
    ax.set_yticks([])
    plt.tight_layout(rect=[0, 0, 0.85, 1]) # Adjust layout to make space for legend
    
    print(f"Saving visualization to {output_path}...")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print("Done.")


def main():
    parser = argparse.ArgumentParser(description="t-SNE visualization for video and text features.")
    parser.add_argument('--video_path', type=str,default='/root/tiny-Kinetics-400/train_256', help="Path to the video dataset root directory.")
    parser.add_argument('--texts', type=list, help="list of texts to visualize. e.g. [text1,text2,text3]")
    parser.add_argument('--font_path', type=str, default='/root/InternVideo/InternVideo2/multi_modality/simhei.ttf', help="Path to the TTF font file for Chinese labels.")
    parser.add_argument('--output_path', type=str, default="/root/tiny-Kinetics-400/tsne_visualization.png", help="Path to save the output PNG image.")
    parser.add_argument('--mode', type=str, choices=['video', 'text', 'both'], default='both', help="Visualization mode.")
    parser.add_argument('--config_path', type=str, default='/root/InternVideo/InternVideo2/multi_modality/scripts/pretraining/clip/L14/config.py', help="Path to the model config file.")

    args = parser.parse_args()
    args.texts = args.texts or os.listdir(args.video_path)  # If no texts provided, use video folder names
    # ---- Validation ----
    if args.mode in ['video', 'both'] and not args.video_path:
        raise ValueError("Video path must be provided for 'video' or 'both' mode.")
    if args.mode in ['text', 'both'] and not args.texts:
        raise ValueError("Texts must be provided for 'text' or 'both' mode.")
    if not os.path.exists(args.font_path):
        raise FileNotFoundError(f"Font file not found at: {args.font_path}")

    # ---- Setup Model ----
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    config = Config.from_file(args.config_path)
    config = eval_dict_leaf(config)
    model, tokenizer = setup_internvideo2(config)
    model = model.to(device).eval()

    # ---- Feature Extraction ----
    all_features = []
    all_labels = []
    all_sources = [] # To distinguish between 'video' and 'text'

    # 1. Process Videos
    if args.mode in ['video', 'both']:
        print(f"Processing videos from: {args.video_path}")
        class_folders = [d for d in os.listdir(args.video_path) if os.path.isdir(os.path.join(args.video_path, d))]
        for class_name in tqdm(class_folders, desc="Processing Classes"):
            class_path = os.path.join(args.video_path, class_name)
            for video_file in os.listdir(class_path):
                if not video_file.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                    continue
                video_file_path = os.path.join(class_path, video_file)
                # try:
                vid_feat = get_video_features(video_file_path, model, config, device)
                if vid_feat is not None:
                    all_features.append(vid_feat)
                    all_labels.append(class_name)
                    all_sources.append('video')
                # except Exception as e:
                #     print(f"Could not process video {video_file_path}: {e}")

    # 2. Process Texts
    if args.mode in ['text', 'both']:
        text_list = args.texts
        print(f"Processing texts: {text_list}")
        text_feats = get_text_features(text_list, model, tokenizer, device)
        all_features.extend(text_feats)
        all_labels.extend(text_list)
        all_sources.extend(['text'] * len(text_list))

    if not all_features:
        print("No features were extracted. Exiting.")
        return

    # ---- Visualization ----
    all_features = np.array(all_features)
    title = f"t-SNE Visualization of {args.mode.capitalize()} Features"
    visualize_features_tsne(all_features, all_labels, all_sources, args.font_path, args.output_path, title)


if __name__ == "__main__":
    main()

