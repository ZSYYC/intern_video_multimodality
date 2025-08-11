import os
import json
import shutil
import random
from pathlib import Path
from typing import List, Tuple

def split_data(data: List[Tuple[Path, str]], ratios: Tuple[float, float, float]):
    assert abs(sum(ratios) - 1.0) < 1e-6, "ratios must sum to 1.0"

    total = len(data)
    random.shuffle(data)

    r_train, r_val, r_test = ratios

    # 用更强硬的方式防止 test 有数据
    if r_test == 0.0:
        n_test = 0
        n_train = int(total * r_train)
        n_val = total - n_train
    elif r_val == 0.0:
        n_val = 0
        n_train = int(total * r_train)
        n_test = total - n_train
    else:
        n_train = int(total * r_train)
        n_val = int(total * r_val)
        n_test = total - n_train - n_val

    train_data = data[:n_train]
    val_data = data[n_train:n_train + n_val]
    test_data = data[n_train + n_val:] if n_test > 0 else []

    return train_data, val_data, test_data



def process_subset(subset_name, videos, dst_root, start_idx, anno_list):
    dst_dir = dst_root / subset_name
    dst_dir.mkdir(parents=True, exist_ok=True)
    idx = start_idx

    for video_path, caption in videos:
        idx += 1
        new_video_name = f"video{idx}.mp4"
        dst_path = dst_dir / new_video_name

        # 拷贝视频并转换后缀为 .mp4
        shutil.copy(video_path, dst_path)

        anno_list.append({
            "video": new_video_name,
            "caption": caption,
            "duration": 0
        })

    return idx, anno_list

def convert_to_webvid_format(
    class_dataset_dir,
    data_root,
    split_ratio=(0.8, 0.2, 0.0)  # train, val, test
):
    class_dataset_dir = Path(class_dataset_dir)
    data_root = Path(data_root)
    data_root.mkdir(parents=True, exist_ok=True)

    all_videos = []

    # 收集所有视频路径和对应 caption
    for class_dir in sorted(class_dataset_dir.iterdir()):
        if class_dir.is_dir():
            caption = class_dir.name
            for video_file in sorted(class_dir.iterdir()):
                if video_file.suffix.lower() in [".mp4", ".avi", ".mov", ".mkv"]:
                    all_videos.append((video_file, caption))

    print(f"共发现 {len(all_videos)} 个视频，开始划分数据集...")

    # 数据集划分
    train_videos, val_videos, test_videos = split_data(all_videos, split_ratio)

    # 每个子集的注释列表和视频拷贝
    video_idx = 0
    subsets = {
        "train": train_videos,
        "val": val_videos,
        "test": test_videos
    }

    for subset_name, subset_videos in subsets.items():
        if len(subset_videos) == 0:
            continue
        anno_list = []
        video_idx, anno_list = process_subset(subset_name, subset_videos, data_root, video_idx, anno_list)
        # 写入标注文件
        anno_path = data_root / f"{subset_name}.json"
        with open(anno_path, "w", encoding="utf-8") as f:
            json.dump(anno_list, f, indent=4, ensure_ascii=False)
        print(f"{subset_name} 集: {len(subset_videos)} 个视频，标注文件保存至 {anno_path}")

    print("全部处理完成！")

if __name__ == "__main__":
    class_dataset_dir = "/root/hmdb51"
    data_root = "/root/hmdb51_webvid"
    split_ratio = (0.8, 0.2, 0.0)  # train:val:test

    convert_to_webvid_format(class_dataset_dir, data_root, split_ratio)
