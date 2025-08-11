import json
import random
import os
from collections import defaultdict
from typing import Tuple

def convert_msrvtt_to_webvid(msrvtt_json_path, output_json_path, video_dir=None):
    """
    将 MSRVTT 数据集的 json 转换为 WebVid 格式。
    
    Args:
        msrvtt_json_path: MSRVTT 原始 json 文件路径
        output_json_path: 转换后的 WebVid 格式 json 文件路径
        video_dir: 可选参数，用于判断视频文件是否存在(如果需要)
    """
    # 1. 读取MSRVTT的json文件
    with open(msrvtt_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 2. 将同一个video_id的多个caption归类
    video_caption_dict = defaultdict(list)
    for item in data["sentences"]:
        video_id = item["video_id"]
        caption = item["caption"]
        video_caption_dict[video_id].append(caption)

    # 3. 构建WebVid格式
    webvid_list = []
    for video_id, captions in video_caption_dict.items():
        caption = random.choice(captions)  # 随机选择一个caption
        video_file = f"{video_id}.mp4"

        # 如果指定了video_dir，可以判断视频文件是否存在
        if video_dir:
            if not os.path.exists(os.path.join(video_dir, video_file)):
                continue

        webvid_list.append({
            "video": video_file,
            "caption": caption,
            "duration": 0  # MSRVTT没有duration字段，这里默认填0
        })

    # 4. 保存转换后的数据
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(webvid_list, f, indent=4, ensure_ascii=False)

    # 5. 打印统计信息
    print(f"转换完成！共 {len(webvid_list)} 个视频。")
    return len(webvid_list)

def convert_and_split_msrvtt(
    msrvtt_json_path: str,
    output_dir: str,
    split_ratio: float = 0.8,
    video_dir: str = None,
    seed: int = 42
) -> Tuple[int, int]:
    """
    将 MSRVTT 的 json 转换为 WebVid 格式，并按比例拆分为 train/test。

    Args:
        msrvtt_json_path: MSRVTT 原始 json 文件路径
        output_dir: 输出目录
        split_ratio: 训练集比例（0~1之间）
        video_dir: 可选，视频文件路径目录，若提供则会过滤不存在的视频
        seed: 随机种子，保证可复现
    """
    random.seed(seed)

    # 1. 读取MSRVTT json
    with open(msrvtt_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 2. 按 video_id 聚合 caption
    video_caption_dict = defaultdict(list)
    for item in data["sentences"]:
        video_caption_dict[item["video_id"]].append(item["caption"])

    # 3. 构建 WebVid 格式
    webvid_list = []
    for video_id, captions in video_caption_dict.items():
        caption = random.choice(captions)
        video_file = f"{video_id}.mp4"

        if video_dir and not os.path.exists(os.path.join(video_dir, video_file)):
            continue

        webvid_list.append({
            "video": video_file,
            "caption": caption,
            "duration": 0
        })

    # 4. 打乱顺序并按比例切分
    random.shuffle(webvid_list)
    split_idx = int(len(webvid_list) * split_ratio)
    train_list = webvid_list[:split_idx]
    test_list = webvid_list[split_idx:]

    # 5. 输出文件
    os.makedirs(output_dir, exist_ok=True)
    train_path = os.path.join(output_dir, "train.json")
    test_path = os.path.join(output_dir, "test.json")

    with open(train_path, "w", encoding="utf-8") as f:
        json.dump(train_list, f, indent=4, ensure_ascii=False)
    with open(test_path, "w", encoding="utf-8") as f:
        json.dump(test_list, f, indent=4, ensure_ascii=False)

    # 6. 打印统计信息
    print(f"总样本数: {len(webvid_list)}")
    print(f"Train: {len(train_list)}  Test: {len(test_list)}")
    print(f"已生成: {train_path}, {test_path}")

    return len(train_list), len(test_list)

if __name__ == "__main__":
    msrvtt_json = "/root/MSRVTT/MSRVTT_data.json"     # 输入的MSRVTT标注文件
    output_json = "/root/MSRVTT/msrvtt_to_webvid.json"  # 输出文件路径
    video_dir = "/root/MSRVTT/MSRVTT_Videos"  # 可选：视频文件目录，如果需要过滤掉不存在的视频可以传
    output_dir = "/root/MSRVTT/webvid_split"  # 输出目录
    # total = convert_msrvtt_to_webvid(msrvtt_json, output_json, video_dir=video_dir)
    # print(f"WebVid格式数据集数量：{total}")
    train_num, test_num = convert_and_split_msrvtt(
        msrvtt_json,
        output_dir,
        split_ratio=0.85,   # 自定义比例，85% 训练集
        video_dir=video_dir      # 如果想过滤不存在的视频，传视频目录
    )
