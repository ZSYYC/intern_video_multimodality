# 给定一个分类数据集路径，每个子文件夹名是类别名caption，里面都是对应视频文件，现在要将其转换成webvid格式，指定一个data_root将视频文件都复制到这个文件夹里面，然后指定anno_path，这是一个json文件，结构示例如下：[
#     {
#         "video": "video851.mp4",
#         "caption": "a child talking about a toy",
#         "duration": 0
#     },.... 其中duration 暂时都设为0
#     {
#         "video": "video7950.mp4",
#         "caption": "the girl was horrified",
#         "duration": 0
#     },
#     {
#         "video": "video7131.mp4",
#         "caption": "two runner stand at starting line and race around track with group as starting shot is fired",
#         "duration": 0
#     },

import os
import json
import shutil
from pathlib import Path

def convert_to_webvid_format(class_dataset_dir, data_root, anno_path):
    class_dataset_dir = Path(class_dataset_dir)
    data_root = Path(data_root)
    data_root.mkdir(parents=True, exist_ok=True)

    anno_list = []
    video_idx = 0

    # 遍历每个类别子文件夹
    for class_dir in sorted(class_dataset_dir.iterdir()):
        if class_dir.is_dir():
            caption = class_dir.name  # 类别名就是caption
            for video_file in sorted(class_dir.iterdir()):
                if video_file.suffix.lower() in [".mp4", ".avi", ".mov", ".mkv"]:
                    video_idx += 1
                    new_video_name = f"video{video_idx}.mp4"  # 统一保存为mp4后缀
                    dst_path = data_root / new_video_name

                    # 拷贝视频文件
                    shutil.copy(video_file, dst_path)

                    # 加入注释
                    anno_list.append({
                        "video": new_video_name,
                        "caption": caption,
                        "duration": 0
                    })

    # 写入json文件
    with open(anno_path, "w", encoding="utf-8") as f:
        json.dump(anno_list, f, indent=4, ensure_ascii=False)

    print(f"共处理 {video_idx} 个视频，标注文件已保存到 {anno_path}")


if __name__ == "__main__":
    # 输入分类数据集根目录
    class_dataset_dir = "/root/hmdb51"
    # 输出webvid格式视频存放目录
    data_root = "/root/hmdb51/webvid_videos"
    # 输出webvid格式标注文件路径
    anno_path = "/root/hmdb51/anno.json"

    convert_to_webvid_format(class_dataset_dir, data_root, anno_path)

