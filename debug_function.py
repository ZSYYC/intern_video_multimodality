import cv2
import os
import time
import numpy as np

def debug_save_cropped_clip(
    cropped_frames: list, 
    label: str, 
    confidence: float, 
    track_id: int, 
    clip_index: int, 
    fps: float, 
    output_dir: str = 'debug_clips'
):
    """
    将裁剪出的帧序列保存为MP4视频，用于调试行为识别结果。
    视频的时长将与原始片段时长匹配。

    文件名格式: <label>_<confidence>_tid<track_id>_cid<clip_index>_<timestamp>.mp4

    Args:
        cropped_frames (list): 包含OpenCV图像（numpy aarrays）的列表。
        label (str): 模型识别出的行为标签。
        confidence (float): 识别结果的置信度。
        track_id (int): 目标的跟踪ID。
        clip_index (int): 目标轨迹的时间片段索引。
        fps (float): 该片段的原始帧率（FPS）。
        output_dir (str, optional): 保存视频的目录。 Defaults to 'debug_clips'.
    """
    if not cropped_frames:
        print("[Debug] Warning: cropped_frames is empty. Cannot save video.")
        return

    
    # 清理标签中的非法文件名字符
    safe_label = "".join(c for c in label if c.isalnum() or c in (' ', '_')).rstrip()
    safe_label = safe_label.replace(' ', '_')
    # 构建包含label子文件夹的路径
    output_subdir = os.path.join(output_dir, safe_label)
    # 确保输出目录存在（包括label子文件夹）
    os.makedirs(output_subdir, exist_ok=True)

    # 生成唯一文件名
    timestamp = int(time.time() * 1000)
    filename = (
        f"{safe_label}_{confidence:.3f}_tid{track_id}_cid{clip_index}_{timestamp}.mp4"
    )
    output_path = os.path.join(output_subdir, filename)

    try:
        # 获取第一帧的尺寸，作为视频尺寸
        first_frame = cropped_frames[0]
        if not isinstance(first_frame, np.ndarray) or first_frame.ndim != 3:
             print(f"[Debug] Error: Invalid frame data for track {track_id}, clip {clip_index}.")
             return

        height, width, _ = first_frame.shape
        
        # 使用动态计算出的FPS
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        if not out.isOpened():
            print(f"[Debug] Error: Could not open video writer for path: {output_path}")
            return
            
        for frame in cropped_frames:
            # 确保所有帧都与视频尺寸一致
            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(frame, (width, height))
            out.write(frame)
            
        out.release()
        
    except Exception as e:
        print(f"[Debug] An error occurred while saving video {output_path}: {e}")
