import requests
import numpy as np
import cv2
import os, sys
from collections import defaultdict
from load_label_json import BehaviorClassifier
import torch
from demo_config import (Config,
                    eval_dict_leaf)
from demo.utils import (retrieve_text,
                  _frame_from_video,
                  setup_internvideo2,
                  retrieve_text_with_saved_features,
                  save_text_features,
                  calculate_iou)
from tqdm import tqdm
import math
from debug_function import debug_save_cropped_clip
from loguru import logger
logger.remove()
logger.add(sys.stdout, level="DEBUG")
# === 0. 配置参数 ===
VIDEO_PATH = "/root/InternVideo/InternVideo2/multi_modality/test_video/inhouse2.mp4"
TRACKING_API_URL = "http://localhost:9000/predict/"
LABEL_JSON_PATH = 'labels_copy.json'
TEXT_FEATURE_CACHE_PATH = 'label_feature_cache/text_features.npy'
OUTPUT_VIDEO_PATH = "/root/InternVideo/InternVideo2/multi_modality/test_video/smoking_annotated_segmented_v2.mp4"
FRAMES_PER_CLIP_FOR_MODEL = 4  # 为每个片段采样多少帧送入模型 FPS * CLIP_DURATION_SEC 模型固定值为4，写在config里面改了会报错
# --- 行为识别配置 ---
CLIP_DURATION_SEC = 4.0  # 定义一个行为片段的长度（秒）
CLIP_OVERLAP_RATIO = 0.2 # << 新增：片段裁切的重叠比例 (0.5 = 50% overlap)
MIN_PRESENCE_RATIO = 0.2 # 目标在一个片段中出现帧数的最小比例，低于此则不识别. MIN_PRESENCE_RATIO * CLIP_DURATION_SEC * FPS == 最小帧数量 > FRAMES_PER_CLIP_FOR_MODEL
BBOX_EXPANSION_FACTOR = 1.35 # << 新增：行为识别框的扩展比例，1.25表示长宽各扩展25%
# --- 静止检测配置 ---
USE_STATIC_DETECTION = True # << 新增: 是否启用静止检测以复用标签 (待修复，不起作用 ps：debug发现不是不起作用，而是这个检测移动的方法本身有问题，相邻帧的iou总是很高)
STATIC_IOU_THRESHOLD = 0.97 # << 新增: IoU阈值，高于此值视为静止。0.95表示95%重叠
# === 1. FastAPI 请求跟踪目标 ===
print("Step 1: Requesting tracking results from FastAPI...")
data = {'video_url': VIDEO_PATH, 'save_video': 'false', 'min_box_size': 100}  # 默认最小框大小为100像素
try:
    response = requests.post(TRACKING_API_URL, data=data)
    response.raise_for_status()
    tracking_results = response.json()["video_tracking"]
    print("Successfully received tracking results.")
except requests.exceptions.RequestException as e:
    print(f"Error: Could not connect to the tracking API at {TRACKING_API_URL}. Please ensure the service is running.")
    print(f"Details: {e}")
    exit()

# === 2. 初始化行为识别器 ===
print("Step 2: Initializing behavior classifier...")
config = Config.from_file('demo/internvideo2_stage2_config.py')
config = eval_dict_leaf(config)
intern_model, tokenizer = setup_internvideo2(config)
classifier = BehaviorClassifier(LABEL_JSON_PATH)
all_labels_for_model = classifier.all_descriptions
print("Behavior classifier initialized.")

# === 3. 提前保存或加载文本特征 ===
print("Step 3: Loading/Creating text features...")
if not os.path.exists(TEXT_FEATURE_CACHE_PATH):
    print(f"Cache not found. Creating text features at {TEXT_FEATURE_CACHE_PATH}...")
    save_text_features(all_labels_for_model, intern_model, save_path=TEXT_FEATURE_CACHE_PATH)
    print("Text features saved.")
# saved_data = np.load(TEXT_FEATURE_CACHE_PATH, allow_pickle=True).item()
saved_text_features = torch.load(TEXT_FEATURE_CACHE_PATH, map_location='cpu')
print("Text features loaded.")

# === 4. 打开视频，准备帧数据 ===
print("Step 4: Loading video frames into memory...")
video = cv2.VideoCapture(VIDEO_PATH)
if not video.isOpened():
    print(f"Error: Could not open video file {VIDEO_PATH}")
    exit()
fps = video.get(cv2.CAP_PROP_FPS)
frame_width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
# 注意: 这会将所有帧加载到内存，对于非常大的视频可能导致问题。
frames = [x for x in _frame_from_video(video)]
video.release()
print(f"Video loaded: {len(frames)} frames, {fps:.2f} FPS.")

# === 5. 构建每个目标的【时间片段集合】 ===
print("Step 5: Segmenting tracks into overlapping time-based clips...")
clip_duration_frames = int(fps * CLIP_DURATION_SEC)
# 计算滑动步长
stride_frames = int(clip_duration_frames * (1 - CLIP_OVERLAP_RATIO))
if stride_frames <= 0: # 防止无限循环
    stride_frames = 1 

# 结构: track_clip_data[track_id][clip_start_frame] = [list of frame detections]
track_clip_data = defaultdict(lambda: defaultdict(list))

# 1. 为了高效查找，先将跟踪结果按帧重组
detections_by_frame = defaultdict(list)
for frame_id, detections in enumerate(tracking_results):
    for det in detections:
        detections_by_frame[frame_id].append(det)

# 2. 对每个目标应用滑动窗口
unique_track_ids = set(det['id'] for dets in tracking_results for det in dets)

for track_id in unique_track_ids:
    # 找到这个目标出现的最早和最晚的帧
    track_frames = [fid for fid, dets in detections_by_frame.items() if any(d['id'] == track_id for d in dets)]
    if not track_frames:
        continue
    min_frame, max_frame = min(track_frames), max(track_frames)

    # 3. 以 stride_frames 为步长滑动窗口
    for clip_start_frame in range(min_frame, max_frame, stride_frames):
        clip_end_frame = clip_start_frame + clip_duration_frames
        
        detections_in_clip = []
        # 收集窗口内的所有检测
        for fid in range(clip_start_frame, clip_end_frame):
            if fid in detections_by_frame:
                for det in detections_by_frame[fid]:
                    if det['id'] == track_id:
                        detections_in_clip.append({
                            "frame_id": fid,
                            "bbox": det['bbox']
                        })
        
        if detections_in_clip:
            # 使用 clip_start_frame 作为唯一的片段标识符
            track_clip_data[track_id][clip_start_frame] = detections_in_clip

print(f"Segmented {len(unique_track_ids)} tracks into overlapping clips of {clip_duration_frames} frames (stride: {stride_frames} frames).")


# === 6. 对每个【时间片段】进行行为识别 ===
print("Step 6: Performing behavior recognition for each clip...")
clip_behavior_results = []
min_frames_in_clip = int(clip_duration_frames * MIN_PRESENCE_RATIO)
last_known_behavior = {} # << 新增: 存储每个track_id的最后一个非静止行为

# 创建一个扁平化的任务列表以便使用tqdm
tasks = []
# 按track_id和clip_index排序，确保时间顺序
sorted_track_ids = sorted(track_clip_data.keys())
for track_id in sorted_track_ids:
    sorted_clip_indices = sorted(track_clip_data[track_id].keys())
    for clip_index in sorted_clip_indices:
        detections_in_clip = track_clip_data[track_id][clip_index]
        tasks.append((track_id, clip_index, detections_in_clip))

for track_id, clip_index, detections_in_clip in tqdm(tasks, desc="Recognizing Behaviors in Clips"):
    if len(detections_in_clip) < min_frames_in_clip:
        continue

    # <<< 新增：静止检测逻辑 >>>
    is_static = False
    if USE_STATIC_DETECTION and len(detections_in_clip) > 1:
        total_iou = 0
        # 计算片段内连续帧bbox的平均IoU
        for i in range(len(detections_in_clip) - 1):
            box1 = detections_in_clip[i]['bbox']
            box2 = detections_in_clip[i+1]['bbox']
            logger.debug(f"Calculating IoU for track {track_id}, clip {clip_index}, frames {i} and {i+1}: {calculate_iou(box1, box2)}")
            total_iou += calculate_iou(box1, box2)
        logger.debug(f"Total IoU for track {track_id}, clip {clip_index}: {total_iou}")
        logger.debug(f"Average IoU for track {track_id}, clip {clip_index}: {total_iou / (len(detections_in_clip) - 1)}")
        avg_iou = total_iou / (len(detections_in_clip) - 1)
        
        if avg_iou >= STATIC_IOU_THRESHOLD:
            is_static = True

    if is_static and track_id in last_known_behavior:
        # 如果目标静止，并且我们有它之前的行为记录，则复用标签
        clip_behavior_results.append({
            "track_id": track_id,
            "clip_index": clip_index,
            "behavior_info": last_known_behavior[track_id] # 复用之前的行为信息
        })
        continue # 跳过模型推理，处理下一个片段
    # <<< 静止检测逻辑结束 >>>

    # --- 如果不静止，或没有历史记录，则执行正常的行为识别 ---
    cropped_frames = []
    # (这部分裁剪逻辑和之前一样，使用扩展框)
    for item in detections_in_clip:
        # ... [此处代码与上一版完全相同，计算扩展框并裁剪] ...
        fid = item['frame_id']
        bbox = item['bbox']
        x1, y1, x2, y2 = map(int, bbox)
        w, h = x2 - x1, y2 - y1
        center_x, center_y = x1 + w / 2, y1 + h / 2
        new_w = w * BBOX_EXPANSION_FACTOR
        new_h = h * BBOX_EXPANSION_FACTOR
        exp_x1 = max(0, int(center_x - new_w / 2))
        exp_y1 = max(0, int(center_y - new_h / 2))
        exp_x2 = min(frame_width, int(center_x + new_w / 2))
        exp_y2 = min(frame_height, int(center_y + new_h / 2))

        if fid < len(frames):
            frame = frames[fid]
            crop = frame[exp_y1:exp_y2, exp_x1:exp_x2]
            if crop.size > 0:
                cropped_frames.append(crop)

    if not cropped_frames:
        continue

    # 模型推理
    top_texts, top_probs = retrieve_text_with_saved_features(
        cropped_frames, saved_data, model=intern_model, topk=1, config=config
    )

    if top_texts:

        # 提取识别结果
        label = top_texts[0]
        confidence = float(top_probs[0])
        # >>> 在这里调用调试函数 <<<
        debug_save_cropped_clip(
            cropped_frames=cropped_frames,
            label=label,
            confidence=confidence,
            track_id=track_id,
            clip_index=clip_index,
            fps=fps, 
            output_dir='debug_clips'
        )
        # >>> 调用结束 <<<

        behavior_info = {
            "text": top_texts[0],
            "confidence": float(top_probs[0]),
            "hierarchy": classifier.get_hierarchy(top_texts[0])
        }
        clip_behavior_results.append({
            "track_id": track_id,
            "clip_index": clip_index,
            "behavior_info": behavior_info
        })
        
        # <<< 新增：更新该目标的“最后一次有效行为” >>>
        last_known_behavior[track_id] = behavior_info


# === 7. 创建【逐帧】行为映射，用于高效渲染（带置信度冲突解决） ===
print("Step 7: Creating a frame-by-frame behavior map with confidence resolution...")
# 结构: frame_behavior_map[frame_idx][track_id] = behavior_info
frame_behavior_map = defaultdict(dict)

# stride_frames 重新在这里计算，确保一致
stride_frames = int(clip_duration_frames * (1 - CLIP_OVERLAP_RATIO))
if stride_frames <= 0:
    stride_frames = 1

for result in tqdm(clip_behavior_results, desc="Building Frame Map with Conflict Resolution"):
    track_id = result['track_id']
    # 注意：这里的 clip_index 就是我们之前存储的 clip_start_frame
    clip_start_frame = result['clip_index'] 
    new_behavior_info = result['behavior_info']
    new_confidence = new_behavior_info['confidence']
    
    clip_end_frame = clip_start_frame + clip_duration_frames
    
    for i in range(clip_start_frame, min(clip_end_frame, total_frames)):
        # 检查当前帧是否已经有该目标的行为记录
        existing_behavior = frame_behavior_map[i].get(track_id)
        
        if not existing_behavior:
            # 如果没有，直接赋值
            frame_behavior_map[i][track_id] = new_behavior_info
        else:
            # 如果有，比较置信度
            existing_confidence = existing_behavior['confidence']
            if new_confidence > existing_confidence:
                # 如果新的置信度更高，则更新
                frame_behavior_map[i][track_id] = new_behavior_info
                
print(f"Behavior map created covering {len(frame_behavior_map)} frames.")


# === 8. 可视化并保存视频 ===
print(f"Step 8: Rendering annotated video and saving to {OUTPUT_VIDEO_PATH}...")
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (frame_width, frame_height))

for frame_idx, detections in tqdm(enumerate(tracking_results), total=total_frames, desc="Rendering Video"):
    frame_to_draw = frames[frame_idx].copy()
    behaviors_in_this_frame = frame_behavior_map.get(frame_idx, {})
    # 创建一个覆盖层用于绘制半透明效果
    overlay = frame_to_draw.copy()
    for det in detections:
        track_id = det['id']
        bbox = list(map(int, det['bbox']))
        x1, y1, x2, y2 = bbox
        # --- vvv 升级修改部分 vvv ---
        # 再次计算扩展框的坐标，用于可视化
        w, h = x2 - x1, y2 - y1
        center_x, center_y = x1 + w / 2, y1 + h / 2
        new_w = w * BBOX_EXPANSION_FACTOR
        new_h = h * BBOX_EXPANSION_FACTOR
        exp_x1 = max(0, int(center_x - new_w / 2))
        exp_y1 = max(0, int(center_y - new_h / 2))
        exp_x2 = min(frame_width, int(center_x + new_w / 2))
        exp_y2 = min(frame_height, int(center_y + new_h / 2))
        # 1. 在覆盖层上绘制红色、半透明的扩展框 (用填充矩形实现)
        red_color = (0, 0, 255) # BGR in OpenCV
        alpha = 0.08 # 透明度
        cv2.rectangle(overlay, (exp_x1, exp_y1), (exp_x2, exp_y2), red_color, -1) # -1 表示填充
        # --- ^^^ 升级修改结束 ^^^ ---
        # 查找该track_id在当前帧的行为信息
        behavior_info = behaviors_in_this_frame.get(track_id)
        color = (0, 255, 0) # 默认绿色
        label = f"ID: {track_id}"
        
        if behavior_info:
            behavior_text = behavior_info['text']
            confidence = behavior_info['confidence']
            label = f"ID: {track_id}: {behavior_text} ({confidence:.2f})"
        
        # 绘制【原始】边界框 (绘制在主图层上，会覆盖在半透明层之上)
        cv2.rectangle(frame_to_draw, (x1, y1), (x2, y2), color, 2)
        # 绘制标签
        label_size, base_line = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        y1_label = max(y1, label_size[1] + 10)
        cv2.rectangle(frame_to_draw, (x1, y1_label - label_size[1] - 10), (x1 + label_size[0], y1_label - base_line), color, cv2.FILLED)
        cv2.putText(frame_to_draw, label, (x1, y1_label - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # --- vvv 升级修改部分 vvv ---
    # 将带有半透明框的覆盖层与原始帧混合
    cv2.addWeighted(overlay, alpha, frame_to_draw, 1 - alpha, 0, frame_to_draw)
    # --- ^^^ 升级修改结束 ^^^ ---
    out.write(frame_to_draw)

out.release()
print(f"\nSuccessfully saved segmented behavior annotated video to {OUTPUT_VIDEO_PATH}")
