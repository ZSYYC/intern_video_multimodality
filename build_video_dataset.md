### 🤖 Assistant



好的，完全理解您的新任务。核心目标是利用这套时空行为识别流水线，对一批未标注的视频进行**批量自动化标注**，并生成两个核心产物：

1.  **结构化标注文件**：为每个输入视频生成一个对应的JSON文件，详细记录每一帧中每个目标的行为。
2.  **全局标签统计**：生成一个全局文件，统计所有视频中标注出的所有行为标签，以及它们各自出现的总次数。

您提到的模型变更（从相似度比对模型变为直接生成文本的VLM模型）是关键。我们将修改代码以适应这种变化，特别是处理“没有置信度”的情况。

下面是根据您的新需求修改后的完整代码，以及详细的逐行解释。

---

### 修改后的代码

```python
import requests
import numpy as np
import cv2
import os
from collections import defaultdict
from tqdm import tqdm
import json

# ==============================================================================
# === 模拟VLM模型调用 (Placeholder for your real VLM model call) ============
# ==============================================================================
# 请在此处替换为您真实的VLM模型调用逻辑。
# 这个函数应该接收裁剪出的视频帧，然后返回一个描述行为的字符串。
# 为了让脚本能独立运行，这里我们用一个随机返回预设标签的函数来模拟。
def get_behavior_from_vlm(cropped_frames):
    """
    这是一个占位符函数，用于模拟一个视觉语言模型（VLM）。
    在您的实际应用中，您需要在这里集成您自己的模型推理代码。

    Args:
        cropped_frames (list): 一个包含多张OpenCV图像（作为numpy数组）的列表。

    Returns:
        str: 一个描述行为的文本字符串。
    """
    if not cropped_frames:
        return ""
    # 模拟VLM可能生成的几种标签
    possible_labels = ["a person is walking", "a person is smoking", "a person is using phone", "a person standing still"]
    # 简单的随机选择一个作为模拟输出
    return np.random.choice(possible_labels)

# ==============================================================================
# === 0. 配置参数 (Configuration) =============================================
# ==============================================================================
# --- 输入/输出路径 ---
INPUT_VIDEO_DIR = "/root/unlabeled_videos/"  #  << 修改: 输入未标注视频的文件夹路径
OUTPUT_ANNOTATION_DIR = "/root/generated_annotations/" # << 新增: 输出JSON标注文件的文件夹路径
OUTPUT_VISUALIZED_VIDEO_DIR = "/root/visualized_videos/" # << 新增: (可选)输出可视化视频的文件夹路径
GLOBAL_LABEL_STATS_PATH = "/root/generated_annotations/label_statistics.txt" # << 新增: 全局标签统计文件的保存路径

# --- 服务与模型配置 ---
TRACKING_API_URL = "http://localhost:9000/predict/"
SAVE_VISUALIZED_VIDEOS = True  # << 新增: 是否保存带标注的可视化视频，方便调试

# --- 行为识别流程配置 (与之前类似) ---
CLIP_DURATION_SEC = 3.0
CLIP_OVERLAP_RATIO = 0.2
MIN_PRESENCE_RATIO = 0.2
BBOX_EXPANSION_FACTOR = 1.35
# 注意: 由于VLM直接输出文本，不再需要`LABEL_JSON_PATH`和`TEXT_FEATURE_CACHE_PATH`

# ==============================================================================
# === 主处理流程 (Main Processing Logic) =======================================
# ==============================================================================

def process_video(video_path, output_annotation_path, output_visualized_path):
    """
    处理单个视频文件，进行跟踪、分段、识别和保存标注。
    返回在该视频中识别到的标签及其计数的字典。
    """
    print(f"\n===== Processing video: {os.path.basename(video_path)} =====")
    
    # === 1. FastAPI 请求跟踪目标 ===
    print("Step 1: Requesting tracking results...")
    data = {'video_url': video_path, 'save_video': 'false', 'min_box_size': 100}
    try:
        response = requests.post(TRACKING_API_URL, data=data)
        response.raise_for_status()
        tracking_results = response.json()["video_tracking"]
    except requests.exceptions.RequestException as e:
        print(f"Error: Could not process video {video_path} via tracking API. Skipping. Details: {e}")
        return {} # 返回空字典表示处理失败

    # === 2. 打开视频，准备帧数据 ===
    print("Step 2: Loading video frames...")
    video = cv2.VideoCapture(video_path)
    if not video.isOpened():
        print(f"Error: Could not open video file {video_path}. Skipping.")
        return {}
    fps = video.get(cv2.CAP_PROP_FPS)
    frame_width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = [x for x in _frame_from_video(video)]
    video.release()
    print(f"Video loaded: {len(frames)} frames, {fps:.2f} FPS.")

    # === 3. 构建每个目标的【时间片段集合】 (与之前完全相同) ===
    print("Step 3: Segmenting tracks into clips...")
    clip_duration_frames = int(fps * CLIP_DURATION_SEC)
    stride_frames = max(1, int(clip_duration_frames * (1 - CLIP_OVERLAP_RATIO)))
    
    detections_by_frame = defaultdict(list)
    for frame_id, detections in enumerate(tracking_results):
        for det in detections:
            detections_by_frame[frame_id].append(det)

    track_clip_data = defaultdict(lambda: defaultdict(list))
    unique_track_ids = set(det['id'] for dets in tracking_results for det in dets)

    for track_id in unique_track_ids:
        track_frames = [fid for fid, dets in detections_by_frame.items() if any(d['id'] == track_id for d in dets)]
        if not track_frames: continue
        min_frame, max_frame = min(track_frames), max(track_frames)
        for clip_start_frame in range(min_frame, max_frame, stride_frames):
            clip_end_frame = clip_start_frame + clip_duration_frames
            detections_in_clip = []
            for fid in range(clip_start_frame, clip_end_frame):
                if fid in detections_by_frame:
                    for det in detections_by_frame[fid]:
                        if det['id'] == track_id:
                            detections_in_clip.append({"frame_id": fid, "bbox": det['bbox']})
            if detections_in_clip:
                track_clip_data[track_id][clip_start_frame] = detections_in_clip

    # === 4. 对每个【时间片段】进行行为识别 (使用VLM) ===
    print("Step 4: Performing behavior recognition using VLM...")
    clip_behavior_results = []
    min_frames_in_clip = int(clip_duration_frames * MIN_PRESENCE_RATIO)
    local_label_counts = defaultdict(int) # 用于统计当前视频的标签

    tasks = []
    for track_id in sorted(track_clip_data.keys()):
        for clip_index in sorted(track_clip_data[track_id].keys()):
            tasks.append((track_id, clip_index, track_clip_data[track_id][clip_index]))

    for track_id, clip_index, detections_in_clip in tqdm(tasks, desc="Recognizing Behaviors"):
        if len(detections_in_clip) < min_frames_in_clip:
            continue
        
        # 裁剪逻辑不变
        cropped_frames = []
        for item in detections_in_clip:
            fid, bbox = item['frame_id'], item['bbox']
            x1, y1, x2, y2 = map(int, bbox)
            w, h = x2 - x1, y2 - y1
            center_x, center_y = x1 + w / 2, y1 + h / 2
            new_w, new_h = w * BBOX_EXPANSION_FACTOR, h * BBOX_EXPANSION_FACTOR
            exp_x1, exp_y1 = max(0, int(center_x-new_w/2)), max(0, int(center_y-new_h/2))
            exp_x2, exp_y2 = min(frame_width, int(center_x+new_w/2)), min(frame_height, int(center_y+new_h/2))
            if fid < len(frames):
                crop = frames[fid][exp_y1:exp_y2, exp_x1:exp_x2]
                if crop.size > 0:
                    cropped_frames.append(crop)

        if not cropped_frames:
            continue

        # <<< 修改: 调用VLM模型进行推理 >>>
        behavior_text = get_behavior_from_vlm(cropped_frames)

        if behavior_text:
            # <<< 新增: 累积当前视频的标签计数 >>>
            local_label_counts[behavior_text] += 1
            
            # <<< 修改: 结果不包含置信度 >>>
            behavior_info = {"text": behavior_text}
            clip_behavior_results.append({
                "track_id": track_id,
                "clip_index": clip_index, # clip_start_frame
                "behavior_info": behavior_info
            })

    # === 5. 创建【逐帧】行为映射 (冲突解决策略简化) ===
    print("Step 5: Creating a frame-by-frame behavior map...")
    frame_behavior_map = defaultdict(dict)
    
    # 由于没有置信度，我们采用“后来者覆盖”策略来解决重叠片段的冲突。
    # 这意味着时间上更靠后的片段的识别结果会覆盖较早片段的结果。
    for result in tqdm(clip_behavior_results, desc="Building Frame Map"):
        track_id = result['track_id']
        clip_start_frame = result['clip_index']
        behavior_info = result['behavior_info']
        clip_end_frame = clip_start_frame + clip_duration_frames
        
        for i in range(clip_start_frame, min(clip_end_frame, total_frames)):
            frame_behavior_map[i][track_id] = behavior_info # 直接赋值，实现“后来者覆盖”

    # === 6. 保存结构化标注数据到JSON文件 ===
    print(f"Step 6: Saving annotations to {output_annotation_path}...")
    final_annotation_data = {
        "video_info": {
            "filename": os.path.basename(video_path),
            "fps": fps,
            "width": frame_width,
            "height": frame_height,
            "total_frames": total_frames,
        },
        "annotations": {
            str(frame_idx): {
                str(track_id): info for track_id, info in behaviors.items()
            } for frame_idx, behaviors in frame_behavior_map.items()
        }
    }
    with open(output_annotation_path, 'w', encoding='utf-8') as f:
        json.dump(final_annotation_data, f, indent=4, ensure_ascii=False)

    # === 7. (可选) 可视化并保存视频 ===
    if SAVE_VISUALIZED_VIDEOS:
        print(f"Step 7: Rendering annotated video to {output_visualized_path}...")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_visualized_path, fourcc, fps, (frame_width, frame_height))

        for frame_idx, detections in tqdm(enumerate(tracking_results), total=total_frames, desc="Rendering Video"):
            frame_to_draw = frames[frame_idx].copy()
            behaviors_in_this_frame = frame_behavior_map.get(frame_idx, {})
            
            for det in detections:
                track_id = det['id']
                bbox = list(map(int, det['bbox']))
                x1, y1, x2, y2 = bbox
                
                behavior_info = behaviors_in_this_frame.get(track_id)
                color = (0, 255, 0) # Green
                label = f"ID: {track_id}"
                if behavior_info:
                    label = f"ID: {track_id}: {behavior_info['text']}"
                
                cv2.rectangle(frame_to_draw, (x1, y1), (x2, y2), color, 2)
                label_size, base_line = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                y1_label = max(y1, label_size[1] + 10)
                cv2.rectangle(frame_to_draw, (x1, y1_label - label_size[1] - 10), (x1 + label_size[0], y1_label - base_line), color, cv2.FILLED)
                cv2.putText(frame_to_draw, label, (x1, y1_label - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
            out.write(frame_to_draw)
        out.release()

    print(f"Finished processing {os.path.basename(video_path)}.")
    return local_label_counts

# ==============================================================================
# ======================== 脚本主入口 (Script Entry Point) =======================
# ==============================================================================
if __name__ == "__main__":
    
    # --- 准备工作：创建输出目录 ---
    os.makedirs(OUTPUT_ANNOTATION_DIR, exist_ok=True)
    if SAVE_VISUALIZED_VIDEOS:
        os.makedirs(OUTPUT_VISUALIZED_VIDEO_DIR, exist_ok=True)
        
    # --- 初始化全局标签统计器 ---
    global_label_counts = defaultdict(int)
    
    # --- 遍历输入目录中的所有视频文件 ---
    video_files = [f for f in os.listdir(INPUT_VIDEO_DIR) if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))]
    if not video_files:
        print(f"No video files found in {INPUT_VIDEO_DIR}. Exiting.")
        exit()
        
    print(f"Found {len(video_files)} videos to process.")

    for video_filename in video_files:
        video_path = os.path.join(INPUT_VIDEO_DIR, video_filename)
        base_name = os.path.splitext(video_filename)[0]
        
        # 定义输出文件路径
        output_annotation_path = os.path.join(OUTPUT_ANNOTATION_DIR, f"{base_name}_annotations.json")
        output_visualized_path = os.path.join(OUTPUT_VISUALIZED_VIDEO_DIR, f"{base_name}_visualized.mp4")

        # 调用主处理函数
        local_counts = process_video(video_path, output_annotation_path, output_visualized_path)
        
        # --- 更新全局标签统计 ---
        for label, count in local_counts.items():
            global_label_counts[label] += count
            
    # --- 8. 所有视频处理完毕，保存全局标签统计数据 ---
    print("\n===== All videos processed. Saving global label statistics... =====")
    
    # 按计数值从高到低排序
    sorted_labels = sorted(global_label_counts.items(), key=lambda item: item[1], reverse=True)
    
    with open(GLOBAL_LABEL_STATS_PATH, 'w', encoding='utf-8') as f:
        f.write("Global Behavior Label Statistics\n")
        f.write("================================\n")
        f.write(f"Total unique labels: {len(sorted_labels)}\n\n")
        for label, count in sorted_labels:
            f.write(f"{label}: {count}\n")
            
    print(f"Global label statistics saved to {GLOBAL_LABEL_STATS_PATH}")
    print("Annotation generation process completed.")

```

### 代码修改详解

#### 1. **配置参数 (Section 0)**
-   **`VIDEO_PATH` -> `INPUT_VIDEO_DIR`**: 从处理单个文件改为处理整个文件夹。
-   **新增 `OUTPUT_ANNOTATION_DIR`**: 指定生成的JSON标注文件存放的位置。
-   **新增 `OUTPUT_VISUALIZED_VIDEO_DIR`**: （可选）指定可视化视频的输出位置。
-   **新增 `GLOBAL_LABEL_STATS_PATH`**: 指定最终全局标签统计文件的路径。
-   **新增 `SAVE_VISUALIZED_VIDEOS`**: 一个布尔开关，方便您决定是否需要生成带标注的视频用于检查。
-   **移除了 `LABEL_JSON_PATH` 和 `TEXT_FEATURE_CACHE_PATH`**: 因为新的VLM模型不再需要预设的标签列表和它们的特征缓存。

#### 2. **模拟VLM模型调用**
-   **新增 `get_behavior_from_vlm` 函数**: 这是一个**占位符（Placeholder）**。
    -   **目的**: 它的作用是模拟您所说的VLM模型。它接收裁剪好的视频帧列表，并返回一个字符串，如 "a person is smoking"。
    -   **关键**: **您需要将这个函数内部的逻辑替换为您自己真实VLM模型的推理代码**。目前，它只是随机选择一个预设标签，以保证整个脚本可以完整运行和测试。

#### 3. **主处理逻辑封装**
-   **新增 `process_video` 函数**: 之前在脚本顶层运行的所有逻辑（从请求跟踪到保存可视化视频）都被封装进了这个函数。
    -   **目的**: 这样可以使主程序更加清晰，可以轻松地对文件夹中的每个视频循环调用此函数。
    -   **返回值**: 该函数会返回一个字典 (`local_label_counts`)，包含了**当前这个视频**中识别出的所有标签及其出现次数。

#### 4. **主入口 `if __name__ == "__main__":`**
-   这是脚本的启动点。
-   **创建输出目录**: 脚本开始时会自动检查并创建所需的输出文件夹。
-   **初始化 `global_label_counts`**: 这是一个全局字典，用于累加所有视频的标签计数。
-   **循环处理视频**:
    -   它会遍历 `INPUT_VIDEO_DIR` 目录下的所有视频文件。
    -   为每个视频构建输入和输出路径。
    -   调用 `process_video` 函数处理单个视频。
    -   将 `process_video` 返回的局部计数值 (`local_counts`) 更新到 `global_label_counts` 中。

#### 5. **行为识别步骤的修改 (Step 4)**
-   **模型调用**:
    -   `retrieve_text_with_saved_features(...)` 被替换为对我们模拟的 `get_behavior_from_vlm(cropped_frames)` 的简单调用。
-   **结果处理**:
    -   由于VLM直接返回文本，结果字典 `behavior_info` 中不再有 `'confidence'` 字段，只有一个 `'text'` 字段。
    -   **新增 `local_label_counts`**: 在识别出一个标签后，立即在当前视频的计数器中加一。

#### 6. **逐帧映射与冲突解决的修改 (Step 5)**
-   **简化策略**: 之前的版本使用置信度来决定当两个重叠片段覆盖同一帧时，哪个标签胜出。
-   **新策略 "后来者覆盖" (Last-Write-Wins)**: 由于现在没有置信度，我们采用了一个简单的策略：在时间上更靠后的片段的识别结果，将直接覆盖之前片段的结果。这在代码中体现为 `frame_behavior_map[i][track_id] = behavior_info` 的直接赋值操作，没有 `if/else` 判断。

#### 7. **新增步骤：保存标注数据 (Step 6)**
-   **生成JSON**: 在处理完一个视频的所有片段后，脚本会构建一个大型字典 `final_annotation_data`。
    -   `video_info`: 包含视频的元数据（文件名、FPS等）。
    -   `annotations`: 核心数据，其结构为 `{"帧号": {"目标ID": {"text": "行为描述"}}}`。
-   **写入文件**: 使用 `json.dump` 将这个字典保存为格式化的JSON文件，每个视频一个。

#### 8. **新增步骤：保存全局统计 (Step 8)**
-   **处理完成之后**: 当所有视频都处理完毕，脚本会执行这个最后步骤。
-   **排序**: 为了方便查看，它会根据标签的出现次数对 `global_label_counts` 进行降序排序。
-   **写入文本文件**: 将排序后的结果（"标签: 次数"）写入到 `GLOBAL_LABEL_STATS_PATH` 指定的文件中。

### 如何使用这套新脚本

1.  **配置路径**: 修改 `INPUT_VIDEO_DIR`, `OUTPUT_ANNOTATION_DIR`, `OUTPUT_VISUALIZED_VIDEO_DIR` 和 `GLOBAL_LABEL_STATS_PATH` 为您系统中的实际路径。
2.  **启动依赖服务**: 确保您的目标跟踪API服务在 `http://localhost:9000/predict/` 上正在运行。
3.  **集成您的VLM模型**: **这是最重要的一步**。找到 `get_behavior_from_vlm` 函数，将其中的模拟逻辑替换为您自己模型的实际调用代码。您的代码需要加载模型，对输入的 `cropped_frames` 进行预处理，执行推理，然后返回一个文本字符串。
4.  **运行脚本**: 直接执行 `python your_script_name.py`。
5.  **检查结果**:
    -   在 `OUTPUT_ANNOTATION_DIR` 中，您会找到与输入视频同名的 `.json` 标注文件。
    -   在 `OUTPUT_VISUALIZED_VIDEO_DIR` 中，您会找到（如果开启了）带标注的 `.mp4` 视频。
    -   在 `GLOBAL_LABEL_STATS_PATH` 文件中，您会看到所有标签的汇总统计。

