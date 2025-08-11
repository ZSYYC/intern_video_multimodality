from fastapi import FastAPI, File, UploadFile, Form
from typing import List, Optional
from ultralytics import YOLO
import numpy as np
import cv2
import uvicorn
import os
import uuid

app = FastAPI()
model = YOLO("model_cache/yolo11m.pt")  # 只检测人类，类别ID为0

PEOPLE_CLASS_ID = 0
PEOPLE_LABEL = "person"
VIDEO_SAVE_DIR = "tracked_videos"
os.makedirs(VIDEO_SAVE_DIR, exist_ok=True)


@app.post("/predict/")
async def predict(
    image_files: Optional[List[UploadFile]] = File(None),
    video_url: Optional[str] = Form(None),
    save_video: bool = Form(False),
    min_box_size: Optional[int] = Form(0)  # 新增参数，默认不限制
):
    results_all = []

    # 图片检测逻辑
    if image_files:
        for image_file in image_files:
            contents = await image_file.read()
            np_img = np.frombuffer(contents, np.uint8)
            img = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

            results = model(img,classes=[0])
            image_results = []

            for result in results:
                boxes = result.boxes
                if boxes is None or boxes.cls is None:
                    continue

                for box, cls_id, conf in zip(boxes.xyxy, boxes.cls, boxes.conf):
                    if int(cls_id.item()) == PEOPLE_CLASS_ID:
                        x1, y1, x2, y2 = map(float, box)
                        w, h = x2 - x1, y2 - y1
                        if w < min_box_size or h < min_box_size:
                            continue  # 过滤过小的目标
                        image_results.append({
                            "bbox": [x1, y1, x2, y2],
                            "label": PEOPLE_LABEL,
                            "confidence": float(conf)
                        })

            results_all.append({
                "filename": image_file.filename,
                "detections": image_results
            })

        return {"image_detection": results_all}

    # 视频跟踪逻辑
    elif video_url:
        if save_video:
            output_path = os.path.join(VIDEO_SAVE_DIR, f"{uuid.uuid4().hex}.mp4")
            results = model.track(
                source=video_url,
                show=False,
                tracker="./bot_sort.yaml", # ReID暂时没有看到效果，可能需要再配置一下
                save=True,
                save_dir=VIDEO_SAVE_DIR,
                name=os.path.splitext(os.path.basename(output_path))[0],
                classes=[0]
            )
            return {"message": "视频跟踪完成", "saved_video": output_path}

        else:
            results = model.track(source=video_url, show=False, tracker="./bot_sort.yaml", stream=True)
            tracking_results = []
            for frame_idx, result in enumerate(results):
                frame_data = []
                if result.boxes and result.boxes.id is not None:
                    for box, cls_id, conf, track_id in zip(result.boxes.xyxy, result.boxes.cls, result.boxes.conf, result.boxes.id):
                        if int(cls_id.item()) == PEOPLE_CLASS_ID:
                            x1, y1, x2, y2 = map(float, box)
                            w, h = x2 - x1, y2 - y1
                            if w < min_box_size or h < min_box_size:
                                continue  # 过滤掉小框
                            frame_data.append({
                                "frame": frame_idx,
                                "id": int(track_id),
                                "bbox": [x1, y1, x2, y2],
                                "label": PEOPLE_LABEL,
                                "confidence": float(conf)
                            })
                tracking_results.append(frame_data)
            return {"video_tracking": tracking_results}

    else:
        return {"error": "请上传图片或提供视频 URL"}

# ✅ 启动服务（在 python 中启动 uvicorn）
if __name__ == "__main__":
    uvicorn.run("human_det_server:app", host="0.0.0.0", port=9000, reload=False)
