import cv2
import argparse
from datetime import timedelta

def get_video_info(video_path):
    """获取视频的基本信息"""
    cap = cv2.VideoCapture(video_path)
    
    # 检查视频是否成功打开
    if not cap.isOpened():
        print(f"错误：无法打开视频文件 {video_path}")
        return None
    
    # 获取视频信息
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps if fps > 0 else 0
    
    # 释放资源
    cap.release()
    
    # 打印信息
    print(f"视频基本信息:")
    print(f"  分辨率: {width}x{height}")
    print(f"  帧率: {fps:.2f} fps")
    print(f"  总帧数: {frame_count}")
    print(f"  时长: {timedelta(seconds=duration)}")
    
    return {
        'fps': fps,
        'width': width,
        'height': height,
        'frame_count': frame_count,
        'duration': duration
    }

def sample_video(input_path, output_path, target_fps=None, duration=None):
    """
    采样视频
    
    参数:
        input_path: 输入视频路径
        output_path: 输出视频路径
        target_fps: 目标帧率 (如果为None，则保持原帧率)
        duration: 截取时长（秒）(如果为None，则截取整个视频)
    """
    # 获取视频信息
    info = get_video_info(input_path)
    if info is None:
        return False
    
    # 打开输入视频
    cap = cv2.VideoCapture(input_path)
    
    # 确定输出参数
    out_fps = target_fps if target_fps is not None else info['fps']
    out_frame_count = int(duration * out_fps) if duration is not None else info['frame_count']
    frame_skip = max(1, round(info['fps'] / out_fps)) if target_fps is not None else 1
    
    # 定义编码器并创建VideoWriter对象
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, out_fps, (info['width'], info['height']))
    
    # 采样视频
    frame_counter = 0
    output_frames = 0
    
    while True:
        ret, frame = cap.read()
        if not ret or (duration is not None and output_frames >= out_frame_count):
            break
        
        # 按照指定的帧率采样
        if frame_counter % frame_skip == 0:
            out.write(frame)
            output_frames += 1
        
        frame_counter += 1
    
    # 释放资源
    cap.release()
    out.release()
    
    print(f"采样完成!")
    print(f"  输出路径: {output_path}")
    print(f"  目标帧率: {out_fps:.2f} fps")
    print(f"  输出帧数: {output_frames}")
    
    return True

def main():
    parser = argparse.ArgumentParser(description='MP4视频处理器')
    parser.add_argument('--input_file',default='/root/InternVideo/InternVideo2/multi_modality/test_video/108.mp4', help='输入MP4文件路径')
    parser.add_argument('--output', '-o', default='/root/InternVideo/InternVideo2/multi_modality/test_video/inhouse2.mp4', help='输出MP4文件路径')
    parser.add_argument('--fps', default=15.0, type=float, help='目标帧率')
    parser.add_argument('--duration',default=240.0, type=float, help='截取时长(秒)')

    args = parser.parse_args()
    
    # 显示视频信息
    get_video_info(args.input_file)
    
    # 如果指定了输出参数，则进行采样
    if args.fps is not None or args.duration is not None:
        sample_video(args.input_file, args.output, args.fps, args.duration)

if __name__ == "__main__":
    main()    