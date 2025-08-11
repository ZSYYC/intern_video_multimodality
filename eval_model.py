import csv
import os
import pandas as pd
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from collections import defaultdict, Counter
import seaborn as sns
from matplotlib import rcParams
from matplotlib.font_manager import FontProperties
import cv2
import torch
from loguru import logger

# --- 假设这些工具函数和配置类在您的项目中已经存在 ---
from demo_config import Config, eval_dict_leaf
from demo.utils import (retrieve_text_with_saved_features,
                      _frame_from_video,
                      setup_internvideo2,
                      save_text_features)

# --- 1. 模型初始化函数 ---

def initialize_model(config_path: str, captions: list, cache_path: str):
    """
    加载并初始化 InternVideo2 模型，并获取缓存的文本特征。
    如果缓存不存在，则会根据提供的 captions 自动创建。

    Args:
        config_path (str): 模型配置文件的路径 (e.g., 'demo/internvideo2_stage2_config.py')。
        captions (list): 所有可能的分类标签列表 (e.g., ['走路', '跑步', '吸烟'])。
        cache_path (str): 文本特征缓存文件的保存/加载路径 (e.g., 'text_features.npy')。

    Returns:
        tuple: 包含 (模型对象, 配置字典, 加载的文本特征) 的元组。
               如果初始化失败，则返回 (None, None, None)。
    """
    try:
        logger.info("开始初始化模型...")
        
        # 加载模型配置
        config = Config.from_file(config_path)
        config = eval_dict_leaf(config)

        # 设置 InternVideo2 模型
        model, _ = setup_internvideo2(config) # 我们在这里不需要 tokenizer
        
        logger.info("模型加载成功。")

        # 检查或创建文本特征缓存
        cache_dir = os.path.dirname(cache_path)
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            
        if not os.path.exists(cache_path):
            logger.warning(f"缓存文件未找到: {cache_path}。正在创建新的缓存...")
            save_text_features(captions, model, save_path=cache_path)
            logger.info("文本特征缓存创建成功。")
        else:
            logger.info(f"从 {cache_path} 加载已缓存的文本特征。")

        # 加载文本特征
        saved_text_features = torch.load(cache_path, map_location='cpu')
        logger.info("模型和文本特征初始化完成。")

        return model, config, saved_text_features

    except Exception as e:
        logger.error(f"模型初始化过程中发生错误: {e}")
        return None, None, None

# --- 2. 视频推理函数 ---

def predict_video(video_path: str, model, config, text_features):
    """
    使用已初始化的模型对单个视频文件进行分类预测。

    Args:
        video_path (str): 需要进行推理的视频文件路径。
        model: 从 initialize_model() 返回的模型对象。
        config: 从 initialize_model() 返回的配置字典。
        text_features: 从 initialize_model() 返回的已加载的文本特征。

    Returns:
        tuple: 包含 (预测类别, 预测分数) 的元组。
               例如: ('吸烟', 0.9876)
               如果处理失败，则返回 (None, None)。
    """
    if not os.path.exists(video_path):
        logger.error(f"视频文件不存在: {video_path}")
        return None, None
        
    try:
        # 打开并读取视频帧
        video = cv2.VideoCapture(video_path)
        if not video.isOpened():
            logger.error(f"无法打开视频文件: {video_path}")
            return None, None
            
        frames = [x for x in _frame_from_video(video)]
        video.release()

        if not frames:
            logger.warning(f"无法从视频中提取任何帧: {video_path}")
            return None, None

        # 执行文本-视频检索，只获取 top 1
        texts, probs = retrieve_text_with_saved_features(
            frames,
            text_features,
            model=model,
            topk=1, # 只关心最匹配的结果
            config=config
        )

        # 检查是否成功获取结果
        if texts and probs:
            pred_class = texts[0]
            pred_score = float(probs[0]) # 确保是标准的 float 类型
            return pred_class, pred_score
        else:
            logger.warning(f"未能从视频 {video_path} 检索到任何结果。")
            return None, None

    except Exception as e:
        logger.error(f"处理视频 {video_path} 时发生错误: {e}")
        return None, None

def evaluate_model(test_dir, predict_fn, label_to_chinese_dict, output_path, model, config, text_features):
    """
    对模型进行全面评估

    参数:
    test_dir: 测试集根目录，每个子文件夹是一个类别
    predict_fn: 模型预测函数，输入为图片路径，返回(top1_label, confidence)
    label_to_chinese_dict: 类别标签到中文名称的映射字典
    output_path: 输出Excel文件路径
    """
    # 存储评估结果
    results = []

    # 获取所有类别
    all_classes = [d for d in os.listdir(test_dir) if os.path.isdir(os.path.join(test_dir, d))]
    print(f"发现 {len(all_classes)} 个类别")

    # 对每个类别进行评估
    for class_name in tqdm(all_classes, desc="评估类别"):
        class_dir = os.path.join(test_dir, class_name)

        # 获取该类别下的所有视频
        video_paths = [os.path.join(class_dir, f) for f in os.listdir(class_dir) 
                      if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))]

        if not video_paths:
            print(f"警告: 类别 {class_name} 没有视频，跳过")
            continue

        # 统计变量
        correct_count = 0
        wrong_predictions = []
        confidences = []
        wrong_confidences = []

        # 对该类别下的所有视频进行预测
        for video_path in video_paths:
            try:
                pred_label, confidence = predict_fn(video_path, model=model, config=config, text_features=text_features)
                confidences.append(confidence)

                if pred_label == class_name:
                    correct_count += 1
                else:
                    wrong_predictions.append(pred_label)
                    wrong_confidences.append(confidence)
            except Exception as e:
                print(f"处理视频 {video_path} 时出错: {e}")

        # 计算准确率
        accuracy = correct_count / len(video_paths) if video_paths else 0

        # 统计误检标签
        wrong_label_counts = Counter(wrong_predictions)
        wrong_labels = ", ".join([f"{label}({count})" for label, count in wrong_label_counts.most_common()])

        # 计算误检置信度统计
        if wrong_confidences:
            wrong_conf_mean = np.mean(wrong_confidences)
            wrong_conf_max = np.max(wrong_confidences)
            wrong_conf_min = np.min(wrong_confidences)
        else:
            wrong_conf_mean = wrong_conf_max = wrong_conf_min = "N/A"

        # 计算所有预测的置信度统计
        if confidences:
            conf_mean = np.mean(confidences)
            conf_max = np.max(confidences)
            conf_min = np.min(confidences)

            # 分析置信度分布，找出可能的阈值
            if len(confidences) > 1:
                # 使用正确预测和错误预测的置信度分布差异来推荐阈值
                correct_confidences = [conf for i, conf in enumerate(confidences) 
                                      if i < len(video_paths) and predict_fn(video_paths[i])[0] == class_name]

                if correct_confidences and wrong_confidences:
                    # 使用正确预测的置信度的5%分位数作为推荐阈值
                    recommended_threshold = np.percentile(correct_confidences, 5)
                else:
                    recommended_threshold = "无法确定"
            else:
                recommended_threshold = "样本不足"
        else:
            conf_mean = conf_max = conf_min = recommended_threshold = "N/A"

        # 将英文标签转换为中文
        chinese_class_name = label_to_chinese_dict.get(class_name, class_name)

        # 转换误检标签为中文
        chinese_wrong_labels = []
        for label_count in wrong_label_counts.most_common():
            label, count = label_count
            chinese_label = label_to_chinese_dict.get(label, label)
            chinese_wrong_labels.append(f"{chinese_label}({count})")

        chinese_wrong_labels_str = ", ".join(chinese_wrong_labels)

        # 存储结果
        results.append({
            "类别": chinese_class_name,
            "样本数": len(video_paths),
            "准确率": f"{accuracy:.2%}",
            "误检标签": chinese_wrong_labels_str,
            "误检置信度均值": wrong_conf_mean if isinstance(wrong_conf_mean, str) else f"{wrong_conf_mean:.4f}",
            "误检置信度最大值": wrong_conf_max if isinstance(wrong_conf_max, str) else f"{wrong_conf_max:.4f}",
            "误检置信度最小值": wrong_conf_min if isinstance(wrong_conf_min, str) else f"{wrong_conf_min:.4f}",
            "总体置信度均值": conf_mean if isinstance(conf_mean, str) else f"{conf_mean:.4f}",
            "总体置信度最大值": conf_max if isinstance(conf_max, str) else f"{conf_max:.4f}",
            "总体置信度最小值": conf_min if isinstance(conf_min, str) else f"{conf_min:.4f}",
            "推荐置信度阈值": recommended_threshold if isinstance(recommended_threshold, str) else f"{recommended_threshold:.4f}"
        })

    # 创建DataFrame并保存到Excel
    df = pd.DataFrame(results)

    # 按准确率排序（从低到高）
    df['准确率数值'] = df['准确率'].str.rstrip('%').astype('float') / 100
    df = df.sort_values('准确率数值')
    df = df.drop('准确率数值', axis=1)

    # 保存到Excel
    df.to_excel(output_path, index=False)
    print(f"评估结果已保存到 {output_path}")

    # 生成一些可视化统计图表
    generate_visualizations(df, output_path.replace('.xlsx', '_visualizations.pdf'))

    return df

def generate_visualizations(df, output_path, font_path='/root/InternVideo/InternVideo2/multi_modality/simhei.ttf'):
    """生成评估结果的可视化统计图，并使用本地图形字体显示中文字符"""
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    import seaborn as sns
    from matplotlib.font_manager import FontProperties
    import numpy as np

    # 全局设置中文字体
    mpl.rcParams['font.family'] = ['sans-serif']
    mpl.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体为黑体
    mpl.rcParams['axes.unicode_minus'] = False    # 解决负号显示问题

    # 确保字体路径正确且可用
    font = FontProperties(fname=font_path)

    # 创建一个新的图形
    plt.figure(figsize=(15, 10))

    # 准确率分布直方图
    plt.subplot(2, 2, 1)
    accuracy_values = df['准确率'].str.rstrip('%').astype('float') / 100
    sns.histplot(accuracy_values, bins=20)
    plt.title('类别准确率分布', fontproperties=font)
    plt.xlabel('准确率', fontproperties=font)
    plt.ylabel('类别数量', fontproperties=font)

    # 样本数量与准确率的关系散点图
    plt.subplot(2, 2, 2)
    plt.scatter(df['样本数'], accuracy_values)
    plt.title('样本数与准确率关系', fontproperties=font)
    plt.xlabel('样本数', fontproperties=font)
    plt.ylabel('准确率', fontproperties=font)

    # 置信度分布
    plt.subplot(2, 2, 3)
    conf_values = pd.to_numeric(df['总体置信度均值'].replace('N/A', np.nan), errors='coerce')
    conf_values = conf_values.dropna()
    if not conf_values.empty:
        sns.histplot(conf_values, bins=20)
        plt.title('置信度均值分布', fontproperties=font)
        plt.xlabel('置信度', fontproperties=font)
        plt.ylabel('类别数量', fontproperties=font)

    # 准确率最低的10个类别
    plt.subplot(2, 2, 4)
    if '准确率数值' in df.columns:
        worst_classes = df.nsmallest(10, '准确率数值')
    else:
        # 如果没有准确率数值列，创建一个
        df['准确率数值'] = df['准确率'].str.rstrip('%').astype('float') / 100
        worst_classes = df.nsmallest(10, '准确率数值')

    # 对于条形图，我们需要特殊处理中文标签
    # 使用数字索引代替中文类别名
    indices = range(len(worst_classes))
    values = worst_classes['准确率数值'].values * 100  # 转换回百分比

    # 创建条形图
    bars = plt.barh(indices, values)

    # 设置Y轴标签为类别名称
    plt.yticks(indices, ['' for _ in indices])  # 先设置为空

    ax = plt.gca() # 获取当前子图的坐标轴对象
    ax.set_xlim(right=100) # 假设准确率是0-100，确保右边界是100%
    # 调整左边距以为文本留出空间，例如，将左边界设置为-20
    ax.set_xlim(left=-25) # 你可能需要根据标签的长度调整这个值
    # 手动添加中文标签
    for i, (_, row) in enumerate(worst_classes.iterrows()):
        # 放置文本在y轴左侧的一个固定位置
        plt.text(-10, i, row['类别'], ha='right', va='center', fontproperties=font)

    plt.title('准确率最低的10个类别', fontproperties=font)
    plt.xlabel('准确率(%)', fontproperties=font)

    plt.tight_layout()

    # 保存为PNG格式而不是PDF，以确保中文正确显示
    png_path = output_path.replace('.pdf', '.png')
    plt.savefig(png_path, dpi=300, bbox_inches='tight')
    print(f"可视化统计图已保存到 {png_path}")

    # 如果仍然需要PDF格式，可以尝试以下方法
    try:
        # 使用cairo后端可能会更好地支持中文
        from matplotlib.backends.backend_cairo import FigureCanvasCairo as FigureCanvas
        canvas = FigureCanvas(plt.gcf())
        canvas.print_pdf(output_path)
        print(f"PDF格式可视化统计图已保存到 {output_path}")
    except ImportError:
        print("未安装cairo后端，无法生成PDF格式。")





# 使用示例
if __name__ == "__main__":
    # --- 配置参数 ---
    CONFIG_FILE_PATH = '/root/InternVideo/InternVideo2/multi_modality/scripts/pretraining/clip/L14/config.py'
    TEXT_FEATURE_CACHE_PATH = 'text_feature_cache/classification_text_features.npy'
    
    # 定义你的分类标签列表，这必须与生成缓存文件时使用的列表完全一致
    # ALL_CAPTIONS = ['走路', '跑步', '吸烟', '喝水', '打电话'] 
    ALL_CAPTIONS = os.listdir('/root/tiny-Kinetics-400/val_256')
    # 一个用于测试的示例视频
    # SAMPLE_VIDEO_PATH = '/root/InternVideo/InternVideo2/multi_modality/test_video/smoking.mp4'

    # --- 步骤 1: 初始化模型和特征 (程序启动时执行一次) ---
    print("="*50)
    intern_model, model_config, saved_features = initialize_model(
        config_path=CONFIG_FILE_PATH,
        captions=ALL_CAPTIONS,
        cache_path=TEXT_FEATURE_CACHE_PATH
    )
    print("="*50)
    
    # CSV文件读取,标签到中文名称的映射
    # label_to_chinese_dict = {}
    # with open('/home/star/yyc/vllm/ser_insect_permi_update_update0709_update.csv', mode='r', newline='') as file:
    #     reader = csv.reader(file)
    #     next(reader)  # 跳过表头
    #     for row in reader:
    #         key = row[8]  # 英文标签
    #         value = row[1]  # 中文名
    #         label_to_chinese_dict[key] = value
    label_to_chinese_dict = {
        "phone_call": "打电话",
        "playing_guitar": "弹吉他",
        "playing_piano": "弹钢琴",
        "playing_violin": "拉小提琴",
        "playing_flute": "吹长笛",
        "playing_drum": "打鼓",
        "playing_saxophone": "吹萨克斯",
        "playing_trumpet": "吹小号",
        "playing_bass_guitar": "弹贝斯",
        "playing_harmonica": "吹口琴"
    }
    # 全英文标签，快速测试
    label_to_chinese_dict = {}
    label_dir = os.listdir('/root/tiny-Kinetics-400/val_256')
    for label in label_dir:
        label_to_chinese_dict[label] = label

    # 评估模型
    evaluate_model(
        test_dir="/root/tiny-Kinetics-400/val_256",  # 替换为实际的测试数据目录
        predict_fn=predict_video,     # 替换为实际的预测函数
        label_to_chinese_dict=label_to_chinese_dict,
        output_path="/root/InternVideo/InternVideo2/multi_modality/eval_output/internvideo_model_evaluation.xlsx",
        model=intern_model,
        config=model_config,
        text_features=saved_features
    )


    #     predicted_class, predicted_score = predict_video(
    #     video_path=SAMPLE_VIDEO_PATH,
    #     model=intern_model,
    #     config=model_config,
    #     text_features=saved_features
    # )