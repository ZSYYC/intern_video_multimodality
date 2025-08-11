import os
import random
from typing import List
import torch
import cv2
from loguru import logger
import numpy as np
from tqdm import tqdm
import pandas as pd
from sklearn.metrics import average_precision_score

from demo.utils import (
    retrieve_text_with_saved_features,
    _frame_from_video,
    setup_internvideo2,
    save_text_features,
    get_text_feat_dict,
    frames2tensor
)

class InternVideoZeroShotClassifier:
    def __init__(self, config, captions, save_path='text_feature_cache/classification_text_features.npy', use_prompt=False, prompt_templates=None):
        """
        初始化 InternVideoZeroShotClassifier

        Args:
            config: 配置对象，从 `Config.from_file()` 获得
            captions: 类别名称（原始或处理后的），如 ['brush_hair', 'ride_bike', ...]
            save_path: 文本特征缓存路径
            use_prompt: 是否使用 prompt 模板
            prompt_templates: 模板列表，如 kinetics_templates_action_clip
        """
        self.config = config
        self.replace_ = True
        self.save_path = save_path
        self.use_prompt = use_prompt
        self.token_captions = self._build_text_captions(captions, prompt_templates)
        self.class_names = captions  # 原始类别名（如 "brush_hair"）
        logger.debug(self.token_captions)
        
        logger.info("Setting up InternVideo2 model...")
        self.model, self.tokenizer = setup_internvideo2(config)
        logger.info("Model loaded.")

        # 计算或加载文本特征
        # os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
        # if not os.path.exists(self.save_path):
        #     logger.info("Computing and saving text features...")
        #     save_text_features(self.token_captions, self.model, save_path=self.save_path)
        # else:
        #     logger.info("Loading cached text features...")
        # self.text_features = torch.load(self.save_path, map_location='cpu')

        
        self.model.to(torch.device('cuda'))
        
        # 计算文本特征
        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            text_feat_d = get_text_feat_dict(self.token_captions, self.model, {})
        
            # 构建保存数据结构
            self.text_features = {
                'texts': self.token_captions,
                'features': [text_feat_d[t].cpu() for t in self.token_captions]
            }

    def _build_text_captions(self, captions, templates):
        if not self.use_prompt:
            if self.replace_:
                return [cap.replace('_', ' ') for cap in captions]
            else:
                return captions
        assert templates is not None and isinstance(templates, list), "Prompt templates must be provided if use_prompt=True"
        if self.replace_:
            return [random.choice(templates).format(cap.replace('_', ' ')) for cap in captions]
        else:
            return [random.choice(templates).format(cap) for cap in captions]

    def classify_video(self, video_path, topk=5):
        """
        对单个视频进行零样本分类

        Args:
            video_path: 视频文件路径
            topk: 返回前 topk 个预测标签

        Returns:
            (topk_texts, probs): 返回预测文本标签及其概率（均为列表）
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")

        video = cv2.VideoCapture(video_path)
        if not video.isOpened():
            raise IOError(f"Failed to open video: {video_path}")

        frames = [x for x in _frame_from_video(video)]
        video.release()

        if not frames:
            raise ValueError(f"No frames extracted from video: {video_path}")

        texts, probs = retrieve_text_with_saved_features(
            frames,
            self.text_features,
            model=self.model,
            topk=topk,
            config=self.config
        )
        return texts, probs

    def classify_video_multilabel(self, 
                                video_path: str,
                                thresholds: List[float]):
        """
        对单个视频进行多标签分类。
        返回所有预测概率超过其对应阈值的标签。
        Args:
            video_path (str): 视频文件的路径。
            thresholds (list[float]): 每个类别对应的置信度阈值列表。
                                    其长度必须与总标签数相同。
        Returns:
            (list[str], list[float]): 返回通过阈值筛选的文本标签及其对应的概率。
        
        Raises:
            FileNotFoundError: 如果视频文件不存在。
            IOError: 如果视频文件无法打开。
            ValueError: 如果视频没有帧，或者阈值列表的长度与标签总数不匹配。
        """
        # --- 1. 检查输入与加载视频 (与您原代码类似) ---
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")
        # 检查阈值列表长度是否与文本标签总数匹配
        num_total_labels = len(self.text_features['texts'])
        if len(thresholds) != num_total_labels:
            raise ValueError(
                f"Length of thresholds ({len(thresholds)}) must match the number of "
                f"total text labels ({num_total_labels})."
            )
        video = cv2.VideoCapture(video_path)
        if not video.isOpened():
            raise IOError(f"Failed to open video: {video_path}")
        frames = [x for x in _frame_from_video(video)]
        video.release()
        if not frames:
            raise ValueError(f"No frames extracted from video: {video_path}")
        
        device = torch.device('cuda')
        saved_data = self.text_features
        config=self.config
        vlm = self.model
        vlm = vlm.to(device)
        
        # 处理视频帧
        fn = config.get('num_frames', 8)
        size_t = config.get('size_t', 224)
        frames_tensor = frames2tensor(frames, fnum=fn, target_size=(size_t, size_t), device=device)
        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            vid_feat = vlm.get_vid_feat(frames_tensor)
            texts = saved_data['texts']
            text_feats = [f.to(device) for f in saved_data['features']]
            text_feats_tensor = torch.cat(text_feats, 0)
            # **核心变化**: 调用新的 predict_multi_label 方法获取所有类的概率
            all_probs = vlm.predict_multi_label(vid_feat, text_feats_tensor) # shape: [1, num_labels]
        # --- 3. 按阈值过滤结果 (核心变化) ---
        all_probs = all_probs.squeeze(0).cpu() # 降维并移到CPU, shape: [num_labels]
        thresholds_tensor = torch.tensor(thresholds) # 将列表转为张量
        # 找到所有概率超过对应阈值的索引
        # `torch.nonzero` 返回满足条件的元素的索引
        if all(x == 0 for x in thresholds):
            # 如果所有阈值都是0，直接返回所有标签和对应的概率
            passed_indices = torch.arange(len(all_probs))
        else:
            passed_indices = torch.nonzero(all_probs >= thresholds_tensor, as_tuple=True)[0]
        # 根据索引提取标签和对应的概率
        ret_texts = [texts[i] for i in passed_indices]
        ret_probs = all_probs[passed_indices].float().numpy().tolist()
        return ret_texts, ret_probs

    def evaluate_directory(self, dataset_root, topk=(1, 3, 5)):
        """
        遍历整个数据集并评估 R@1, R@3, R@5

        Args:
            dataset_root: 数据集根目录，格式为 DATASET_ROOT/class_name/video_file
            topk: Tuple[int]，默认计算 R@1/3/5

        Returns:
            dict: {'r1': float, 'r3': float, 'r5': float}
        """
        from tqdm import tqdm

        r1_correct, r3_correct, r5_correct = 0, 0, 0
        total = 0

        for idx, class_name in enumerate(tqdm(self.class_names, desc="Evaluating Classes")):
            # logger.debug(class_name)
            # logger.debug(self.token_captions[idx])
            class_dir = os.path.join(dataset_root, class_name)
            if not os.path.isdir(class_dir):
                continue

            for file in os.listdir(class_dir):
                if not file.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                    continue
                video_path = os.path.join(class_dir, file)
                try:
                    texts, _ = self.classify_video(video_path, topk=max(topk))
                    total += 1
                    # logger.debug(texts[:1])
                    if self.token_captions[idx] in texts[:1]:
                        r1_correct += 1
                    if self.token_captions[idx] in texts[:3]:
                        r3_correct += 1
                    if self.token_captions[idx] in texts[:5]:
                        r5_correct += 1
                except Exception as e:
                    logger.warning(f"Failed to process {video_path}: {e}")

        results = {
            'total': total,
            'r1': r1_correct / total * 100 if total else 0,
            'r3': r3_correct / total * 100 if total else 0,
            'r5': r5_correct / total * 100 if total else 0
        }
        logger.info(f"Evaluation done. R@1: {results['r1']:.2f}%, R@3: {results['r3']:.2f}%, R@5: {results['r5']:.2f}%")
        return results

    def evaluate_directory_multilabel_micro(self, dataset_root: str, thresholds: List[float]):
        """
        遍历整个数据集并评估多标签分类性能。
        文件夹名称包含由下划线分隔的真实标签，例如 "running_jumping"。
        Args:
            dataset_root (str): 数据集根目录，格式为 DATASET_ROOT/class_names_separated_by_underscore/video_file。
            thresholds (list[float]): 每个类别对应的置信度阈值列表。
                                    该列表必须在调用此函数前设置好，通常作为 self 的一个属性。
        Returns:
            dict: 包含平均精确率、召回率和 F1 分数的字典。
        """
        global_tp, global_fp, global_fn = 0, 0, 0
        total_samples = 0

        # 使用 tqdm 创建进度条
        for idx, class_dir_name in enumerate(tqdm(self.class_names, desc="Evaluating Classes")):
            # --- 步骤 1: 解析真实标签 ---
            # 从文件夹名称 "running_jumping" 中提取出 {"running", "jumping"}
            ground_truth_labels = self.token_captions[idx].split('dasdas')
            ground_truth_labels = set(ground_truth_labels)
            # print(ground_truth_labels)
            class_dir_path = os.path.join(dataset_root, class_dir_name)
            if not os.path.isdir(class_dir_path):
                continue
            for file in os.listdir(class_dir_path):
                if not file.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                    continue
                video_path = os.path.join(class_dir_path, file)
                total_samples += 1
                
                try:
                    # --- 步骤 2: 获取模型预测 ---
                    # 使用新的多标签分类函数
                    predicted_labels, _ = self.classify_video_multilabel(video_path, thresholds=thresholds)
                    # print(dict(zip(predicted_labels, _)))
                    predicted_labels = set(predicted_labels)
                    # --- 步骤 3: 计算 TP, FP, FN ---
                    # 使用集合运算，代码非常简洁
                    tp = len(ground_truth_labels.intersection(predicted_labels))
                    fp = len(predicted_labels.difference(ground_truth_labels))
                    fn = len(ground_truth_labels.difference(predicted_labels))
                    global_tp += tp
                    global_fp += fp
                    global_fn += fn
                except Exception as e:
                    # logger.warning(f"Failed to process {video_path}: {e}")
                    logger.warning(f"警告：处理视频 {video_path} 失败: {e}")
        # --- 步骤 5: 计算整个数据集的平均指标 ---
        if total_samples == 0:
            logger.warning("警告: 在指定目录中没有找到可评估的视频。")
            return {'total_samples': 0, 'avg_precision': 0, 'avg_recall': 0, 'avg_f1_score': 0}
        micro_precision = global_tp / (global_tp + global_fp) if (global_tp + global_fp) > 0 else 0.0
        micro_recall = global_tp / (global_tp + global_fn) if (global_tp + global_fn) > 0 else 0.0
        micro_f1_score = 2 * (micro_precision * micro_recall) / (micro_precision + micro_recall) if (micro_precision + micro_recall) > 0 else 0.0
        
        results = {
            'total_samples': total_samples,
            'global_tp': global_tp,
            'global_fp': global_fp,
            'global_fn': global_fn,
            'micro_precision': micro_precision * 100,
            'micro_recall': micro_recall * 100,
            'micro_f1_score': micro_f1_score * 100,
        }
        logger.info(f"多标签评估 (Micro) 完成。样本总数: {total_samples}")
        logger.info(f"全局统计: TP={global_tp}, FP={global_fp}, FN={global_fn}")
        logger.info(f"Micro-Precision: {results['micro_precision']:.2f}%, Micro-Recall: {results['micro_recall']:.2f}%, Micro-F1-Score: {results['micro_f1_score']:.2f}%")
        
        return results
    
    def evaluate_directory_multilabel_update(self, dataset_root: str, thresholds: List[float], excel_path='classification_eval_results.xlsx'):
        """
        多标签分类评估：计算 per-class macro 平均和 micro 平均。
        会保存每个类别的 P、R、F1 到 Excel，并打印到控制台。

        Args:
            dataset_root (str): 数据集路径
            thresholds (list[float]): 每个类别的阈值
            excel_path (str): 保存 Excel 文件路径
        """
        # 初始化 per-class 统计
        per_class_tp = {cls: 0 for cls in self.token_captions}
        per_class_fp = {cls: 0 for cls in self.token_captions}
        per_class_fn = {cls: 0 for cls in self.token_captions}

        total_samples = 0

        for idx, class_dir_name in enumerate(tqdm(self.class_names, desc="Evaluating Classes")):
            class_dir_path = os.path.join(dataset_root, class_dir_name)
            if not os.path.isdir(class_dir_path):
                continue

            ground_truth_labels = self.token_captions[idx].split('dasdas')
            ground_truth_labels = set(ground_truth_labels)

            for file in os.listdir(class_dir_path):
                if not file.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                    continue

                video_path = os.path.join(class_dir_path, file)
                total_samples += 1

                predicted_labels, confidences = self.classify_video_multilabel(video_path, thresholds=thresholds)
                predicted_labels = set(predicted_labels)

                # 更新 per-class TP/FP/FN
                for cls in self.token_captions:
                    if cls in ground_truth_labels and cls in predicted_labels:
                        per_class_tp[cls] += 1
                    elif cls not in ground_truth_labels and cls in predicted_labels:
                        per_class_fp[cls] += 1
                    elif cls in ground_truth_labels and cls not in predicted_labels:
                        per_class_fn[cls] += 1

        if total_samples == 0:
            logger.warning("警告: 在指定目录中没有找到可评估的视频。")
            return {
                'total_samples': 0,
                'macro_precision': 0,
                'macro_recall': 0,
                'macro_f1': 0,
                'micro_precision': 0,
                'micro_recall': 0,
                'micro_f1': 0
            }

        # 计算 per-class 指标
        per_class_metrics = []
        for cls in self.token_captions:
            tp, fp, fn = per_class_tp[cls], per_class_fp[cls], per_class_fn[cls]
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            per_class_metrics.append({
                'Class': cls,
                'Precision': precision * 100,
                'Recall': recall * 100,
                'F1-score': f1 * 100
            })

        # Macro 平均（per-class）
        macro_precision = np.mean([m['Precision'] for m in per_class_metrics])
        macro_recall = np.mean([m['Recall'] for m in per_class_metrics])
        macro_f1 = np.mean([m['F1-score'] for m in per_class_metrics])

        # Micro 平均（整体）
        total_tp = sum(per_class_tp.values())
        total_fp = sum(per_class_fp.values())
        total_fn = sum(per_class_fn.values())
        micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
        micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
        micro_f1 = 2 * micro_precision * micro_recall / (micro_precision + micro_recall) if (micro_precision + micro_recall) > 0 else 0.0

        # 打印每个类别
        logger.info("Per-class metrics:")
        for m in per_class_metrics:
            logger.info(f"{m['Class']:<20} P: {m['Precision']:.2f}%  R: {m['Recall']:.2f}%  F1: {m['F1-score']:.2f}%")

        # 保存到 Excel
        df = pd.DataFrame(per_class_metrics)
        df.loc[len(df)] = ['MACRO_AVG', macro_precision, macro_recall, macro_f1]
        df.loc[len(df)] = ['MICRO_AVG', micro_precision * 100, micro_recall * 100, micro_f1 * 100]
        df.to_excel(excel_path, index=False)
        logger.info(f"已将详细 per-class 指标保存到 {excel_path}")

        # 返回汇总
        results = {
            'total_samples': total_samples,
            'macro_precision': macro_precision,
            'macro_recall': macro_recall,
            'macro_f1': macro_f1,
            'micro_precision': micro_precision * 100,
            'micro_recall': micro_recall * 100,
            'micro_f1': micro_f1 * 100
        }

        logger.info(f"Macro Avg →  P: {macro_precision:.2f}%, R: {macro_recall:.2f}%, F1: {macro_f1:.2f}%")
        logger.info(f"Micro Avg →  P: {micro_precision*100:.2f}%, R: {micro_recall*100:.2f}%, F1: {micro_f1*100:.2f}%")

        return results
    
    def find_optimal_thresholds(self, dataset_root: str, excel_path='classification_eval_results_after_optimal.xlsx'):
        """
        搜索每个类别的最佳置信度阈值（基于最大 F1 分数）。
        步长 5，从 0~100 搜索。
        
        Args:
            dataset_root (str): 数据集根目录
            excel_path (str): 保存最终优化指标的 Excel 路径
            
        Returns:
            (list[float], dict): 最佳 thresholds 列表（百分比制），优化后的评估结果
        """
        # 存储每个类别的 (y_true, y_score)
        class_scores = {cls: [] for cls in self.token_captions}
        class_labels = {cls: [] for cls in self.token_captions}

        logger.info("Step 1: 收集所有预测结果（threshold=0）...")
        for idx, class_dir_name in enumerate(tqdm(self.class_names, desc="Collecting predictions")):
            class_dir_path = os.path.join(dataset_root, class_dir_name)
            if not os.path.isdir(class_dir_path):
                continue

            ground_truth_labels = set(self.token_captions[idx].split('dasdas'))

            for file in os.listdir(class_dir_path):
                if not file.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                    continue

                video_path = os.path.join(class_dir_path, file)
                # 获取全量预测（threshold=0 → 保留所有类别的置信度）
                predicted_labels, confidences = self.classify_video_multilabel(video_path, thresholds=[0]*len(self.token_captions))

                # 记录每个类别的真实标签和置信度
                for cls, score in zip(self.token_captions, confidences):
                    class_labels[cls].append(1 if cls in ground_truth_labels else 0)
                    class_scores[cls].append(score)  

        logger.info("Step 2: 搜索最佳阈值...")
        best_thresholds = []
        for cls in self.token_captions:
            y_true = np.array(class_labels[cls])
            y_score = np.array(class_scores[cls])

            best_thr = 0
            best_f1 = -1

            for thr in range(0, 101, 5):  # 0~100 步长 5
                y_pred = (y_score >= thr).astype(int)
                tp = np.sum((y_true == 1) & (y_pred == 1))
                fp = np.sum((y_true == 0) & (y_pred == 1))
                fn = np.sum((y_true == 1) & (y_pred == 0))
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

                if f1 > best_f1:
                    best_f1 = f1
                    best_thr = thr

            best_thresholds.append(best_thr)  # 存储为 0~100 区间
            logger.info(f"Class '{cls}': Best Thr={best_thr}%, F1={best_f1*100:.2f}%")

        logger.info(f"Step 3: 使用最佳阈值重新评估...")
        results = self.evaluate_directory_multilabel_update(dataset_root, thresholds=best_thresholds, excel_path=excel_path)

        return best_thresholds, results 

    def find_optimal_thresholds_v2(self, dataset_root: str, excel_path='classification_eval_results_after_optimal_v2.xlsx'):
        """
        搜索每个类别的最佳置信度阈值（基于最大 F1 分数），并计算 mAP。
        步长 1，从 0~100 搜索。
        
        Args:
            dataset_root (str): 数据集根目录
            excel_path (str): 保存最终优化指标的 Excel 路径
            
        Returns:
            (list[float], dict): 最佳 thresholds 列表（百分比制），优化后的评估结果
        """
        # 存储每个类别的 (y_true, y_score)
        class_scores = {cls: [] for cls in self.token_captions}
        class_labels = {cls: [] for cls in self.token_captions}

        logger.info("Step 1: 收集所有预测结果（threshold=0）...")
        for idx, class_dir_name in enumerate(tqdm(self.class_names, desc="Collecting predictions")):
            class_dir_path = os.path.join(dataset_root, class_dir_name)
            if not os.path.isdir(class_dir_path):
                continue

            ground_truth_labels = set(self.token_captions[idx].split('dasdas'))

            for file in os.listdir(class_dir_path):
                if not file.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                    continue

                video_path = os.path.join(class_dir_path, file)
                # 获取全量预测（threshold=0 → 保留所有类别的置信度）
                predicted_labels, confidences = self.classify_video_multilabel(
                    video_path, thresholds=[0]*len(self.token_captions)
                )

                # 记录每个类别的真实标签和置信度
                for cls, score in zip(self.token_captions, confidences):
                    class_labels[cls].append(1 if cls in ground_truth_labels else 0)
                    class_scores[cls].append(score)  

        logger.info("Step 2: 搜索最佳阈值...")
        best_thresholds = []
        per_class_results = []  # 新增：用于保存每类的F1和AP

        for cls in self.token_captions:
            y_true = np.array(class_labels[cls])
            y_score = np.array(class_scores[cls])

            # --- 新增：计算该类别的 AP ---
            ap = average_precision_score(y_true, y_score / 100) if np.any(y_true) else 0.0

            best_thr = 0
            best_f1 = -1

            for thr in range(0, 101, 1):  # 0~100 步长 1
                y_pred = (y_score >= thr).astype(int)
                tp = np.sum((y_true == 1) & (y_pred == 1))
                fp = np.sum((y_true == 0) & (y_pred == 1))
                fn = np.sum((y_true == 1) & (y_pred == 0))
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

                if f1 > best_f1:
                    best_f1 = f1
                    best_thr = thr

            best_thresholds.append(best_thr)  # 存储为 0~100 区间
            logger.info(f"Class '{cls}': Best Thr={best_thr}%, F1={best_f1*100:.2f}%, AP={ap*100:.2f}%")

            # 新增：保存该类别的指标
            per_class_results.append({
                "Class": cls,
                "Best_Threshold(%)": best_thr,
                "Best_F1(%)": best_f1 * 100,
                "AP(%)": ap * 100
            })

        # --- 新增：计算 mAP ---
        mAP = np.mean([r["AP(%)"] for r in per_class_results])
        logger.info(f"Step 2.5: mAP = {mAP:.2f}%")

        # --- 新增：将每类结果保存到 Excel ---
        df_results = pd.DataFrame(per_class_results)
        df_results.loc[len(df_results)] = {
            "Class": "mAP",
            "Best_Threshold(%)": "-",
            "Best_F1(%)": "-",
            "AP(%)": mAP
        }
        df_results.to_excel(excel_path, index=False)
        logger.info(f"已将 per-class F1 & AP 以及 mAP 保存到 {excel_path}")

        logger.info(f"Step 3: 使用最佳阈值重新评估...")
        results = self.evaluate_directory_multilabel_update(
            dataset_root, thresholds=best_thresholds, excel_path=excel_path
        )

        # 新增：把 mAP 也放进返回结果
        results["mAP"] = mAP

        return best_thresholds, results