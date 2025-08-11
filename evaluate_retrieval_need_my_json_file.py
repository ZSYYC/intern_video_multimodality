import argparse
import os
import re
import cv2
import numpy as np
import torch
from loguru import logger
from tqdm import tqdm

# Assuming these files are in the same project structure
from demo_config import Config, eval_dict_leaf
from demo.utils import (
    _frame_from_video,
    setup_internvideo2,
    retrieve_text_with_saved_features,
    save_text_features,
)
from load_label_json import BehaviorClassifier

def parse_args():
    """Parses command-line arguments for the evaluation script."""
    parser = argparse.ArgumentParser(description="Evaluate video-text retrieval performance.")
    parser.add_argument(
        "--dataset_path",
        type=str,
        default='/root/tiny-Kinetics-400/val_256',
        help="Path to the dataset folder. Subfolders should be class names."
    )
    parser.add_argument(
        "--config",
        type=str,
        default='/root/InternVideo/InternVideo2/multi_modality/scripts/pretraining/clip/L14/config.py',
        help="Path to the model config file."
    )
    parser.add_argument(
        "--labels_json",
        type=str,
        default='labels_copy.json',
        help="Path to the JSON file containing label descriptions and hierarchy."
    )
    parser.add_argument(
        "--feature_cache_path",
        type=str,
        default='label_feature_cache/text_features.npy',
        help="Path to save or load pre-computed text features."
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=5,
        help="Top-k predictions to retrieve for evaluation. Must be >= 5 for R@5."
    )
    return parser.parse_args()

def extract_class_label(subcategory_name: str, description: str) -> str:
    """
    Extracts the clean class label from the model's output description.
    This function is based on the logic from the provided example.
    """
    match = re.search(r"\((.*?)\)", subcategory_name)
    if match:
        return match.group(1)
    else:
        logger.error(
            f"Could not extract class label via regex from subcategory_name: '{subcategory_name}'. "
            f"Problematic original description: '{description}'"
        )
        # Return a non-matching placeholder if extraction fails
        return "extraction_failed"

def evaluate(args, model, classifier, saved_text_features):
    """
    Main evaluation loop to compute R@1, R@3, R@5 metrics.
    """
    # Counters for metrics
    total_videos = 0
    r1_correct = 0
    r3_correct = 0
    r5_correct = 0

    logger.info(f"Starting evaluation on dataset: {args.dataset_path}")

    # The ground truth class names are the subfolder names
    class_folders = [d for d in os.listdir(args.dataset_path) if os.path.isdir(os.path.join(args.dataset_path, d))]

    for class_name in tqdm(class_folders, desc="Processing Classes"):
        ground_truth_label = class_name
        class_folder_path = os.path.join(args.dataset_path, class_name)
        
        video_files = [
            f for f in os.listdir(class_folder_path) 
            if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))
        ]

        for video_file in tqdm(video_files, desc=f"Videos in {class_name}", leave=False):
            video_path = os.path.join(class_folder_path, video_file)
            total_videos += 1

            try:
                # 1. Read video and extract frames
                video = cv2.VideoCapture(video_path)
                if not video.isOpened():
                    logger.error(f"Could not open video file: {video_path}")
                    continue
                frames = [x for x in _frame_from_video(video)]
                video.release()
                
                if not frames:
                    logger.warning(f"No frames extracted from video: {video_path}")
                    continue

                # 2. Perform retrieval using the model
                texts, _ = retrieve_text_with_saved_features(
                    frames, saved_text_features, model=model, topk=args.topk, config=config
                )

                # 3. Process predictions to get clean labels
                predicted_labels = []
                for t in texts:
                    hierarchy_info = classifier.get_hierarchy(t)
                    class_label = extract_class_label(hierarchy_info['subcategory_name'], t)
                    predicted_labels.append(class_label)
                
                # 4. Check for matches and update counters
                if ground_truth_label in predicted_labels[:1]:
                    r1_correct += 1
                
                if ground_truth_label in predicted_labels[:3]:
                    r3_correct += 1
                
                if ground_truth_label in predicted_labels[:5]:
                    r5_correct += 1

            except Exception as e:
                logger.error(f"Failed to process video {video_path}: {e}")

    # Final Calculation and Reporting
    if total_videos == 0:
        logger.error("No videos were found or processed. Aborting.")
        return

    r1 = (r1_correct / total_videos) * 100
    r3 = (r3_correct / total_videos) * 100
    r5 = (r5_correct / total_videos) * 100

    print("\n" + "="*30)
    print("      Evaluation Results")
    print("="*30)
    print(f"Total Videos Processed: {total_videos}")
    print(f"R@1: {r1:.2f}% ({r1_correct}/{total_videos})")
    print(f"R@3: {r3:.2f}% ({r3_correct}/{total_videos})")
    print(f"R@5: {r5:.2f}% ({r5_correct}/{total_videos})")
    print("="*30)


if __name__ == "__main__":
    args = parse_args()
    
    # Ensure topk is sufficient for evaluation
    if args.topk < 5:
        raise ValueError("`--topk` must be 5 or greater to calculate R@5.")

    # --- Model and Classifier Initialization ---
    logger.info("Setting up model and tokenizer...")
    config = Config.from_file(args.config)
    config = eval_dict_leaf(config)
    model, tokenizer = setup_internvideo2(config)

    logger.info(f"Initializing classifier from '{args.labels_json}'...")
    classifier = BehaviorClassifier(args.labels_json)
    all_labels_for_model = classifier.all_descriptions

    # --- Text Feature Caching ---
    logger.info(f"Loading/creating text feature cache at '{args.feature_cache_path}'...")
    if not os.path.exists(os.path.dirname(args.feature_cache_path)):
        os.makedirs(os.path.dirname(args.feature_cache_path))
        
    if not os.path.exists(args.feature_cache_path):
        logger.info("Cache not found. Saving text features...")
        save_text_features(all_labels_for_model, model, save_path=args.feature_cache_path)
    
    saved_text_features = np.load(args.feature_cache_path, allow_pickle=True).item()
    logger.info("Text features loaded.")

    # --- Run Evaluation ---
    evaluate(args, model, classifier, saved_text_features)

