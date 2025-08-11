import numpy as np
import os
import io
import cv2
import re
import argparse
from tqdm import tqdm
from loguru import logger

import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Assuming these files are in the same directory or accessible in the Python path
from demo_config import Config, eval_dict_leaf
from demo.utils import (retrieve_text_with_saved_features,
                        _frame_from_video,
                        setup_internvideo2,
                        save_text_features)
from load_label_json import BehaviorClassifier
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.font_manager as fm

## 需要先用debug_clips.py脚本生成测试数据集,然后测试一遍可靠性！！！



# --- 1. SCRIPT SETUP: ARGUMENT PARSING ---
def get_args():
    """Parses command-line arguments for the evaluation script."""
    parser = argparse.ArgumentParser(description="Evaluate the InternVideo2 model on a video classification dataset.")
    
    parser.add_argument(
        "--dataset_dir", 
        type=str, 
        default="/root/InternVideo/InternVideo2/multi_modality/debug_clips",
        help="Path to the root directory of the evaluation dataset. Subdirectories should be class names."
    )
    parser.add_argument(
        "--config_file", 
        type=str, 
        default="demo/internvideo2_stage2_config.py",
        help="Path to the model configuration file."
    )
    parser.add_argument(
        "--labels_json", 
        type=str, 
        default="labels_copy.json",
        help="Path to the JSON file containing label descriptions and hierarchy."
    )
    parser.add_argument(
        "--feature_cache_path", 
        type=str, 
        default="label_feature_cache/text_features.npy",
        help="Path to save or load pre-computed text features."
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=1,
        help="The 'k' in top-k accuracy. For standard accuracy, this should be 1."
    )
    parser.add_argument(
        "--output_excel", 
        type=str, 
        default="classification_report.xlsx",
        help="Path to save the classification report as an Excel file."
    )
    parser.add_argument(
        "--output_image", 
        type=str, 
        default="confusion_matrix.png",
        help="Path to save the confusion matrix as a PNG image."
    )
    parser.add_argument(
        "--font_path",
        type=str,
        # Common paths for default fonts. Can be overridden by user.
        # For Windows: 'C:/Windows/Fonts/simhei.ttf' or 'msyh.ttc' (Microsoft YaHei)
        # For MacOS: '/System/Library/Fonts/STHeiti.ttf'
        # For Linux (install wqy-zenhei): '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc'
        default='/root/InternVideo/InternVideo2/multi_modality/simhei.ttf',
        help="Path to a .ttf or .ttc font file that supports Chinese characters for the plot."
    )
    
    return parser.parse_args()

def save_classification_report(y_true, y_pred, labels, output_path):
    """
    Calculates the classification report, saves it to an Excel file,
    and prints the average scores to the console.
    """
    logger.info(f"Saving classification report to {output_path}...")
    
    # Generate the report as a dictionary
    report_dict = classification_report(
        y_true, y_pred, labels=labels, zero_division=0, output_dict=True
    )
    
    # Print average metrics to the console
    print("\n" + "="*50)
    print("Average Performance Metrics:")
    if 'accuracy' in report_dict:
        print(f"  - Overall Accuracy: {report_dict['accuracy']:.4f}")
    if 'macro avg' in report_dict:
        macro_avg = report_dict['macro avg']
        print(f"  - Macro Avg Precision: {macro_avg['precision']:.4f}")
        print(f"  - Macro Avg Recall:    {macro_avg['recall']:.4f}")
        print(f"  - Macro Avg F1-Score:  {macro_avg['f1-score']:.4f}")
    if 'weighted avg' in report_dict:
        weighted_avg = report_dict['weighted avg']
        print(f"  - Weighted Avg Precision: {weighted_avg['precision']:.4f}")
        print(f"  - Weighted Avg Recall:    {weighted_avg['recall']:.4f}")
        print(f"  - Weighted Avg F1-Score:  {weighted_avg['f1-score']:.4f}")
    print("="*50 + "\n")
    # Convert dictionary to a pandas DataFrame and save to Excel
    df_report = pd.DataFrame(report_dict).transpose()
    df_report.to_excel(output_path)
    logger.info("Report saved successfully.")

def save_confusion_matrix_plot(y_true, y_pred, labels, output_path, font_path=None):
    """
    Generates and saves a confusion matrix plot as an image file,
    with dynamic sizing and support for Chinese fonts.
    """
    logger.info(f"Generating confusion matrix plot and saving to {output_path}...")
    
    # Set up Chinese font properties
    font_prop = None
    if font_path and os.path.exists(font_path):
        font_prop = fm.FontProperties(fname=font_path)
        logger.info(f"Using font: {font_path}")
    elif font_path:
        logger.warning(f"Font path provided but not found: {font_path}. Plot may not render CJK characters correctly.")
    else:
        logger.warning("No font path provided. Plot may not render CJK characters correctly.")
    num_classes = len(labels)
    
    # Dynamically adjust figure size and font size based on the number of classes
    # Ensure a minimum size for readability
    fig_width = max(10, int(num_classes * 0.8))
    fig_height = max(8, int(num_classes * 0.6))
    annot_kws_size = max(8, 14 - int(num_classes * 0.15))
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels, ax=ax,
                annot_kws={"size": annot_kws_size})
    # Set labels and title using the specified font
    ax.set_title("Confusion Matrix", fontproperties=font_prop, fontsize=20)
    ax.set_xlabel("Predicted Labels", fontproperties=font_prop, fontsize=16)
    ax.set_ylabel("True Labels", fontproperties=font_prop, fontsize=16)
    
    # Set tick labels with the specified font and rotate for readability
    plt.setp(ax.get_xticklabels(), fontproperties=font_prop, rotation=45, ha="right", rotation_mode="anchor")
    plt.setp(ax.get_yticklabels(), fontproperties=font_prop)
    
    # Adjust layout to prevent labels from being cut off
    plt.tight_layout()
    
    plt.savefig(output_path, dpi=300)
    plt.close(fig) # Close the figure to free memory
    logger.info("Confusion matrix plot saved successfully.")

def main(args):
    """Main function to run the evaluation."""

    # --- 2. INITIALIZATION: MODEL, CLASSIFIER, AND TEXT FEATURES ---
    logger.info("Initializing model and classifier...")
    
    # Load model configuration
    config = Config.from_file(args.config_file)
    config = eval_dict_leaf(config)
    
    # Setup model and tokenizer
    intern_model, tokenizer = setup_internvideo2(config)
    
    # Initialize the label classifier
    classifier = BehaviorClassifier(args.labels_json)
    all_labels_for_model = classifier.all_descriptions
    
    # Ensure cache directory exists
    cache_dir = os.path.dirname(args.feature_cache_path)
    if not os.path.exists(cache_dir):
        os.makedirs(cache_dir)
        logger.info(f"Created cache directory: {cache_dir}")

    # Pre-compute or load text features for all labels
    if not os.path.exists(args.feature_cache_path):
        logger.info("Text features cache not found. Computing and saving features...")
        save_text_features(all_labels_for_model, intern_model, save_path=args.feature_cache_path)
        logger.info(f"Text features saved to {args.feature_cache_path}")
    else:
        logger.info(f"Loading pre-computed text features from {args.feature_cache_path}")
        
    saved_text_features = np.load(args.feature_cache_path, allow_pickle=True).item()
    
    # --- 3. DATASET PREPARATION: FINDING ALL VIDEOS ---
    logger.info(f"Scanning dataset directory: {args.dataset_dir}")
    all_videos = []
    ground_truth_labels = []
    class_names = sorted([d for d in os.listdir(args.dataset_dir) if os.path.isdir(os.path.join(args.dataset_dir, d))])
    
    if not class_names:
        logger.error(f"No subdirectories found in {args.dataset_dir}. Please check the dataset structure.")
        return

    logger.info(f"Found {len(class_names)} classes: {class_names}")

    for class_name in class_names:
        class_dir = os.path.join(args.dataset_dir, class_name)
        for video_file in os.listdir(class_dir):
            if video_file.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                all_videos.append(os.path.join(class_dir, video_file))
                ground_truth_labels.append(class_name)

    logger.info(f"Found a total of {len(all_videos)} videos to evaluate.")

    # --- 4. EVALUATION LOOP ---
    predicted_labels = []
    
    for i, video_path in enumerate(tqdm(all_videos, desc="Evaluating Videos")):
        ground_truth = ground_truth_labels[i]
        
        try:
            # Load video and extract frames
            video = cv2.VideoCapture(video_path)
            if not video.isOpened():
                logger.warning(f"Could not open video file: {video_path}. Skipping.")
                predicted_labels.append("<video_open_error>") # Placeholder for failed videos
                continue
            
            frames = [x for x in _frame_from_video(video)]
            video.release()

            if not frames:
                logger.warning(f"Could not extract frames from: {video_path}. Skipping.")
                predicted_labels.append("<frame_extraction_error>")
                continue

            # Perform inference to get top-k text predictions
            texts, probs = retrieve_text_with_saved_features(
                frames, saved_text_features, model=intern_model, topk=args.topk, config=config
            )

            if not texts:
                logger.warning(f"Model returned no prediction for {video_path}. Skipping.")
                predicted_labels.append("<no_prediction>")
                continue
            
            # Get the top-1 prediction text
            top1_text_prediction = texts[0]
            
            # Extract the clean class label from the descriptive text
            hierarchy_info = classifier.get_hierarchy(top1_text_prediction)
            match = re.search(r"\((.*?)\)", hierarchy_info['subcategory_name'])
            
            if match:
                predicted_class = match.group(1)
            else:
                logger.error(f"Regex failed to find class in subcategory: \"{hierarchy_info['subcategory_name']}\" for text \"{top1_text_prediction}\"")
                predicted_class = "<regex_error>"
            
            predicted_labels.append(predicted_class)

        except Exception as e:
            logger.error(f"An unexpected error occurred while processing {video_path}: {e}")
            predicted_labels.append("<processing_error>")
            
    # --- 5. COMPUTE AND DISPLAY METRICS (REPLACE THIS ENTIRE SECTION) ---
    logger.info("Evaluation complete. Calculating metrics...")

    # Filter out any samples that had processing errors
    valid_indices = [
        i for i, label in enumerate(predicted_labels) 
        if label not in ["<video_open_error>", "<frame_extraction_error>", "<no_prediction>", "<regex_error>", "<processing_error>"]
    ]

    if not valid_indices:
        logger.error("No videos were successfully processed. Cannot compute metrics.")
        return

    valid_predictions = [predicted_labels[i] for i in valid_indices]
    valid_ground_truths = [ground_truth_labels[i] for i in valid_indices]

    # Define the full set of labels for consistent ordering in reports/plots
    report_labels = sorted(list(set(valid_ground_truths) | set(valid_predictions)))

    print(f"\nEvaluation Summary: {len(valid_predictions)} out of {len(all_videos)} videos were evaluated successfully.")

    # Generate and save the classification report to Excel
    if args.output_excel:
        save_classification_report(valid_ground_truths, valid_predictions, report_labels, args.output_excel)

    # Generate and save the confusion matrix plot
    if args.output_image:
        save_confusion_matrix_plot(valid_ground_truths, valid_predictions, report_labels, args.output_image, args.font_path)




if __name__ == "__main__":
    args = get_args()
    main(args)
