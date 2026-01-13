#!/usr/bin/env python3
"""
Utility Functions
Common utility functions for the violence detection project
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score

# Configuration
CLASSES_LIST = ["NonViolence", "Violence"]

def create_directory_structure():
    """Create the required directory structure"""
    directories = [
        "data/raw/NonViolence",
        "data/raw/Violence", 
        "data/processed",
        "models",
        "results"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"📁 Created directory: {directory}")

def check_video_file(video_path):
    """
    Check if a video file is valid and can be processed
    
    Args:
        video_path (str): Path to video file
        
    Returns:
        bool: True if video is valid, False otherwise
    """
    if not os.path.exists(video_path):
        print(f"❌ Video file not found: {video_path}")
        return False
    
    # Try to open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Cannot open video file: {video_path}")
        return False
    
    # Check if video has frames
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count == 0:
        print(f"❌ Video has no frames: {video_path}")
        cap.release()
        return False
    
    cap.release()
    print(f"✅ Video is valid: {video_path} ({frame_count} frames)")
    return True

def plot_roc_curve(y_true, y_scores, save_path="results/roc_curve.png"):
    """
    Plot ROC curve
    
    Args:
        y_true: True binary labels
        y_scores: Target scores (probability of positive class)
        save_path: Path to save the plot
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Calculate ROC curve
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    
    # Plot
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"📊 ROC curve saved to {save_path}")
    return roc_auc

def plot_precision_recall_curve(y_true, y_scores, save_path="results/precision_recall_curve.png"):
    """
    Plot Precision-Recall curve
    
    Args:
        y_true: True binary labels
        y_scores: Target scores (probability of positive class)
        save_path: Path to save the plot
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Calculate Precision-Recall curve
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    avg_precision = average_precision_score(y_true, y_scores)
    
    # Plot
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='darkorange', lw=2, label=f'PR curve (AP = {avg_precision:.2f})')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"📊 Precision-Recall curve saved to {save_path}")
    return avg_precision

def plot_training_metrics(history, save_path="results/training_metrics.png"):
    """
    Plot training metrics (accuracy and loss)
    
    Args:
        history: Training history object
        save_path: Path to save the plot
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot accuracy
    ax1.plot(history.history['accuracy'], label='Training Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)
    
    # Plot loss
    ax2.plot(history.history['loss'], label='Training Loss')
    ax2.plot(history.history['val_loss'], label='Validation Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"📈 Training metrics plot saved to {save_path}")

def save_results_to_file(results, save_path="results/evaluation_results.txt"):
    """
    Save evaluation results to a text file
    
    Args:
        results (dict): Evaluation results
        save_path (str): Path to save the file
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    with open(save_path, 'w') as f:
        f.write("="*60 + "\n")
        f.write("📊 VIOLENCE DETECTION - EVALUATION RESULTS\n")
        f.write("="*60 + "\n\n")
        
        f.write(f"Accuracy: {results.get('accuracy', 'N/A'):.4f}\n")
        f.write(f"Test Loss: {results.get('test_loss', 'N/A'):.4f}\n\n")
        
        if 'classification_report' in results:
            f.write("Classification Report:\n")
            f.write("-" * 40 + "\n")
            f.write(results['classification_report'])
            f.write("\n")
        
        if 'confusion_matrix' in results:
            f.write("\nConfusion Matrix:\n")
            f.write("-" * 40 + "\n")
            f.write(str(results['confusion_matrix']))
            f.write("\n")
    
    print(f"📋 Results saved to {save_path}")

def get_dataset_info(data_dir="data/processed"):
    """
    Get information about the dataset
    
    Args:
        data_dir (str): Directory containing dataset files
        
    Returns:
        dict: Dataset information
    """
    info = {}
    
    # Check if files exist
    features_path = os.path.join(data_dir, "features.npy")
    labels_path = os.path.join(data_dir, "labels.npy")
    video_paths_path = os.path.join(data_dir, "video_files_paths.npy")
    
    if not all(os.path.exists(p) for p in [features_path, labels_path, video_paths_path]):
        print("❌ Dataset files not found!")
        return None
    
    # Load data
    features = np.load(features_path)
    labels = np.load(labels_path)
    video_files_paths = np.load(video_paths_path)
    
    # Calculate statistics
    info['total_samples'] = len(features)
    info['features_shape'] = features.shape
    info['labels_shape'] = labels.shape
    info['video_files_count'] = len(video_files_paths)
    
    # Count samples per class
    unique, counts = np.unique(labels, return_counts=True)
    info['class_distribution'] = dict(zip([CLASSES_LIST[i] for i in unique], counts))
    
    return info

def print_dataset_info(data_dir="data/processed"):
    """
    Print dataset information
    
    Args:
        data_dir (str): Directory containing dataset files
    """
    info = get_dataset_info(data_dir)
    if info is None:
        return
    
    print("\n" + "="*60)
    print("📊 DATASET INFORMATION")
    print("="*60)
    print(f"Total samples: {info['total_samples']}")
    print(f"Features shape: {info['features_shape']}")
    print(f"Labels shape: {info['labels_shape']}")
    print(f"Video files: {info['video_files_count']}")
    print("\nClass distribution:")
    for class_name, count in info['class_distribution'].items():
        print(f"  {class_name}: {count} samples")
    print("="*60)
