#!/usr/bin/env python3
"""
Model Testing Script
Tests the trained violence detection model and generates evaluation metrics
Based on the notebook workflow
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Configuration
CLASSES_LIST = ["NonViolence", "Violence"]

def load_trained_model(model_path="models/MobBiLSTM_model.keras"):
    """
    Load the trained model
    
    Args:
        model_path (str): Path to the trained model
        
    Returns:
        model: Loaded Keras model
    """
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        print("Please run 2_train_model.py first to train the model.")
        return None
    
    print(f"📁 Loading model from {model_path}...")
    model = load_model(model_path)
    print("✅ Model loaded successfully!")
    return model

def load_test_data(data_dir="data/processed"):
    """
    Load test data by splitting the dataset the same way as training
    
    Args:
        data_dir (str): Directory containing the dataset files
        
    Returns:
        tuple: (features_test, labels_test, video_files_paths_test)
    """
    print("📁 Loading test data...")
    
    features_path = os.path.join(data_dir, "features.npy")
    labels_path = os.path.join(data_dir, "labels.npy")
    video_paths_path = os.path.join(data_dir, "video_files_paths.npy")
    
    if not all(os.path.exists(p) for p in [features_path, labels_path, video_paths_path]):
        print("❌ Dataset files not found! Please run 1_create_dataset.py first.")
        return None, None, None
    
    # Load full dataset
    features = np.load(features_path)
    labels = np.load(labels_path)
    video_files_paths = np.load(video_paths_path)
    
    print(f"📊 Full dataset loaded:")
    print(f"   Features shape: {features.shape}")
    print(f"   Labels shape: {labels.shape}")
    print(f"   Video files: {len(video_files_paths)}")
    
    # Split data the SAME way as training (same random_state=42)
    from sklearn.model_selection import train_test_split
    from tensorflow.keras.utils import to_categorical
    
    print("🔄 Splitting data (same as training)...")
    one_hot_labels = to_categorical(labels)
    features_train, features_test, labels_train, labels_test = train_test_split(
        features, one_hot_labels, test_size=0.1, shuffle=True, random_state=42
    )
    
    # Also split video paths
    video_files_paths_train, video_files_paths_test = train_test_split(
        video_files_paths, test_size=0.1, shuffle=True, random_state=42
    )
    
    print(f"✅ Test data split:")
    print(f"   Test features: {features_test.shape}")
    print(f"   Test labels: {labels_test.shape}")
    print(f"   Test video files: {len(video_files_paths_test)}")
    
    return features_test, labels_test, video_files_paths_test

def evaluate_model(model, features, labels):
    """
    Evaluate the model on the dataset
    
    Args:
        model: Trained Keras model
        features: Input features
        labels: True labels (one-hot encoded)
        
    Returns:
        dict: Evaluation results
    """
    print("🔍 Evaluating model...")
    
    # Generate predictions
    print("   Generating predictions...")
    predictions = model.predict(features, verbose=1)
    
    # Convert to class predictions
    predicted_classes = np.argmax(predictions, axis=1)
    true_classes = np.argmax(labels, axis=1)  # Convert one-hot to class indices
    
    # Calculate accuracy
    accuracy = accuracy_score(true_classes, predicted_classes)
    
    print(f"✅ Model Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    return {
        'accuracy': accuracy,
        'predictions': predictions,
        'predicted_classes': predicted_classes,
        'true_classes': true_classes
    }

def plot_confusion_matrix(true_classes, predicted_classes, save_path="results/confusion_matrix.png"):
    """
    Plot confusion matrix
    
    Args:
        true_classes: True class labels
        predicted_classes: Predicted class labels
        save_path: Path to save the plot
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Compute confusion matrix
    cm = confusion_matrix(true_classes, predicted_classes)
    
    # Plot
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='g', cmap="Blues", cbar=False)
    
    plt.xlabel('Predicted Labels', fontsize=12)
    plt.ylabel('True Labels', fontsize=12)
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
    
    # Customize tick labels
    plt.xticks([0.5, 1.5], CLASSES_LIST, fontsize=10)
    plt.yticks([0.5, 1.5], CLASSES_LIST, fontsize=10, rotation=0)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"📊 Confusion matrix saved to {save_path}")

def generate_classification_report(true_classes, predicted_classes, save_path="results/classification_report.txt"):
    """
    Generate and save classification report
    
    Args:
        true_classes: True class labels
        predicted_classes: Predicted class labels
        save_path: Path to save the report
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Generate classification report
    report = classification_report(true_classes, predicted_classes, target_names=CLASSES_LIST)
    
    # Save report
    with open(save_path, 'w') as f:
        f.write("="*60 + "\n")
        f.write("📊 CLASSIFICATION REPORT\n")
        f.write("="*60 + "\n")
        f.write(report)
        f.write("\n" + "="*60 + "\n")
    
    print(f"📋 Classification report saved to {save_path}")
    
    # Print report
    print("\n" + "="*60)
    print("📊 CLASSIFICATION REPORT")
    print("="*60)
    print(report)

def test_single_video(model, video_path, frame_size=(64, 64), frames_per_clip=16):
    """
    Test the model on a single video file
    
    Args:
        model: Trained Keras model
        video_path: Path to video file
        frame_size: Size to resize frames
        frames_per_clip: Number of frames to extract
        
    Returns:
        dict: Prediction results
    """
    import cv2
    
    print(f"🎬 Testing video: {video_path}")
    
    # Load video
    cap = cv2.VideoCapture(video_path)
    frames = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, frame_size)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()
    
    # Pad or truncate frames
    if len(frames) < frames_per_clip:
        if len(frames) > 0:
            frames.extend([frames[-1]] * (frames_per_clip - len(frames)))
        else:
            # If no frames were read, create dummy frames
            frames = [np.zeros((frame_size[0], frame_size[1], 3), dtype=np.uint8)] * frames_per_clip
    else:
        frames = frames[:frames_per_clip]
    
    # Normalize
    frames = np.array(frames) / 255.0
    frames = np.expand_dims(frames, axis=0)
    
    # Predict
    prediction = model.predict(frames, verbose=0)[0]
    predicted_class = np.argmax(prediction)
    confidence = prediction[predicted_class]
    
    result = {
        'video_path': video_path,
        'predicted_class': CLASSES_LIST[predicted_class],
        'confidence': confidence,
        'probabilities': prediction
    }
    
    print(f"   Prediction: {result['predicted_class']} (confidence: {confidence:.4f})")
    
    return result

def main():
    """Main function to test the model"""
    print("="*60)
    print("🧪 VIOLENCE DETECTION - MODEL TESTING")
    print("="*60)
    
    # Load model
    model = load_trained_model()
    if model is None:
        return
    
    # Load test data
    features_test, labels_test, video_files_paths_test = load_test_data()
    if features_test is None:
        return
    
    # Evaluate model
    results = evaluate_model(model, features_test, labels_test)
    
    # Plot confusion matrix
    plot_confusion_matrix(results['true_classes'], results['predicted_classes'])
    
    # Generate classification report
    generate_classification_report(results['true_classes'], results['predicted_classes'])
    
    # Test on a few sample videos
    print("\n🎬 Testing on sample videos...")
    sample_indices = np.random.choice(len(video_files_paths_test), min(5, len(video_files_paths_test)), replace=False)
    
    for idx in sample_indices:
        video_path = video_files_paths_test[idx]
        true_label = CLASSES_LIST[results['true_classes'][idx]]
        
        result = test_single_video(model, video_path)
        print(f"   True: {true_label}, Predicted: {result['predicted_class']}")
    
    print("\n✅ Testing completed!")

if __name__ == "__main__":
    main()
