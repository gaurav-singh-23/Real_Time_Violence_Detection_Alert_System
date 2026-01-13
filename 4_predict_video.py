#!/usr/bin/env python3
"""
Video Prediction Script
Use the trained violence detection model to predict violence in a video file
"""

import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import argparse

# Configuration
FRAME_SIZE = (64, 64)
FRAMES_PER_CLIP = 16
CLASSES = ["NonViolence", "Violence"]

def preprocess_video(video_path):
    """
    Preprocess a video file for prediction
    
    Args:
        video_path (str): Path to the video file
        
    Returns:
        np.array: Preprocessed video data ready for prediction
    """
    print(f"📹 Processing video: {video_path}")
    
    # Check if video file exists
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")
    
    # Open video file
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")
    
    frames = []
    frame_count = 0
    
    # Read frames
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Resize frame
        frame = cv2.resize(frame, FRAME_SIZE)
        
        # Convert BGR to RGB (OpenCV uses BGR by default)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        frames.append(frame)
        frame_count += 1
    
    cap.release()
    
    print(f"   Read {frame_count} frames from video")
    
    # Handle frame count
    if len(frames) < FRAMES_PER_CLIP:
        # Pad with last frame if video is too short
        if len(frames) > 0:
            last_frame = frames[-1]
            frames.extend([last_frame] * (FRAMES_PER_CLIP - len(frames)))
        else:
            # If no frames were read, create dummy frames
            frames = [np.zeros((FRAME_SIZE[0], FRAME_SIZE[1], 3), dtype=np.uint8)] * FRAMES_PER_CLIP
        print(f"   Padded video to {FRAMES_PER_CLIP} frames")
    else:
        # Take first FRAMES_PER_CLIP frames if video is too long
        frames = frames[:FRAMES_PER_CLIP]
        print(f"   Truncated video to {FRAMES_PER_CLIP} frames")
    
    # Convert to numpy array and normalize
    frames = np.array(frames, dtype=np.float32) / 255.0
    
    # Add batch dimension: (1, 16, 64, 64, 3)
    frames = np.expand_dims(frames, axis=0)
    
    return frames

def predict_video(model_path, video_path):
    """
    Predict violence in a video using the trained model
    
    Args:
        model_path (str): Path to the trained model
        video_path (str): Path to the video file
        
    Returns:
        tuple: (prediction_class, confidence_score, probabilities)
    """
    print("🤖 Loading trained model...")
    
    # Load model
    try:
        model = load_model(model_path)
        print(f"✅ Model loaded successfully from {model_path}")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None, None, None
    
    # Preprocess video
    try:
        video_data = preprocess_video(video_path)
    except Exception as e:
        print(f"❌ Error preprocessing video: {e}")
        return None, None, None
    
    # Make prediction
    print("🔮 Making prediction...")
    try:
        predictions = model.predict(video_data, verbose=0)
        probabilities = predictions[0]
        
        # Get prediction class and confidence
        predicted_class_idx = np.argmax(probabilities)
        confidence = probabilities[predicted_class_idx]
        predicted_class = CLASSES[predicted_class_idx]
        
        return predicted_class, confidence, probabilities
        
    except Exception as e:
        print(f"❌ Error making prediction: {e}")
        return None, None, None

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Predict violence in a video')
    parser.add_argument('--model', '-m', default='models/MobBiLSTM_model.keras',
                       help='Path to the trained model file (default: models/MobBiLSTM_model.keras)')
    parser.add_argument('--video', '-v', required=True,
                       help='Path to the video file to predict')
    parser.add_argument('--verbose', action='store_true',
                       help='Show detailed prediction probabilities')
    
    args = parser.parse_args()
    
    # Check if model file exists
    if not os.path.exists(args.model):
        print(f"❌ Model file not found: {args.model}")
        print("Please train the model first using: python 2_train_model.py")
        return
    
    print("="*60)
    print("🎬 VIOLENCE DETECTION PREDICTION")
    print("="*60)
    
    # Make prediction
    predicted_class, confidence, probabilities = predict_video(args.model, args.video)
    
    if predicted_class is not None:
        print("\n📊 PREDICTION RESULTS:")
        print("-" * 30)
        print(f"🎯 Predicted Class: {predicted_class}")
        print(f"🎯 Confidence: {confidence:.4f} ({confidence*100:.2f}%)")
        
        if args.verbose:
            print(f"\n📈 Detailed Probabilities:")
            for i, (class_name, prob) in enumerate(zip(CLASSES, probabilities)):
                print(f"   {class_name}: {prob:.4f} ({prob*100:.2f}%)")
        
        # Interpretation
        print(f"\n💡 Interpretation:")
        if predicted_class == "Violence":
            if confidence > 0.8:
                print("   ⚠️  HIGH CONFIDENCE: Video likely contains violence")
            elif confidence > 0.6:
                print("   ⚠️  MEDIUM CONFIDENCE: Video may contain violence")
            else:
                print("   ⚠️  LOW CONFIDENCE: Uncertain violence detection")
        else:
            if confidence > 0.8:
                print("   ✅ HIGH CONFIDENCE: Video appears non-violent")
            elif confidence > 0.6:
                print("   ✅ MEDIUM CONFIDENCE: Video likely non-violent")
            else:
                print("   ✅ LOW CONFIDENCE: Uncertain non-violence detection")
    
    print("\n" + "="*60)

if __name__ == "__main__":
    main()
