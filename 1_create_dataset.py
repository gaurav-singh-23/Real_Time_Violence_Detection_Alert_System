#!/usr/bin/env python3
"""
Dataset Creation Script
Extracts features from videos and creates features.npy, labels.npy files
Based on the notebook workflow
"""

import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

# Configuration
IMAGE_HEIGHT, IMAGE_WIDTH = 64, 64
SEQUENCE_LENGTH = 16
CLASSES_LIST = ["NonViolence", "Violence"]

def frames_extraction(video_path):
    """
    Extract frames from video file
    
    Args:
        video_path (str): Path to video file
        
    Returns:
        list: List of normalized frames
    """
    frames_list = []
    
    # Read the Video File
    video_reader = cv2.VideoCapture(video_path)
    
    # Get the total number of frames in the video
    video_frames_count = int(video_reader.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Calculate the interval after which frames will be added to the list
    skip_frames_window = max(int(video_frames_count/SEQUENCE_LENGTH), 1)
    
    # Iterate through the Video Frames
    for frame_counter in range(SEQUENCE_LENGTH):
        # Set the current frame position of the video
        video_reader.set(cv2.CAP_PROP_POS_FRAMES, frame_counter * skip_frames_window)
        
        # Reading the frame from the video
        success, frame = video_reader.read()
        
        if not success:
            break
        
        # Resize the Frame to fixed height and width
        resized_frame = cv2.resize(frame, (IMAGE_HEIGHT, IMAGE_WIDTH))
        
        # Normalize the resized frame
        normalized_frame = resized_frame / 255
        
        # Append the normalized frame into the frames list
        frames_list.append(normalized_frame)
    
    video_reader.release()
    return frames_list

def create_dataset(dataset_dir):
    """
    Create dataset from video files
    
    Args:
        dataset_dir (str): Path to dataset directory containing class folders
        
    Returns:
        tuple: (features, labels, video_files_paths)
    """
    features = []
    labels = []
    video_files_paths = []
    
    # Iterating through all the classes
    for class_index, class_name in enumerate(CLASSES_LIST):
        print(f'Extracting Data of Class: {class_name}')
        
        # Get the list of video files present in the specific class name directory
        class_dir = os.path.join(dataset_dir, class_name)
        if not os.path.exists(class_dir):
            print(f"Warning: Directory {class_dir} does not exist!")
            continue
            
        files_list = os.listdir(class_dir)
        
        # Iterate through all the files present in the files list
        for file_name in files_list:
            # Get the complete video path
            video_file_path = os.path.join(class_dir, file_name)
            
            # Extract the frames of the video file
            frames = frames_extraction(video_file_path)
            
            # Check if the extracted frames are equal to the SEQUENCE_LENGTH specified
            if len(frames) == SEQUENCE_LENGTH:
                # Append the data to their respective lists
                features.append(frames)
                labels.append(class_index)
                video_files_paths.append(video_file_path)
            else:
                print(f"Skipping {file_name}: insufficient frames ({len(frames)}/{SEQUENCE_LENGTH})")
    
    features = np.asarray(features)
    labels = np.array(labels)
    
    return features, labels, video_files_paths

def save_dataset(features, labels, video_files_paths, output_dir="data/processed"):
    """
    Save dataset to files
    
    Args:
        features (np.array): Video features
        labels (np.array): Video labels
        video_files_paths (list): List of video file paths
        output_dir (str): Output directory
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Save features and labels
    np.save(os.path.join(output_dir, "features.npy"), features)
    np.save(os.path.join(output_dir, "labels.npy"), labels)
    np.save(os.path.join(output_dir, "video_files_paths.npy"), video_files_paths)
    
    print(f"✅ Dataset saved to {output_dir}/")
    print(f"   - features.npy: {features.shape}")
    print(f"   - labels.npy: {labels.shape}")
    print(f"   - video_files_paths.npy: {len(video_files_paths)} files")

def main():
    """Main function to create dataset"""
    print("="*60)
    print("🎬 VIOLENCE DETECTION - DATASET CREATION")
    print("="*60)
    
    # Configuration
    dataset_dir = "data/raw"  # Change this to your dataset path
    
    # Check if dataset directory exists
    if not os.path.exists(dataset_dir):
        print(f"❌ Dataset directory not found: {dataset_dir}")
        print("Please place your dataset in the following structure:")
        print("data/raw/")
        print("├── NonViolence/")
        print("│   ├── video1.mp4")
        print("│   └── video2.mp4")
        print("└── Violence/")
        print("    ├── video1.mp4")
        print("    └── video2.mp4")
        return
    
    # Create dataset
    print(f"📁 Processing dataset from: {dataset_dir}")
    features, labels, video_files_paths = create_dataset(dataset_dir)
    
    if len(features) == 0:
        print("❌ No valid videos found in dataset!")
        return
    
    # Save dataset
    save_dataset(features, labels, video_files_paths)
    
    # Show dataset statistics
    print("\n📊 Dataset Statistics:")
    print(f"   Total samples: {len(features)}")
    print(f"   Features shape: {features.shape}")
    print(f"   Labels shape: {labels.shape}")
    print(f"   Classes: {CLASSES_LIST}")
    
    # Count samples per class
    unique, counts = np.unique(labels, return_counts=True)
    for class_idx, count in zip(unique, counts):
        print(f"   {CLASSES_LIST[class_idx]}: {count} samples")
    
    print("\n✅ Dataset creation completed!")

if __name__ == "__main__":
    main()
