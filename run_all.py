#!/usr/bin/env python3
"""
Complete Pipeline Runner
Runs the entire violence detection pipeline in sequence
"""

import os
import sys
import time
import subprocess

def run_script(script_name, description):
    """
    Run a Python script and handle errors
    
    Args:
        script_name (str): Name of the script to run
        description (str): Description of what the script does
    """
    print(f"\n{'='*60}")
    print(f"🚀 {description}")
    print(f"{'='*60}")
    
    try:
        result = subprocess.run([sys.executable, script_name], check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully!")
        if result.stdout:
            print("Output:", result.stdout)
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed!")
        print("Error:", e.stderr)
        return False
    except FileNotFoundError:
        print(f"❌ Script not found: {script_name}")
        return False
    
    return True

def main():
    """Main function to run the complete pipeline"""
    print("="*80)
    print("🎬 VIOLENCE DETECTION - COMPLETE PIPELINE")
    print("="*80)
    
    start_time = time.time()
    
    # Check if virtual environment is activated
    if not hasattr(sys, 'real_prefix') and not (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix):
        print("⚠️  Warning: Virtual environment not detected!")
        print("   It's recommended to activate your virtual environment first.")
        print("   Run: source .venv/bin/activate")
        print()
    
    # Create directory structure
    print("📁 Creating directory structure...")
    from utils import create_directory_structure
    create_directory_structure()
    
    # Step 1: Create dataset
    if not run_script("1_create_dataset.py", "STEP 1: Creating Dataset from Videos"):
        print("❌ Pipeline stopped at dataset creation!")
        return
    
    # Step 2: Train model
    if not run_script("2_train_model.py", "STEP 2: Training Model"):
        print("❌ Pipeline stopped at model training!")
        return
    
    # Step 3: Test model
    if not run_script("3_test_model.py", "STEP 3: Testing Model"):
        print("❌ Pipeline stopped at model testing!")
        return
    
    # Step 4: Show prediction example
    print(f"\n{'='*60}")
    print("🎬 STEP 4: Video Prediction")
    print(f"{'='*60}")
    print("To predict violence in a video, run:")
    print("python 4_predict_video.py")
    print()
    
    # Calculate total time
    end_time = time.time()
    total_time = end_time - start_time
    
    print("="*80)
    print("🎉 PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*80)
    print(f"⏱️  Total time: {total_time:.2f} seconds")
    print()
    print("📁 Generated files:")
    print("   - data/processed/features.npy")
    print("   - data/processed/labels.npy")
    print("   - data/processed/video_files_paths.npy")
    print("   - models/MobBiLSTM_model.keras")
    print("   - results/training_history.npy")
    print("   - results/confusion_matrix.png")
    print("   - results/classification_report.txt")
    print()
    print("🎯 Next steps:")
    print("   1. Check the results in the 'results/' directory")
    print("   2. Run 'python 4_predict_video.py' to test on new videos")
    print("   3. View the confusion matrix and classification report")

if __name__ == "__main__":
    main()
