#!/usr/bin/env python3
"""
Live Video Prediction Script
Real-time violence detection using webcam
"""

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import time
from collections import deque
import argparse

# Configuration
FRAME_SIZE = (64, 64)
FRAMES_PER_CLIP = 16
CLASSES = ["NonViolence", "Violence"]
PREDICTION_INTERVAL = 1.0  # Predict every 1 second
CONFIDENCE_THRESHOLD = 0.7  # Minimum confidence to show prediction

class LiveViolenceDetector:
    def __init__(self, model_path="models/MobBiLSTM_model.keras"):
        """
        Initialize the live violence detector
        
        Args:
            model_path (str): Path to the trained model
        """
        self.model_path = model_path
        self.model = None
        self.frame_buffer = deque(maxlen=FRAMES_PER_CLIP)
        self.last_prediction_time = 0
        self.current_prediction = "NonViolence"
        self.current_confidence = 0.0
        
        # Load model
        self.load_model()
        
    def load_model(self):
        """Load the trained model"""
        try:
            print(f"🤖 Loading model from {self.model_path}...")
            self.model = load_model(self.model_path)
            print("✅ Model loaded successfully!")
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            raise
    
    def preprocess_frames(self, frames):
        """
        Preprocess frames for prediction
        
        Args:
            frames: List of frames
            
        Returns:
            np.array: Preprocessed frames ready for prediction
        """
        # Convert to numpy array
        frames_array = np.array(frames, dtype=np.float32)
        
        # Normalize
        frames_array = frames_array / 255.0
        
        # Add batch dimension
        frames_array = np.expand_dims(frames_array, axis=0)
        
        return frames_array
    
    def predict_violence(self, frames):
        """
        Predict violence in the given frames
        
        Args:
            frames: List of frames
            
        Returns:
            tuple: (prediction_class, confidence, probabilities)
        """
        if len(frames) < FRAMES_PER_CLIP:
            return "NonViolence", 0.0, [1.0, 0.0]
        
        try:
            # Preprocess frames
            processed_frames = self.preprocess_frames(frames)
            
            # Make prediction
            predictions = self.model.predict(processed_frames, verbose=0)[0]
            
            # Get prediction class and confidence
            predicted_class_idx = np.argmax(predictions)
            confidence = predictions[predicted_class_idx]
            predicted_class = CLASSES[predicted_class_idx]
            
            return predicted_class, confidence, predictions
            
        except Exception as e:
            print(f"❌ Prediction error: {e}")
            return "NonViolence", 0.0, [1.0, 0.0]
    
    def draw_prediction_overlay(self, frame, prediction, confidence):
        """
        Draw prediction overlay on the frame
        
        Args:
            frame: Input frame
            prediction: Prediction class
            confidence: Confidence score
            
        Returns:
            np.array: Frame with overlay
        """
        # Create overlay
        overlay = frame.copy()
        
        # Choose colors based on prediction
        if prediction == "Violence":
            color = (0, 0, 255)  # Red for violence
            text_color = (255, 255, 255)  # White text
        else:
            color = (0, 255, 0)  # Green for non-violence
            text_color = (0, 0, 0)  # Black text
        
        # Draw background rectangle
        cv2.rectangle(overlay, (10, 10), (400, 100), color, -1)
        
        # Draw text
        cv2.putText(overlay, f"Prediction: {prediction}", (20, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, text_color, 2)
        cv2.putText(overlay, f"Confidence: {confidence:.2%}", (20, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)
        
        # Add alpha blending
        alpha = 0.7
        frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
        
        return frame
    
    def run_live_detection(self, camera_index=0, show_fps=True):
        """
        Run live violence detection
        
        Args:
            camera_index (int): Camera index (0 for default camera)
            show_fps (bool): Whether to show FPS
        """
        print("🎥 Starting live violence detection...")
        print("Press 'q' to quit, 's' to save current frame")
        
        # Initialize camera
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            print(f"❌ Could not open camera {camera_index}")
            return
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        # FPS calculation
        fps_counter = 0
        fps_start_time = time.time()
        current_fps = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("❌ Failed to read from camera")
                    break
                
                # Calculate FPS
                if show_fps:
                    fps_counter += 1
                    if fps_counter % 30 == 0:  # Update FPS every 30 frames
                        current_time = time.time()
                        current_fps = 30 / (current_time - fps_start_time)
                        fps_start_time = current_time
                
                # Resize frame for processing
                resized_frame = cv2.resize(frame, FRAME_SIZE)
                
                # Convert BGR to RGB
                rgb_frame = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
                
                # Add frame to buffer
                self.frame_buffer.append(rgb_frame)
                
                # Make prediction if we have enough frames and enough time has passed
                current_time = time.time()
                if (len(self.frame_buffer) == FRAMES_PER_CLIP and 
                    current_time - self.last_prediction_time >= PREDICTION_INTERVAL):
                    
                    # Convert deque to list for prediction
                    frames_list = list(self.frame_buffer)
                    prediction, confidence, probabilities = self.predict_violence(frames_list)
                    
                    # Update current prediction
                    self.current_prediction = prediction
                    self.current_confidence = confidence
                    self.last_prediction_time = current_time
                    
                    # Print prediction
                    print(f"🔮 Prediction: {prediction} (Confidence: {confidence:.2%})")
                
                # Draw prediction overlay
                if self.current_confidence >= CONFIDENCE_THRESHOLD:
                    frame = self.draw_prediction_overlay(frame, self.current_prediction, self.current_confidence)
                
                # Draw FPS
                if show_fps:
                    cv2.putText(frame, f"FPS: {current_fps:.1f}", (10, frame.shape[0] - 20), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Draw instructions
                cv2.putText(frame, "Press 'q' to quit, 's' to save frame", 
                           (10, frame.shape[0] - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Show frame
                cv2.imshow("Live Violence Detection", frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    # Save current frame
                    timestamp = int(time.time())
                    filename = f"captured_frame_{timestamp}.jpg"
                    cv2.imwrite(filename, frame)
                    print(f"📸 Frame saved as {filename}")
        
        except KeyboardInterrupt:
            print("\n⏹️  Stopping live detection...")
        
        finally:
            # Cleanup
            cap.release()
            cv2.destroyAllWindows()
            print("✅ Live detection stopped")

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Live violence detection using webcam')
    parser.add_argument('--model', '-m', default='models/MobBiLSTM_model.keras',
                       help='Path to the trained model file')
    parser.add_argument('--camera', '-c', type=int, default=0,
                       help='Camera index (0 for default camera)')
    parser.add_argument('--no-fps', action='store_true',
                       help='Hide FPS counter')
    
    args = parser.parse_args()
    
    # Check if model exists
    import os
    if not os.path.exists(args.model):
        print(f"❌ Model file not found: {args.model}")
        print("Please train the model first using: python 2_train_model.py")
        return
    
    print("="*60)
    print("🎥 LIVE VIOLENCE DETECTION")
    print("="*60)
    
    try:
        # Create detector
        detector = LiveViolenceDetector(args.model)
        
        # Run live detection
        detector.run_live_detection(
            camera_index=args.camera,
            show_fps=not args.no_fps
        )
        
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()
