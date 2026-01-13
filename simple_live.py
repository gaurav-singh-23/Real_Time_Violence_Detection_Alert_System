#!/usr/bin/env python3
"""
Simple Live Video Prediction
Quick and easy live violence detection
"""

import cv2
import numpy as np
from tensorflow.keras.models import load_model
import time

def main():
    """Simple live violence detection"""
    print("🎥 Starting Simple Live Violence Detection")
    print("Press 'q' to quit")
    
    # Load model
    print("Loading model...")
    model = load_model("models/MobBiLSTM_model.keras")
    print("Model loaded!")
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Could not open camera")
        return
    
    # Frame buffer for 16 frames
    frame_buffer = []
    last_prediction_time = 0
    current_prediction = "NonViolence"
    current_confidence = 0.0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Resize frame
            small_frame = cv2.resize(frame, (64, 64))
            rgb_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
            
            # Add to buffer
            frame_buffer.append(rgb_frame)
            
            # Keep only last 16 frames
            if len(frame_buffer) > 16:
                frame_buffer.pop(0)
            
            # Make prediction every 1 second
            current_time = time.time()
            if len(frame_buffer) == 16 and current_time - last_prediction_time >= 1.0:
                # Prepare frames for prediction
                frames_array = np.array(frame_buffer, dtype=np.float32) / 255.0
                frames_array = np.expand_dims(frames_array, axis=0)
                
                # Predict
                predictions = model.predict(frames_array, verbose=0)[0]
                predicted_class_idx = np.argmax(predictions)
                confidence = predictions[predicted_class_idx]
                
                if predicted_class_idx == 0:
                    current_prediction = "NonViolence"
                else:
                    current_prediction = "Violence"
                
                current_confidence = confidence
                last_prediction_time = current_time
                
                print(f"Prediction: {current_prediction} (Confidence: {confidence:.2%})")
            
            # Draw prediction on frame
            if current_confidence > 0.7:
                if current_prediction == "Violence":
                    color = (0, 0, 255)  # Red
                else:
                    color = (0, 255, 0)  # Green
                
                cv2.putText(frame, f"{current_prediction}: {current_confidence:.1%}", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            
            # Show frame
            cv2.imshow("Live Violence Detection", frame)
            
            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    except KeyboardInterrupt:
        print("\nStopping...")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Done!")

if __name__ == "__main__":
    main()
