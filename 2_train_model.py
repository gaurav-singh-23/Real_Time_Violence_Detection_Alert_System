#!/usr/bin/env python3
"""
Model Training Script
Trains the MobileNet + BiLSTM violence detection model
Based on the notebook workflow
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import *
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Configuration
IMAGE_HEIGHT, IMAGE_WIDTH = 64, 64
SEQUENCE_LENGTH = 16
CLASSES_LIST = ["NonViolence", "Violence"]

def load_dataset(data_dir="data/processed"):
    """
    Load the preprocessed dataset
    
    Args:
        data_dir (str): Directory containing the dataset files
        
    Returns:
        tuple: (features, labels, video_files_paths)
    """
    print("📁 Loading dataset...")
    
    features_path = os.path.join(data_dir, "features.npy")
    labels_path = os.path.join(data_dir, "labels.npy")
    video_paths_path = os.path.join(data_dir, "video_files_paths.npy")
    
    if not all(os.path.exists(p) for p in [features_path, labels_path, video_paths_path]):
        print("❌ Dataset files not found! Please run 1_create_dataset.py first.")
        return None, None, None
    
    features = np.load(features_path)
    labels = np.load(labels_path)
    video_files_paths = np.load(video_paths_path)
    
    print(f"✅ Dataset loaded:")
    print(f"   Features shape: {features.shape}")
    print(f"   Labels shape: {labels.shape}")
    print(f"   Video files: {len(video_files_paths)}")
    
    return features, labels, video_files_paths

def create_model():
    """
    Create the MobileNet + BiLSTM model
    
    Returns:
        model: Compiled Keras model
    """
    print("🏗️  Building model...")
    
    # Load MobileNetV2
    mobilenet = MobileNetV2(include_top=False, weights="imagenet")
    
    # Train last 40 layers
    mobilenet.trainable = True
    for layer in mobilenet.layers[:-40]:
        layer.trainable = False
    
    # Build the model
    model = Sequential()
    
    # Input layer
    model.add(Input(shape=(SEQUENCE_LENGTH, IMAGE_HEIGHT, IMAGE_WIDTH, 3)))
    
    # TimeDistributed MobileNet
    model.add(TimeDistributed(mobilenet))
    model.add(Dropout(0.25))
    model.add(TimeDistributed(Flatten()))
    
    # Bidirectional LSTM
    lstm_fw = LSTM(units=32)
    lstm_bw = LSTM(units=32, go_backwards=True)
    model.add(Bidirectional(lstm_fw, backward_layer=lstm_bw))
    model.add(Dropout(0.25))
    
    # Dense layers
    model.add(Dense(256, activation='relu'))
    model.add(Dropout(0.25))
    
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.25))
    
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.25))
    
    model.add(Dense(32, activation='relu'))
    model.add(Dropout(0.25))
    
    # Output layer
    model.add(Dense(len(CLASSES_LIST), activation='softmax'))
    
    # Compile model
    model.compile(
        loss='categorical_crossentropy',
        optimizer='sgd',
        metrics=['accuracy']
    )
    
    print("✅ Model created and compiled!")
    return model

def train_model(model, features_train, labels_train, features_test, labels_test):
    """
    Train the model
    
    Args:
        model: Keras model
        features_train: Training features
        labels_train: Training labels
        features_test: Test features
        labels_test: Test labels
        
    Returns:
        history: Training history
    """
    print("🚀 Starting training...")
    
    # Callbacks
    early_stopping = EarlyStopping(
        monitor='val_accuracy',
        patience=10,
        restore_best_weights=True
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.6,
        patience=5,
        min_lr=0.00005,
        verbose=1
    )
    
    # Train the model
    history = model.fit(
        x=features_train,
        y=labels_train,
        epochs=50,
        batch_size=8,
        shuffle=True,
        validation_split=0.2,
        callbacks=[early_stopping, reduce_lr],
        verbose=1
    )
    
    print("✅ Training completed!")
    return history

def evaluate_model(model, features_test, labels_test):
    """
    Evaluate the model on test set
    
    Args:
        model: Trained Keras model
        features_test: Test features
        labels_test: Test labels
        
    Returns:
        dict: Evaluation metrics
    """
    print("📊 Evaluating model...")
    
    # Evaluate on test set
    test_loss, test_accuracy = model.evaluate(features_test, labels_test, verbose=0)
    
    # Generate predictions
    predictions = model.predict(features_test, verbose=0)
    predicted_classes = np.argmax(predictions, axis=1)
    true_classes = np.argmax(labels_test, axis=1)
    
    # Calculate accuracy
    from sklearn.metrics import accuracy_score
    accuracy = accuracy_score(true_classes, predicted_classes)
    
    print(f"✅ Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"✅ Test Loss: {test_loss:.4f}")
    
    return {
        'test_accuracy': accuracy,
        'test_loss': test_loss,
        'predictions': predictions,
        'predicted_classes': predicted_classes,
        'true_classes': true_classes
    }

def plot_training_history(history, save_path="results/training_history.png"):
    """
    Plot training history
    
    Args:
        history: Training history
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
    
    print(f"📈 Training history plot saved to {save_path}")

def save_model(model, save_path="models/MobBiLSTM_model.keras"):
    """
    Save the trained model
    
    Args:
        model: Trained Keras model
        save_path: Path to save the model
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model.save(save_path)
    print(f"💾 Model saved to {save_path}")

def main():
    """Main function to train the model"""
    print("="*60)
    print("🤖 VIOLENCE DETECTION - MODEL TRAINING")
    print("="*60)
    
    # Load dataset
    features, labels, video_files_paths = load_dataset()
    if features is None:
        return
    
    # Convert labels to one-hot encoding
    print("🔄 Converting labels to one-hot encoding...")
    one_hot_labels = to_categorical(labels)
    
    # Split the data
    print("📊 Splitting data into train/test sets...")
    features_train, features_test, labels_train, labels_test = train_test_split(
        features, one_hot_labels, test_size=0.1, shuffle=True, random_state=42
    )
    
    print(f"   Training set: {features_train.shape[0]} samples")
    print(f"   Test set: {features_test.shape[0]} samples")
    
    # Create model
    model = create_model()
    
    # Print model summary
    print("\n📋 Model Summary:")
    model.summary()
    
    # Train model
    history = train_model(model, features_train, labels_train, features_test, labels_test)
    
    # Evaluate model
    evaluation_results = evaluate_model(model, features_test, labels_test)
    
    # Plot training history
    plot_training_history(history)
    
    # Save model
    save_model(model)
    
    # Save training history
    np.save("results/training_history.npy", history.history)
    print("💾 Training history saved to results/training_history.npy")
    
    print("\n✅ Training pipeline completed!")

if __name__ == "__main__":
    main()
