# Violence Detection Model

A deep learning model for violence detection in videos using MobileNet + Bidirectional LSTM architecture.

## 🏗️ Project Structure

```
Model-Train/
├── 1_create_dataset.py          # Extract features from videos
├── 2_train_model.py            # Train the model
├── 3_test_model.py             # Test and evaluate the model
├── 4_predict_video.py          # Predict violence in a single video
├── utils.py                     # Utility functions
├── requirements.txt             # Python dependencies
├── README.md                    # This file
├── data/                        # Data storage
│   ├── raw/                    # Raw video data
│   │   ├── NonViolence/        # Non-violence videos
│   │   └── Violence/           # Violence videos
│   └── processed/              # Processed data files
├── models/                      # Trained models
├── results/                     # Results and plots
└── notebooks/                   # Jupyter notebooks
```

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Prepare Dataset

Place your videos in the following structure:

```
data/raw/
├── NonViolence/
│   ├── video1.mp4
│   ├── video2.mp4
│   └── ...
└── Violence/
    ├── video1.mp4
    ├── video2.mp4
    └── ...
```

### 3. Run the Pipeline

```bash
# Step 1: Create dataset from videos
python 1_create_dataset.py

# Step 2: Train the model
python 2_train_model.py

# Step 3: Test the model
python 3_test_model.py

# Step 4: Predict on a single video
python 4_predict_video.py
```

## 📋 Scripts Description

### 1_create_dataset.py

- Extracts frames from video files
- Resizes frames to 64x64 pixels
- Creates sequences of 16 frames
- Saves features.npy, labels.npy, and video_files_paths.npy

### 2_train_model.py

- Loads the preprocessed dataset
- Creates MobileNet + BiLSTM model
- Trains the model with callbacks
- Saves the trained model and training history

### 3_test_model.py

- Loads the trained model
- Evaluates on test data
- Generates confusion matrix and classification report
- Tests on sample videos

### 4_predict_video.py

- Loads the trained model
- Processes a single video file
- Predicts violence/non-violence
- Displays confidence scores

### utils.py

- Common utility functions
- Plotting functions (ROC, PR curves)
- Dataset information functions

## 🔧 Configuration

Edit the configuration variables in each script:

```python
# Image dimensions
IMAGE_HEIGHT, IMAGE_WIDTH = 64, 64

# Sequence length (number of frames)
SEQUENCE_LENGTH = 16

# Class names
CLASSES_LIST = ["NonViolence", "Violence"]
```

## 📊 Model Architecture

- **Input**: 16 frames of 64x64x3 images
- **Feature Extractor**: MobileNetV2 (pre-trained on ImageNet)
- **Sequence Model**: Bidirectional LSTM (32 units each direction)
- **Classifier**: Dense layers with dropout
- **Output**: 2 classes (NonViolence, Violence)

## 📈 Results

The model typically achieves:

- **Accuracy**: 95-97%
- **Precision**: 95-97%
- **Recall**: 95-97%
- **F1-Score**: 95-97%

## 🎯 Usage Examples

### Create Dataset

```bash
python 1_create_dataset.py
```

### Train Model

```bash
python 2_train_model.py
```

### Test Model

```bash
python 3_test_model.py
```

### Predict Single Video

```bash
python 4_predict_video.py
# Enter path to video when prompted
```

## 📁 Output Files

- `data/processed/features.npy` - Extracted video features
- `data/processed/labels.npy` - Video labels
- `data/processed/video_files_paths.npy` - Video file paths
- `models/MobBiLSTM_model.keras` - Trained model
- `results/training_history.npy` - Training history
- `results/confusion_matrix.png` - Confusion matrix plot
- `results/classification_report.txt` - Classification report

## 🛠️ Troubleshooting

### Common Issues

1. **Video format not supported**: Convert videos to MP4 format
2. **Insufficient frames**: Videos should have at least 16 frames
3. **Memory issues**: Reduce batch size or sequence length
4. **Model not found**: Run training script first

### Requirements

- Python 3.8+
- TensorFlow 2.20+
- OpenCV 4.8+
- Sufficient RAM (8GB+ recommended)

## 📝 Notes

- The model uses transfer learning with MobileNetV2
- Only the last 40 layers of MobileNet are trainable
- Early stopping prevents overfitting
- Learning rate reduction improves convergence
- Videos are automatically padded or truncated to 16 frames

## 🤝 Contributing

Feel free to submit issues and enhancement requests!

## 📄 License

This project is open source and available under the MIT License.
