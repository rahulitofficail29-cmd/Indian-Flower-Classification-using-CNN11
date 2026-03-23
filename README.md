# Deep Learning Flower Classification Project

A comprehensive PyTorch-based deep learning project for multi-class flower image classification. This project compares multiple state-of-the-art models and includes a custom CNN implementation from scratch.

## Project Overview

### Objective
Classify images of flowers into 5 categories:
- **Daisy** 🌼
- **Dandelion** 💛
- **Rose** 🌹
- **Sunflower** 🌻
- **Tulip** 🌷

### Key Features
- ✅ **Multi-Model Comparison**: ResNet18, MobileNetV2, EfficientNet-B0, and Custom CNN
- ✅ **Custom CNN**: Built from scratch with 4 convolutional layers
- ✅ **Comprehensive Evaluation**: Accuracy, Precision, Recall, F1-Score, Confusion Matrices
- ✅ **Visualizations**: Training curves, class distributions, confusion matrices, metrics comparison
- ✅ **Inference Utilities**: Single image and batch prediction functions
- ✅ **Ensemble Methods**: Voting and averaging ensemble predictions
- ✅ **Production-Ready**: Clean, modular, well-documented code

## Dataset Setup

### Download Dataset
1. Download from [Kaggle Flowers Dataset](https://www.kaggle.com/datasets/imsparsh/flowers-dataset)
2. Extract and organize in the following structure:

```
project_root/
├── data/
│   ├── train/
│   │   ├── daisy/
│   │   │   ├── image1.jpg
│   │   │   ├── image2.jpg
│   │   │   └── ...
│   │   ├── dandelion/
│   │   ├── rose/
│   │   ├── sunflower/
│   │   └── tulip/
│   └── test/
│       ├── image1.jpg
│       ├── image2.jpg
│       └── ...
├── flower.ipynb
└── ...
```

### Expected Statistics
- Total training images: ~3,670
- Images per class: ~700-800
- Test images: Variable (unlabeled)

## Installation

### Prerequisites
- Python 3.9+
- CUDA 11.8+ (for GPU acceleration) - Optional but recommended
- pip or uv package manager

### Setup Instructions

#### Option 1: Using UV (Recommended)
```bash
# Install dependencies
uv sync

# Activate environment
.venv\Scripts\activate  # Windows
source .venv/bin/activate  # Linux/Mac
```

#### Option 2: Using pip
```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

#### Option 3: Using conda
```bash
# Create environment
conda env create -f environment.yml
conda activate flower-classification
```

## Usage

### Running the Notebook

1. **Start Jupyter**:
```bash
jupyter notebook
```

2. **Open `flower.ipynb`** and execute cells sequentially:
   - The notebook is organized into 14 sections
   - Each section can be run independently after initial setup

3. **Key Sections**:
   - **Section 1-3**: Setup and data loading
   - **Section 4**: Exploratory Data Analysis with visualizations
   - **Section 5-8**: Model creation and training
   - **Section 9-11**: Evaluation and comparison
   - **Section 12**: Inference on new images
   - **Section 13**: Project summary
   - **Section 14**: Utility functions

### Output Files

After running the notebook, the following files are generated in the `results/` directory:

```
results/
├── class_distribution.png          # Class distribution visualization
├── sample_images.png                # Sample images from each class
├── training_history.png             # Training/validation curves
├── confusion_matrices.png           # Confusion matrices for all models
├── metrics_comparison.png           # Metrics bar charts
├── single_predictions.png           # Single image predictions
├── model_comparison.csv             # Model performance table
├── test_predictions.csv             # Predictions on test set
├── custom_model.pth                 # Custom CNN weights
├── resnet18_model.pth               # ResNet18 weights
├── mobilenetv2_model.pth            # MobileNetV2 weights
└── efficientnet_model.pth           # EfficientNet-B0 weights
```

## Models Included

### 1. Custom CNN (From Scratch)
- **Architecture**: 4 convolutional blocks with batch normalization
- **Parameters**: ~2.5M
- **Purpose**: Demonstrate deep learning fundamentals
- **Training**: From random initialization

### 2. ResNet18 (Pretrained)
- **Architecture**: 18-layer residual network
- **Parameters**: ~11.2M
- **Features**: Skip connections for gradient flow
- **Fine-tuning**: Final layer adjusted for 5 classes

### 3. MobileNetV2 (Pretrained)
- **Architecture**: Lightweight with depthwise separable convolutions
- **Parameters**: ~3.5M
- **Benefits**: Fast inference, suitable for mobile deployment
- **Fine-tuning**: Final classifier adjusted

### 4. EfficientNet-B0 (Pretrained)
- **Architecture**: Compound scaling of width, depth, and resolution
- **Parameters**: ~5.3M
- **Benefits**: State-of-the-art accuracy-efficiency balance
- **Fine-tuning**: Final classifier adjusted

## Configuration

### Hyperparameters (Consistent across all models)
```python
IMAGE_SIZE = 224          # Input image resolution
BATCH_SIZE = 32           # Batch size for training
EPOCHS = 20               # Training epochs
LEARNING_RATE = 0.001     # Adam optimizer learning rate
WEIGHT_DECAY = 1e-5       # L2 regularization
TRAIN_SPLIT = 0.8         # Train/validation split
```

### Data Preprocessing
- **Resize**: 224×224 pixels
- **Normalization**: ImageNet mean/std
  - Mean: [0.485, 0.456, 0.406]
  - Std: [0.229, 0.224, 0.225]
- **Train Augmentation**:
  - Random horizontal flip (50%)
  - Random rotation (±15°)
- **Validation**: No augmentation

## Performance Metrics

### Evaluation Metrics
- **Accuracy**: Overall correct predictions
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Per-class performance visualization

### Expected Performance (Approximate)
| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| ResNet18 | 0.92-0.96 | 0.92-0.96 | 0.92-0.96 | 0.92-0.96 |
| MobileNetV2 | 0.88-0.94 | 0.88-0.94 | 0.88-0.94 | 0.88-0.94 |
| EfficientNet-B0 | 0.93-0.97 | 0.93-0.97 | 0.93-0.97 | 0.93-0.97 |
| Custom CNN | 0.85-0.92 | 0.85-0.92 | 0.85-0.92 | 0.85-0.92 |

*Note: Performance varies based on data distribution and random initialization*

## Inference Examples

### Single Image Prediction
```python
# Load best model
best_model = load_model_for_inference('resnet18', 'results/resnet18_model.pth', device)

# Predict single image
result = predict_from_file(best_model, 'path/to/image.jpg', device)
print(f"Prediction: {result['class']}")
print(f"Confidence: {result['confidence']:.2%}")
```

### Batch Prediction
```python
# Predict multiple images
image_paths = ['image1.jpg', 'image2.jpg', 'image3.jpg']
predictions, confidences = predict_batch(best_model, image_paths, device)

for img_path, pred, conf in zip(image_paths, predictions, confidences):
    print(f"{img_path}: {pred} ({conf:.2%})")
```

### Ensemble Prediction
```python
# Load ensemble
models = load_model_ensemble(['resnet18', 'efficientnet'], 'ensemble.pth', device)

# Predict with ensemble
result = ensemble_predict(models, 'test_image.jpg', device, method='mean')
print(f"Ensemble prediction: {result['class']}")
```

## GPU Acceleration

### Check GPU Availability
```python
import torch
print(torch.cuda.is_available())  # True if GPU available
print(torch.cuda.get_device_name(0))  # GPU name
```

### Performance Improvements
- Training with GPU: 3-5× faster than CPU
- Recommended: NVIDIA GPU with CUDA 11.8+
- Supported: 8GB+ VRAM for batch_size=32

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce `BATCH_SIZE` to 16 or 8
   - Use smaller model (MobileNetV2)

2. **Dataset Not Found**
   - Ensure directory structure matches `data/train/` format
   - Check class folder names are lowercase

3. **Model Loading Error**
   - Verify `.pth` files exist in `results/` directory
   - Check model dimensions match NUM_CLASSES=5

4. **Slow Training on CPU**
   - GPU training is 50-100× faster
   - Consider using Google Colab with free GPU

## Project Structure

```
flower-classification/
├── flower.ipynb                    # Main Jupyter notebook
├── README.md                       # This file
├── pyproject.toml                  # Project dependencies
├── main.py                         # Optional standalone script
│
├── data/                           # Dataset (not included)
│   ├── train/
│   │   └── [class_folders]/
│   └── test/
│
└── results/                        # Generated outputs
    ├── *.png                       # Visualizations
    ├── *.csv                       # Results tables
    └── *.pth                       # Model weights
```

## Key Code Sections

### Model Training Template
```python
# Create model
model = create_model('resnet18', NUM_CLASSES, pretrained=True)
model = model.to(device)

# Setup training
trainer = ModelTrainer(model, train_loader, val_loader, device)

# Train
history = trainer.train(EPOCHS)
```

### Evaluation
```python
# Get predictions
y_true, y_pred = get_predictions(model, val_loader, device)

# Compute metrics
metrics = evaluate_model(y_true, y_pred, 'model_name')
print(f"Accuracy: {metrics['accuracy']:.4f}")
```

## Advanced Features

### Custom Modifications

1. **Change Image Size**: Modify `IMAGE_SIZE = 256`
2. **Different Classes**: Update `CLASS_NAMES` and data path
3. **More Epochs**: Increase `EPOCHS = 30`
4. **Learning Rate Scheduling**: Implement `torch.optim.lr_scheduler`
5. **Data Augmentation**: Add more transforms (CutMix, MixUp)

### Model Fine-tuning
```python
# Unfreeze all layers
for param in model.parameters():
    param.requires_grad = True

# Lower learning rate for fine-tuning
optimizer = optim.Adam(model.parameters(), lr=0.0001)
```

## Performance Optimization

### Training Optimization
- Use `num_workers > 0` in DataLoader for parallel data loading
- Enable `pin_memory=True` for GPU
- Use mixed precision training with `torch.cuda.amp`

### Inference Optimization
- Batch inference instead of single images
- Model quantization for deployment
- ONNX export for cross-framework compatibility

## References

- [PyTorch Documentation](https://pytorch.org/docs/)
- [Torchvision Models](https://pytorch.org/vision/stable/models.html)
- [ImageNet Normalization](https://pytorch.org/hub/pytorch_vision_resnet/)
- [Kaggle Flowers Dataset](https://www.kaggle.com/datasets/imsparsh/flowers-dataset)

## Citation

If you use this project in your research, please cite:

```bibtex
@misc{flower_classification,
  title={Deep Learning Flower Classification with PyTorch},
  author={Your Name},
  year={2026},
  url={https://github.com/yourusername/flower-classification}
}
```

## License

This project is provided as-is for educational purposes.

## Support

For issues, questions, or suggestions:
1. Check the troubleshooting section
2. Review notebook comments
3. Open an issue on GitHub
4. Consult PyTorch documentation

## Acknowledgments

- Dataset: [Kaggle Flowers Dataset](https://www.kaggle.com/datasets/imsparsh/flowers-dataset)
- Models: PyTorch/Torchvision pre-trained models
- Framework: [PyTorch](https://pytorch.org/)

---

**Last Updated**: March 2026
**Version**: 1.0.0
**Status**: Production Ready ✅
