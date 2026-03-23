# QUICKSTART Guide

Get started with the flower classification project in 5 minutes!

## 1. Download Dataset

1. Visit: https://www.kaggle.com/datasets/imsparsh/flowers-dataset
2. Click "Download"
3. Extract to create this structure:

```
project_root/
└── data/
    ├── train/
    │   ├── daisy/
    │   ├── dandelion/
    │   ├── rose/
    │   ├── sunflower/
    │   └── tulip/
    └── test/
```

## 2. Setup Environment

### Option A: Fastest (Using UV)
```bash
uv sync
.venv\Scripts\activate
```

### Option B: Using pip
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### Option C: Using conda
```bash
conda env create -f environment.yml
conda activate flower-classification
```

## 3. Run Training

### Option 1: Jupyter Notebook (Recommended)
```bash
jupyter notebook flower.ipynb
```
- Execute cells sequentially
- See visualizations as you go
- Modify hyperparameters easily

### Option 2: Standalone Script
```bash
python main.py
```
- Runs complete pipeline
- Saves results to `results/` directory
- No interactive visualization

## 4. View Results

After training, check the `results/` folder:
- `model_comparison.csv` - Performance table
- `training_history.png` - Training curves
- `confusion_matrices.png` - Per-class predictions
- `metrics_comparison.png` - Model comparison
- `*_model.pth` - Saved model weights

## 5. Make Predictions

In Jupyter notebook, use:

```python
# Single image
result = predict_from_file(best_model, 'path/to/image.jpg', device)
print(f"{result['class']}: {result['confidence']:.2%}")

# Multiple images
image_paths = ['img1.jpg', 'img2.jpg']
visualize_predictions(best_model, image_paths, device)
```

## What Happens When You Run

### Jupyter Notebook Timeline:
1. **Minutes 0-1**: Data loading & visualization
2. **Minutes 1-3**: EDA (class distribution, sample images)
3. **Minutes 3-15**: Model training (4 models × 20 epochs)
4. **Minutes 15-18**: Evaluation & comparison
5. **Minutes 18-20**: Inference examples

### Expected Performance:
| Model | Accuracy |
|-------|----------|
| ResNet18 | ~92-96% |
| MobileNetV2 | ~88-94% |
| EfficientNet | ~93-97% |
| Custom CNN | ~85-92% |

## Troubleshooting

### "CUDA out of memory"
→ Reduce BATCH_SIZE to 16 (in notebook config section)

### "Dataset not found"
→ Ensure directory structure matches exactly (lowercase class names)

### "Module not found"
→ Run: `pip install -r requirements.txt`

### "Very slow training"
→ Use GPU (check: `torch.cuda.is_available()`)

## Next Steps

1. **Experiment**: Change `EPOCHS` or `LEARNING_RATE`
2. **Add Classes**: Modify `CLASS_NAMES` for custom datasets
3. **Fine-tune**: Uncomment frozen layer unfreezing in notebook
4. **Deploy**: Export best model and create API
5. **Ensemble**: Combine multiple models for better predictions

## More Info

- Full documentation: See [README.md](README.md)
- Notebook structure: See notebook comments
- Model details: See "Models Included" section in README

---

**Need Help?**
- Check README.md for detailed documentation
- Review notebook comments for explanations
- See troubleshooting section in README
