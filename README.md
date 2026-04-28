# ImageSense

AI image classification tool supporting multiple deep learning architectures with visual confidence breakdowns.

## Features

- **Multiple models**: ResNet-50, EfficientNet-B0, MobileNet-V3
- **Top-5 predictions** with confidence scores and visual bar charts
- **Model comparison mode**: Run all architectures on the same image side-by-side
- **1000 ImageNet classes**: Animals, objects, vehicles, food, and more
- **Model caching**: Load once, classify many times efficiently

## How It Works

ImageSense wraps pretrained PyTorch vision models behind a clean Gradio interface. Images are preprocessed (resize, center crop, normalize) following ImageNet standards, then passed through the selected model. The softmax output gives calibrated probabilities across 1000 classes.

The comparison mode lets you see how different architectures interpret the same image, which is useful for understanding model behavior and confidence calibration.

## Available Models

| Model | Parameters | Strength |
|-------|-----------|----------|
| ResNet-50 | 25.6M | High accuracy, robust baseline |
| EfficientNet-B0 | 5.3M | Best accuracy-to-size ratio |
| MobileNet-V3 | 2.5M | Fast inference, mobile-ready |

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Web Interface
```bash
python app.py
# Opens at http://localhost:7862
```

### Python API
```python
from PIL import Image
from app import classify_image

image = Image.open("photo.jpg")
result = classify_image(image, model_name="ResNet-50", top_k=5)

for pred in result["predictions"]:
    print(f"{pred['label']}: {pred['confidence']}%")
```

## Tech Stack

- Python 3.10+
- PyTorch + TorchVision
- Gradio
- Matplotlib
- PIL/Pillow

## Author

Ines Aouissaoui
