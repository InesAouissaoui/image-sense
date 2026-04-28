"""
ImageSense - AI Image Classification Tool
Built by Ines Aouissaoui

Classifies images using pretrained deep learning models.
Supports multiple model architectures (ResNet, EfficientNet, ViT)
and provides top-5 predictions with confidence scores.
"""

import gradio as gr
import torch
from torchvision import transforms, models
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import json
import urllib.request
import os

# Download ImageNet class labels
LABELS_URL = "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json"
LABELS_PATH = "imagenet_labels.json"

if not os.path.exists(LABELS_PATH):
    urllib.request.urlretrieve(LABELS_URL, LABELS_PATH)

with open(LABELS_PATH) as f:
    IMAGENET_LABELS = json.load(f)

# Available models
MODEL_REGISTRY = {
    "ResNet-50": {
        "loader": lambda: models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2),
        "description": "Classic deep residual network, 50 layers"
    },
    "EfficientNet-B0": {
        "loader": lambda: models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1),
        "description": "Efficient compound-scaled CNN"
    },
    "MobileNet-V3": {
        "loader": lambda: models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1),
        "description": "Lightweight model optimized for mobile"
    },
}

# Image preprocessing pipeline
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

# Cache for loaded models
_model_cache = {}


def get_model(model_name: str):
    """Load and cache a model."""
    if model_name not in _model_cache:
        model = MODEL_REGISTRY[model_name]["loader"]()
        model.eval()
        _model_cache[model_name] = model
    return _model_cache[model_name]


def classify_image(image: Image.Image, model_name: str = "ResNet-50", top_k: int = 5) -> dict:
    """
    Classify an image using the selected model.
    
    Args:
        image: PIL Image to classify
        model_name: Which pretrained model to use
        top_k: Number of top predictions to return
    
    Returns:
        dict with predictions list and model info
    """
    if image is None:
        return None

    # Ensure RGB
    if image.mode != "RGB":
        image = image.convert("RGB")

    # Preprocess
    input_tensor = preprocess(image).unsqueeze(0)

    # Inference
    model = get_model(model_name)
    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.nn.functional.softmax(output[0], dim=0)

    # Get top-k predictions
    top_probs, top_indices = torch.topk(probabilities, top_k)

    predictions = []
    for prob, idx in zip(top_probs, top_indices):
        predictions.append({
            "label": IMAGENET_LABELS[idx.item()],
            "confidence": round(prob.item() * 100, 2)
        })

    return {
        "predictions": predictions,
        "model": model_name,
        "model_description": MODEL_REGISTRY[model_name]["description"]
    }


def create_predictions_chart(predictions: list) -> plt.Figure:
    """Create a horizontal bar chart of prediction confidences."""
    fig, ax = plt.subplots(figsize=(8, 3))
    fig.patch.set_facecolor("#09090b")
    ax.set_facecolor("#09090b")

    labels = [p["label"].title() for p in reversed(predictions)]
    values = [p["confidence"] for p in reversed(predictions)]
    
    # Gradient colors from dim to bright
    colors = ["#134e4a", "#14b8a6", "#2dd4bf", "#5eead4", "#6ee7b7"]
    colors = list(reversed(colors[:len(values)]))

    bars = ax.barh(range(len(labels)), values, color=colors, height=0.5, edgecolor="none")

    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=10, color="#fafafa", fontweight="500")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Confidence (%)", fontsize=9, color="#a1a1aa")
    ax.tick_params(colors="#a1a1aa", labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color("#27272a")
    ax.spines["left"].set_color("#27272a")

    for bar, val in zip(bars, values):
        if val > 3:
            ax.text(bar.get_width() - 1.5, bar.get_y() + bar.get_height() / 2,
                    f"{val}%", ha="right", va="center", fontsize=9,
                    color="white", fontweight="bold")

    plt.tight_layout()
    return fig


def process(image, model_name):
    """Gradio interface handler."""
    if image is None:
        return "Upload an image to classify", None, ""

    result = classify_image(image, model_name)
    if not result:
        return "Could not process image", None, ""

    # Format text output
    top = result["predictions"][0]
    label_text = f"{top['label'].title()} ({top['confidence']}%)"
    
    # Create chart
    chart = create_predictions_chart(result["predictions"])
    
    # Model info
    info = f"Model: {result['model']} | {result['model_description']}"

    return label_text, chart, info


def compare_models(image):
    """Run all models on the same image and compare results."""
    if image is None:
        return "Upload an image first", None

    comparison_data = []
    for model_name in MODEL_REGISTRY:
        result = classify_image(image, model_name, top_k=3)
        if result:
            top = result["predictions"][0]
            comparison_data.append({
                "Model": model_name,
                "Top Prediction": top["label"].title(),
                "Confidence": f"{top['confidence']}%",
                "#2": result["predictions"][1]["label"].title(),
                "#3": result["predictions"][2]["label"].title(),
            })

    import pandas as pd
    df = pd.DataFrame(comparison_data)
    
    summary = " | ".join(
        [f"{d['Model']}: {d['Top Prediction']} ({d['Confidence']})" for d in comparison_data]
    )
    
    return summary, df


# Build Gradio UI
with gr.Blocks(
    title="ImageSense",
    theme=gr.themes.Base(
        primary_hue="emerald",
        neutral_hue="zinc",
    ),
    css="""
    .gradio-container { max-width: 900px !important; }
    footer { display: none !important; }
    """
) as app:
    gr.Markdown("# ImageSense")
    gr.Markdown("*Deep learning image classification with multiple model architectures*")

    with gr.Tabs():
        with gr.Tab("Classify"):
            with gr.Row():
                with gr.Column():
                    image_input = gr.Image(type="pil", label="Upload Image")
                    model_select = gr.Dropdown(
                        choices=list(MODEL_REGISTRY.keys()),
                        value="ResNet-50",
                        label="Select Model"
                    )
                    classify_btn = gr.Button("Classify", variant="primary", size="lg")

                with gr.Column():
                    result_label = gr.Textbox(label="Prediction", interactive=False)
                    result_chart = gr.Plot(label="Top 5 Predictions")
                    model_info = gr.Textbox(label="Model Info", interactive=False)

            classify_btn.click(
                fn=process,
                inputs=[image_input, model_select],
                outputs=[result_label, result_chart, model_info]
            )

        with gr.Tab("Compare Models"):
            gr.Markdown("*Run all models on the same image and compare their predictions*")
            compare_image = gr.Image(type="pil", label="Upload Image")
            compare_btn = gr.Button("Compare All Models", variant="primary")
            compare_summary = gr.Textbox(label="Summary", interactive=False)
            compare_table = gr.DataFrame(label="Detailed Comparison")

            compare_btn.click(
                fn=compare_models,
                inputs=[compare_image],
                outputs=[compare_summary, compare_table]
            )

    gr.Markdown("---")
    gr.Markdown("*Trained on ImageNet (1000 classes). Upload any photo to see what AI sees.*")

if __name__ == "__main__":
    app.launch(server_name="127.0.0.1", server_port=7862, share=True)
