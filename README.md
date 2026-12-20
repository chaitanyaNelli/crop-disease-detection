# Crop Disease Detection AI

Upload a crop leaf photo and the AI detects the disease with a confidence score.

Built with **TensorFlow / Keras (MobileNetV2 transfer learning)** and a Gradio web interface for real-time use.

## Results

- **Validation accuracy: 82.77%**
- Dataset: PlantVillage
- Classes: 38 crop disease / healthy classes
- Input: 224 × 224 leaf image
- Output: Top-3 predictions with confidence scores

## Tech stack

Python, TensorFlow, Keras, MobileNetV2, Gradio, NumPy

## How it works

1. A leaf photo is resized to 224 × 224 and normalized.
2. The MobileNetV2 transfer-learning model, fine-tuned on PlantVillage, predicts across 38 classes.
3. The app returns the most likely disease (or healthy) labels with confidence scores.

## Run locally

```bash
pip install tensorflow gradio numpy
python app.py
```

> The trained model file (`crop_disease_model.keras`) and `classes.json` are used by the deployed Gradio app.

## Author

Nelli Chaitanya — B.Tech, Artificial Intelligence & Machine Learning, Mohan Babu University (Class of 2027)
