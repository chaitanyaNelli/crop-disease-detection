# Crop Disease Detection AI

Upload a crop leaf photo and the AI detects the disease with a confidence score.
Built with PyTorch (ResNet-18 transfer learning) + FastAPI.

## How to run

1. Install libraries:
   ```
   pip install -r requirements.txt
   ```
2. Download the PlantVillage dataset from Kaggle and arrange it as:
   ```
   data/train/<class_name>/*.jpg
   data/val/<class_name>/*.jpg
   ```
3. Train the model:
   ```
   python train.py
   ```
4. Start the app:
   ```
   uvicorn app:app --reload
   ```
5. Open http://127.0.0.1:8000 in your browser.

## Tech stack
Python, PyTorch, TorchVision, FastAPI, HTML/CSS/JavaScript
