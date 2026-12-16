"""FastAPI backend: upload a leaf photo, get disease + confidence."""
import io
import json
import torch
import torch.nn as nn
from fastapi import FastAPI, UploadFile
from fastapi.responses import FileResponse
from PIL import Image
from torchvision import models, transforms

app = FastAPI(title="Crop Disease Detection")

with open("classes.json") as f:
    CLASSES = json.load(f)

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
model.load_state_dict(torch.load("model.pth", map_location="cpu"))
model.eval()

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


@app.get("/")
def home():
    return FileResponse("index.html")


@app.post("/predict")
async def predict(file: UploadFile):
    img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    x = tf(img).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    conf, idx = probs.max(0)
    return {"disease": CLASSES[idx.item()], "confidence": round(conf.item() * 100, 2)}
