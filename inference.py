import json, sys, torch
from PIL import Image
from torchvision import transforms, models
import torch.nn as nn

CKPT = "runs/classifier_resnet18/best_model.pt"
CLASSES = "runs/classifier_resnet18/classes.json"
IMG    = sys.argv[1]

IMG_SIZE = 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

with open(CLASSES) as f:
    classes = json.load(f)

model = models.resnet18(weights=None)
in_feats = model.fc.in_features
model.fc = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(in_feats, len(classes)))
model.load_state_dict(torch.load(CKPT, map_location=DEVICE))
model = model.eval().to(DEVICE)

tfm = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
])

img = Image.open(IMG).convert("RGB")
x = tfm(img).unsqueeze(0).to(DEVICE)
with torch.no_grad():
    probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()
top = probs.argmax()
print(f"Predicción: {classes[top]} (conf {probs[top]:.2f})")
