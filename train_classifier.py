import os, json, time, copy, numpy as np
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from torchvision import datasets, transforms, models

DATA_DIR = "data"
OUT_DIR  = "runs/classifier_resnet18"
BATCH    = 32
EPOCHS   = 12
LR       = 1e-3
IMG_SIZE = 224
SEED     = 42
DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"

torch.manual_seed(SEED)
np.random.seed(SEED)

train_tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ColorJitter(brightness=0.15, contrast=0.15),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
])
eval_tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
])

def make_loader(split, tfms, shuffle=False):
    ds = datasets.ImageFolder(os.path.join(DATA_DIR, split), transform=tfms)
    dl = torch.utils.data.DataLoader(ds, batch_size=BATCH, shuffle=shuffle, num_workers=2, pin_memory=True)
    return ds, dl

train_ds, train_dl = make_loader("train", train_tfms, shuffle=True)
val_ds,   val_dl   = make_loader("val",   eval_tfms,   shuffle=False)

class_names = train_ds.classes
num_classes = len(class_names)
os.makedirs(OUT_DIR, exist_ok=True)
with open(os.path.join(OUT_DIR, "classes.json"), "w") as f:
    json.dump(class_names, f, indent=2)

model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
for p in model.parameters():
    p.requires_grad = False
in_feats = model.fc.in_features
model.fc = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(in_feats, num_classes))
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)
scheduler = StepLR(optimizer, step_size=4, gamma=0.1)

def run_epoch(dataloader, train_mode: bool):
    if train_mode:
        model.train()
    else:
        model.eval()
    total, correct, running_loss = 0, 0, 0.0
    for imgs, labels in dataloader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        with torch.set_grad_enabled(train_mode):
            logits = model(imgs)
            loss = criterion(logits, labels)
            if train_mode:
                optimizer.zero_grad(); loss.backward(); optimizer.step()
        running_loss += loss.item() * imgs.size(0)
        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
    return running_loss / total, correct / total

best_wts = copy.deepcopy(model.state_dict()); best_acc = 0.0; history = []
for epoch in range(1, EPOCHS+1):
    t0 = time.time()
    tr_loss, tr_acc = run_epoch(train_dl, True)
    va_loss, va_acc = run_epoch(val_dl, False)
    scheduler.step()
    history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc, "val_loss": va_loss, "val_acc": va_acc})
    with open(os.path.join(OUT_DIR, "history.json"), "w") as f: json.dump(history, f, indent=2)
    if va_acc > best_acc:
        best_acc = va_acc; best_wts = copy.deepcopy(model.state_dict())
        torch.save(best_wts, os.path.join(OUT_DIR, "best_model.pt"))
    print(f"[{epoch:02d}] train_loss={tr_loss:.4f} acc={tr_acc:.3f} | val_loss={va_loss:.4f} acc={va_acc:.3f} | {time.time()-t0:.1f}s")
torch.save(model.state_dict(), os.path.join(OUT_DIR, "last_model.pt"))
model.load_state_dict(best_wts); torch.save(model.state_dict(), os.path.join(OUT_DIR, "best_model.pt"))
print(f"Best val acc: {best_acc:.3f}")
