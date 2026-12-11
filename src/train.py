import argparse
import csv
import random

import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm

from src.dataset import get_loaders
from src.models import build_model
from src.losses import BCEDiceLoss
from src.metrics import calculate_dice, calculate_iou

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LR = 1e-4
BATCH_SIZE = 16
ROOT_DIR = "."   # dossier contenant train/, val/, test/


def train(model_name, epochs):
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    print(f"Modèle : {model_name} | Entraînement sur : {DEVICE}")

    train_loader, val_loader, _ = get_loaders(ROOT_DIR, batch_size=BATCH_SIZE)
    model = build_model(model_name).to(DEVICE)
    criterion = BCEDiceLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    best_dice, history = 0.0, []
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        loop = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")
        for images, masks in loop:
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            loss = criterion(model(images), masks)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        model.eval()
        val_dice = val_iou = 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(DEVICE), masks.to(DEVICE)
                preds = model(images)
                val_dice += calculate_dice(preds, masks)
                val_iou += calculate_iou(preds, masks)

        row = dict(epoch=epoch, loss=train_loss / len(train_loader),
                   val_dice=val_dice / len(val_loader), val_iou=val_iou / len(val_loader))
        history.append(row)
        print(f"Loss: {row['loss']:.4f} | Val Dice: {row['val_dice']:.4f} | Val IoU: {row['val_iou']:.4f}")

        with open(f"history_{model_name}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            writer.writeheader()
            writer.writerows(history)

        if row["val_dice"] > best_dice:
            best_dice = row["val_dice"]
            torch.save(model.state_dict(), f"best_{model_name}.pth")
            print("✅ Nouveau meilleur modèle sauvegardé !")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["unet", "resnet18", "resnet34"], default="unet")
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    train(args.model, args.epochs)
