import torch
import torch.optim as optim
from tqdm import tqdm
from src.dataset import get_loaders
from src.models import UNet
from src.losses import BCEDiceLoss
from src.metrics import calculate_dice, calculate_iou
import os

# 1. Configuration
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 5 # On fait 5 époques pour tester
LR = 1e-4
BATCH_SIZE = 16
ROOT_DIR = "." # Le dossier où il y a 'train', 'val', 'test'

def train():
    print(f"Entraînement sur : {DEVICE}")
    
    # 2. Préparation des données
    train_loader, val_loader, _ = get_loaders(ROOT_DIR, batch_size=BATCH_SIZE)
    
    # 3. Initialisation du modèle, de la perte et de l'optimiseur
    model = UNet().to(DEVICE)
    criterion = BCEDiceLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    
    best_dice = 0.0
    
    # 4. La Boucle d'entraînement
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        
        # Barre de progression pour voir où on en est
        loop = tqdm(train_loader, leave=True, desc=f"Epoch {epoch+1}/{EPOCHS}")
        
        for images, masks in loop:
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)
            
            # Forward pass (Prédiction)
            predictions = model(images)
            loss = criterion(predictions, masks)
            
            # Backward pass (Correction)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            loop.set_postfix(loss=loss.item())
            
        # 5. Validation (On teste sur les images de validation)
        model.eval()
        val_dice = 0.0
        val_iou = 0.0
        
        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(DEVICE)
                masks = masks.to(DEVICE)
                predictions = model(images)
                
                val_dice += calculate_dice(predictions, masks)
                val_iou += calculate_iou(predictions, masks)
                
        avg_dice = val_dice / len(val_loader)
        avg_iou = val_iou / len(val_loader)
        
        print(f"Fin Epoch {epoch+1} | Loss: {train_loss/len(train_loader):.4f} | Val Dice: {avg_dice:.4f} | Val IoU: {avg_iou:.4f}")
        
        # Sauvegarde du meilleur modèle
        if avg_dice > best_dice:
            best_dice = avg_dice
            torch.save(model.state_dict(), "best_unet.pth")
            print("✅ Nouveau meilleur modèle sauvegardé !")

if __name__ == "__main__":
    train()
