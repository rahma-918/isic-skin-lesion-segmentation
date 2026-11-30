import torch
import torch.nn as nn

# 1. Le bloc de base (Double Convolution)
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

# 2. Le Modèle U-Net complet
class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()
        # Encodeur (réduit la taille)
        self.down1 = DoubleConv(in_channels, 64)
        self.down2 = DoubleConv(64, 128)
        self.down3 = DoubleConv(128, 256)
        self.down4 = DoubleConv(256, 512)
        self.pool = nn.MaxPool2d(2)
        
        # Décodeur (remonte la taille)
        self.up1 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv1 = DoubleConv(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv2 = DoubleConv(256, 128)
        self.up3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv3 = DoubleConv(128, 64)
        
        # Couche finale (renvoie 1 seul canal : la lésion)
        self.out = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x):
        # Partie descente (Encodeur)
        x1 = self.down1(x)
        x2 = self.down2(self.pool(x1))
        x3 = self.down3(self.pool(x2))
        x4 = self.down4(self.pool(x3))
        
        # Partie montée (Décodeur avec Skip Connections)
        x = self.up1(x4)
        x = torch.cat([x3, x], dim=1) # Skip connection
        x = self.conv1(x)
        
        x = self.up2(x)
        x = torch.cat([x2, x], dim=1) # Skip connection
        x = self.conv2(x)
        
        x = self.up3(x)
        x = torch.cat([x1, x], dim=1) # Skip connection
        x = self.conv3(x)
        
        return self.out(x)

print("✅ Modèle U-Net créé avec succès dans src/models.py !")
