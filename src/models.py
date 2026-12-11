import torch
import torch.nn as nn
from torchvision import models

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

# 3. U-Net avec encodeur ResNet (18 ou 34)
class ResNetUNet(nn.Module):
    def __init__(self, backbone="resnet34", out_channels=1, pretrained=True):
        super().__init__()
        builder, weights = {
            "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
            "resnet34": (models.resnet34, models.ResNet34_Weights.IMAGENET1K_V1),
        }[backbone]
        resnet = builder(weights=weights if pretrained else None)

        # Encodeur (tailles pour une entrée 3 x 256 x 256)
        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)  # 64 x 128 x 128
        self.pool = resnet.maxpool                                        # 64 x 64 x 64
        self.layer1 = resnet.layer1                                       # 64 x 64 x 64
        self.layer2 = resnet.layer2                                       # 128 x 32 x 32
        self.layer3 = resnet.layer3                                       # 256 x 16 x 16
        self.layer4 = resnet.layer4                                       # 512 x 8 x 8

        # Décodeur
        self.up1 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv1 = DoubleConv(256 + 256, 256)                           # 256 x 16 x 16
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv2 = DoubleConv(128 + 128, 128)                           # 128 x 32 x 32
        self.up3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv3 = DoubleConv(64 + 64, 64)                              # 64 x 64 x 64
        self.up4 = nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2)
        self.conv4 = DoubleConv(64 + 64, 64)                              # 64 x 128 x 128
        self.up5 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.conv5 = DoubleConv(32, 32)                                   # 32 x 256 x 256
        self.out = nn.Conv2d(32, out_channels, kernel_size=1)             # 1 x 256 x 256

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.layer1(self.pool(s0))
        s2 = self.layer2(s1)
        s3 = self.layer3(s2)
        x = self.layer4(s3)

        x = self.conv1(torch.cat([s3, self.up1(x)], dim=1))
        x = self.conv2(torch.cat([s2, self.up2(x)], dim=1))
        x = self.conv3(torch.cat([s1, self.up3(x)], dim=1))
        x = self.conv4(torch.cat([s0, self.up4(x)], dim=1))
        x = self.conv5(self.up5(x))
        return self.out(x)


def build_model(name, pretrained=True):
    if name == "unet":
        return UNet()
    return ResNetUNet(name, pretrained=pretrained)
