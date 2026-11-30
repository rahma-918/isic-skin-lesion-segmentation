import os
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

SIZE = 256
NORM = dict(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))

train_tf = A.Compose([
    A.Resize(SIZE, SIZE),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05, p=0.5),
    A.Normalize(**NORM),
    ToTensorV2(),
])

val_tf = A.Compose([
    A.Resize(SIZE, SIZE),
    A.Normalize(**NORM),
    ToTensorV2(),
])


class ISICDataset(Dataset):
    def __init__(self, root, split, transform=None):
        self.img_dir = os.path.join(root, split, "images")
        self.mask_dir = os.path.join(root, split, "masks")
        self.names = sorted(f for f in os.listdir(self.img_dir) if f.endswith(".jpg"))
        self.transform = transform

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        img = cv2.cvtColor(cv2.imread(os.path.join(self.img_dir, name)), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(os.path.join(self.mask_dir, name.replace(".jpg", ".png")),
                          cv2.IMREAD_GRAYSCALE)
        mask = (mask > 127).astype("float32")          # 0/1

        if self.transform:
            out = self.transform(image=img, mask=mask)
            img, mask = out["image"], out["mask"]

        return img, mask.unsqueeze(0)                  # (3,H,W), (1,H,W)
def get_loaders(root, batch_size=16, num_workers=2):
    train = ISICDataset(root, "train", train_tf)
    val = ISICDataset(root, "val", val_tf)
    test = ISICDataset(root, "test", val_tf)
    return (
        DataLoader(train, batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=True),
        DataLoader(val, batch_size, shuffle=False, num_workers=num_workers, pin_memory=True),
        DataLoader(test, batch_size, shuffle=False, num_workers=num_workers, pin_memory=True),
    ) 
