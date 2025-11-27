import kagglehub

path = kagglehub.dataset_download("programmer3/student-concentration-image-dataset")
print("Dataset baixado em:", path)

import shutil
from pathlib import Path

SRC = Path("/kaggle/input/student-concentration-image-dataset")
DST = Path("/content/data")

# Copia TUDO
shutil.copytree(SRC, DST, dirs_exist_ok=True)

print("Copiado para:", DST)
print("Subpastas encontradas:", list(DST.iterdir()))


import os
import pandas as pd

ROOT = "/kaggle/input/student-concentration-image-dataset/Student Dataset/Student-engagement-dataset"

rows = []

def get_label_from_folder(folder):
    folder = folder.upper()

    if "T" in folder:   # towards camera
        return 1
    else:
        return 0

for root, dirs, files in os.walk(ROOT):
    folder = os.path.basename(root)
    label = get_label_from_folder(folder)

    for f in files:
        if f.lower().endswith(".jpg"):
            img_path = os.path.join(root, f)
            rows.append([img_path, label, folder])

df = pd.DataFrame(rows, columns=["image", "label", "folder"])
df.to_csv("/content/labels.csv", index=False)

print("TOTAL DE AMOSTRAS:", len(df))
df.head()


import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

class ImageDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        img = Image.open(row["image"]).convert("RGB")
        label = int(row["label"])

        if self.transform:
            img = self.transform(img)

        return img, label

transform = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor()
])

dataset = ImageDataset(df, transform)
dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

print("Dataset tamanho:", len(dataset))


import torch.nn as nn

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32*32*32, 64), nn.ReLU(),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.net(x)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = CNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)


epochs = 5

for epoch in range(epochs):
    total, correct = 0, 0

    for imgs, labels in dataloader:
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        out = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()

        preds = out.argmax(1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    print(f"Epoch {epoch+1}: Accuracy = {correct/total*100:.2f}%")
