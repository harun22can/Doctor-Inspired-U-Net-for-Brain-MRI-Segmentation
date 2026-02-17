import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import matplotlib.pyplot as plt

from model.unet import UNet


# =========================
# AYARLAR
# =========================
IMAGE_DIR = "data/images"
MASK_DIR  = "data/masks"

IMG_SIZE = 96
BATCH_SIZE = 4
EPOCHS = 30
MAX_SAMPLES = 200

LR = 1e-4
VAL_RATIO = 0.2
PATIENCE = 5

TEST_MRI_PATH = "test_mri.jpg"


# =========================
# DATASET
# =========================
class BrainDataset(Dataset):
    def __init__(self, image_dir, mask_dir, img_size=96, max_samples=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.img_size = img_size

        all_images = sorted([f for f in os.listdir(image_dir) if f.endswith(".tif")])

        if max_samples:
            all_images = all_images[:max_samples]

        self.images = all_images

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        mask_name = img_name.replace(".tif", "_mask.tif")

        img_path = os.path.join(self.image_dir, img_name)
        mask_path = os.path.join(self.mask_dir, mask_name)

        image = cv2.imread(img_path, cv2.IMREAD_COLOR)
        mask  = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        image = cv2.resize(image, (self.img_size, self.img_size))
        mask  = cv2.resize(mask, (self.img_size, self.img_size))

        image = image.astype(np.float32) / 255.0
        image = np.transpose(image, (2, 0, 1))

        mask = (mask > 127).astype(np.float32)
        mask = np.expand_dims(mask, axis=0)

        return torch.tensor(image), torch.tensor(mask)


# =========================
# DICE METRİĞİ (Doğru)
# =========================
def dice_score(pred, target, smooth=1e-6):
    pred = torch.sigmoid(pred)
    pred = (pred > 0.5).float()

    intersection = (pred * target).sum(dim=(1,2,3))
    union = pred.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3))

    dice = (2 * intersection + smooth) / (union + smooth)
    return dice.mean()


# =========================
# TEST FONKSİYONU
# =========================
def test_model(model_path, test_image_path, device):

    model = UNet(in_channels=3, out_channels=1).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    image = cv2.imread(test_image_path, cv2.IMREAD_COLOR)
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    original = image.copy()

    image = image.astype(np.float32) / 255.0
    image = np.transpose(image, (2, 0, 1))
    image = np.expand_dims(image, axis=0)

    image = torch.tensor(image).to(device)

    with torch.no_grad():
        output = model(image)
        output = torch.sigmoid(output)
        output = (output > 0.5).float()

    mask = output.cpu().numpy()[0, 0]

    plt.figure(figsize=(12,4))
    plt.subplot(1,3,1)
    plt.title("Original")
    plt.imshow(original)

    plt.subplot(1,3,2)
    plt.title("Predicted Mask")
    plt.imshow(mask, cmap="gray")

    plt.subplot(1,3,3)
    plt.title("Overlay")
    plt.imshow(original)
    plt.imshow(mask, cmap="jet", alpha=0.5)

    plt.show()


# =========================
# ANA FONKSİYON
# =========================
def main():

    dataset = BrainDataset(IMAGE_DIR, MASK_DIR, IMG_SIZE, MAX_SAMPLES)

    val_size = int(len(dataset) * VAL_RATIO)
    train_size = len(dataset) - val_size

    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Cihaz:", device)

    model = UNet(in_channels=3, out_channels=1).to(device)

    bce = nn.BCEWithLogitsLoss()

    optimizer = optim.AdamW(model.parameters(), lr=LR)

    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(EPOCHS):

        # ---- TRAIN ----
        model.train()
        train_loss = 0
        train_dice = 0

        for images, masks in train_loader:
            images = images.to(device)
            masks  = masks.to(device)

            outputs = model(images)

            loss = bce(outputs, masks)
            dice = dice_score(outputs, masks)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_dice += dice.item()

        train_loss /= len(train_loader)
        train_dice /= len(train_loader)

        # ---- VALIDATION ----
        model.eval()
        val_loss = 0
        val_dice = 0

        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device)
                masks  = masks.to(device)

                outputs = model(images)

                loss = bce(outputs, masks)
                dice = dice_score(outputs, masks)

                val_loss += loss.item()
                val_dice += dice.item()

        val_loss /= len(val_loader)
        val_dice /= len(val_loader)

        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        print(f"Train | Loss: {train_loss:.4f} | Dice: {train_dice:.4f}")
        print(f"Val   | Loss: {val_loss:.4f} | Dice: {val_dice:.4f}")

        # ---- Early Stopping ----
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), "best_model.pth")
        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            print("Early stopping tetiklendi.")
            break

    print("Eğitim tamamlandı.")

    # ---- TEST ----
    test_model("best_model.pth", TEST_MRI_PATH, device)


if __name__ == "__main__":
    main()
