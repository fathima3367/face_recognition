import os
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import classification_report
from PIL import Image
import numpy as np

# Paths
train_dir = r"C:\Users\fma79\Desktop\faceee\dataset\train"
test_dir = r"C:\Users\fma79\Desktop\faceee\dataset\test"
model_save_path = r"saved_models/resnet_face.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Face detection using OpenCV
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Custom dataset
class FaceDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.images = []
        self.labels = []
        self.transform = transform
        self.classes = sorted(os.listdir(root_dir))
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}
        
        for cls in self.classes:
            cls_path = os.path.join(root_dir, cls)
            for img_name in os.listdir(cls_path):
                self.images.append(os.path.join(cls_path, img_name))
                self.labels.append(self.class_to_idx[cls])
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        img = cv2.imread(img_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        
        # Crop first detected face
        if len(faces) > 0:
            x, y, w, h = faces[0]
            img = img[y:y+h, x:x+w]
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)
        
        if self.transform:
            img = self.transform(img)
        return img, label

# Stronger augmentation with correct ordering
transform = transforms.Compose([
    # PIL-based transforms first
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.1),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
    transforms.RandomAffine(degrees=0, translate=(0.1,0.1), scale=(0.8,1.2), shear=10),
    transforms.RandomPerspective(distortion_scale=0.2, p=0.2),

    # Convert to tensor
    transforms.ToTensor(),

    # Tensor-based transforms
    transforms.RandomErasing(p=0.1),
])

# Datasets & loaders
train_dataset = FaceDataset(train_dir, transform=transform)
test_dataset = FaceDataset(test_dir, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

# Model
num_classes = len(train_dataset.classes)
model = models.resnet18(pretrained=True)
model.fc = nn.Linear(model.fc.in_features, num_classes)
model = model.to(device)

# Loss and optimizer
class_counts = [0] * num_classes
for label in train_dataset.labels:
    class_counts[label] += 1

weights = 1.0 / torch.tensor(class_counts, dtype=torch.float)
weights = weights / weights.sum()  # normalize (optional)
weights = weights.to(device)
criterion = nn.CrossEntropyLoss(weight=weights)


optimizer = optim.Adam(model.parameters(), lr=0.0001)

# Training
epochs = 20
best_acc = 0.0  # save best model based on test accuracy

for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * imgs.size(0)
    
    epoch_loss = running_loss / len(train_loader.dataset)
    print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss:.4f}")

    # Evaluate on test set for this epoch
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            _, preds = torch.max(outputs, 1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
    
    from sklearn.metrics import accuracy_score
    acc = accuracy_score(y_true, y_pred)
    print(f"Validation Accuracy: {acc:.4f}")
    
    # Save best model
    if acc > best_acc:
        best_acc = acc
        os.makedirs("saved_models", exist_ok=True)
        torch.save(model.state_dict(), model_save_path)
        print(f"Best model saved with accuracy: {best_acc:.4f}")

# Final evaluation
print("\nFinal Classification Report on Test Set:\n")
print(classification_report(y_true, y_pred, target_names=train_dataset.classes))