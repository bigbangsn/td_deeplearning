import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import transforms, datasets
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import os
import csv
import multiprocessing
import time


# ==========================================================
# Définition des chemins
# ==========================================================
DATA_PATH = "donnees/train/"
EXPERIMENTS_DIR = "./experiments"
MODEL_NAME = "cnn_custom"
MODEL_DIR = os.path.join(EXPERIMENTS_DIR, MODEL_NAME)
SAVE_PATH = MODEL_DIR  # Pour compatibilité avec le code existant
LOG_FILE = os.path.join(SAVE_PATH, "training_log.csv")

# ==========================================================
# Transformations d'images
# ==========================================================
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5],
                         std=[0.5, 0.5, 0.5])
])

# ==========================================================
# Modèle CNN
# ==========================================================
class CNNModel(nn.Module):
    def __init__(self, input_shape=(3, 128, 128), num_classes=2):
        super(CNNModel, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)

        with torch.no_grad():
            dummy_input = torch.zeros(1, *input_shape)
            out = self._forward_conv(dummy_input)
            n_features = out.view(1, -1).shape[1]

        self.fc1 = nn.Linear(n_features, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def _forward_conv(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        return x

    def forward(self, x):
        x = self._forward_conv(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# ==========================================================
# Programme principal
# ==========================================================
if __name__ == '__main__':
    multiprocessing.freeze_support()
    # Création des répertoires nécessaires
    os.makedirs(EXPERIMENTS_DIR, exist_ok=True)
    os.makedirs(SAVE_PATH, exist_ok=True)

    # Chargement du dataset et séparation train/val
    dataset = datasets.ImageFolder(root=DATA_PATH, transform=transform)
    total_size = len(dataset)
    val_size = int(0.2 * total_size)
    train_size = total_size - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    # Optimisation des DataLoaders avec pin_memory pour accélérer les transferts GPU
    train_loader = DataLoader(
        train_dataset, 
        batch_size=32, 
        shuffle=True, 
        num_workers=4,  # Augmentation du nombre de workers
        pin_memory=True,  # Accélère les transferts vers le GPU
        prefetch_factor=2  # Préchargement des données
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=64,  # Batch size plus grand pour la validation
        shuffle=False, 
        num_workers=4,
        pin_memory=True,
        prefetch_factor=2
    )

    print(f"Total d'images : {total_size}")
    print(f"Train : {train_size}, Validation : {val_size}")
    print(f"Classes détectées : {dataset.classes}")

    # Préparation du modèle
    device = torch.device("cuda")
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNNModel().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Fichier CSV de log
    with open(LOG_FILE, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", "train_accuracy", "val_accuracy"])

    # Boucle d'entraînement
    num_epochs = 20
    for epoch in range(num_epochs):
        epoch_start_time = time.time()
        
        # Phase d'entraînement avec calcul de précision intégré
        running_loss = 0.0
        train_correct = 0
        train_total = 0
        model.train()

        progress_bar = tqdm(train_loader, desc=f"Époque {epoch+1}/{num_epochs}", leave=False)

        for images, labels in progress_bar:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            # Calcul de la précision pendant l'entraînement
            _, predicted = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            running_loss += loss.item()
            progress_bar.set_postfix({
                'loss': f"{running_loss / len(progress_bar):.4f}",
                'acc': f"{100 * train_correct / train_total:.2f}%"
            })

        train_loss = running_loss / len(train_loader)
        train_acc = 100 * train_correct / train_total
        
        # Phase de validation avec calcul de précision intégré
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        model.eval()
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                # Calcul de la précision pendant la validation
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                
        val_loss /= len(val_loader)
        val_acc = 100 * val_correct / val_total
        
        epoch_time = time.time() - epoch_start_time

        print(f"Époque [{epoch+1}/{num_epochs}] - Train Loss: {train_loss:.4f}, "
              f"Val Loss: {val_loss:.4f}, Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%, "
              f"Temps: {epoch_time:.2f}s")

        # Enregistrement des résultats
        with open(LOG_FILE, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch+1, train_loss, val_loss, train_acc, val_acc])

        # Sauvegarde du modèle
        checkpoint = {
            'epoch': epoch + 1,
            'model_state': model.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'train_accuracy': train_acc,
            'val_accuracy': val_acc
        }
        torch.save(checkpoint, os.path.join(SAVE_PATH, f"checkpoint_epoch_{epoch+1}.pth"))

    print("Entraînement terminé.")
    print(f"Résultats enregistrés dans : {LOG_FILE}")

    # Sauvegarde finale du modèle
    torch.save(model.state_dict(), os.path.join(SAVE_PATH, "model_cats_dogs_final.pth"))
    print(f"Modèle final sauvegardé dans : {SAVE_PATH}/model_cats_dogs_final.pth")
