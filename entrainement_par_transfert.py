import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, datasets, models
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import os
import csv
import multiprocessing
import time

# ==========================================================
# OPTIMISATIONS APPORTÉES
# ==========================================================
# 1. Optimisation des DataLoaders:
#    - Augmentation du nombre de workers (4 au lieu de 2)
#    - Utilisation de pin_memory=True pour accélérer les transferts vers le GPU
#    - Ajout de prefetch_factor pour précharger les données
#    - Batch size plus grand pour la validation (64 au lieu de 32)
#
# 2. Optimisation du calcul des métriques:
#    - Calcul de la précision pendant les passes d'entraînement et de validation
#    - Élimination des passes supplémentaires à travers les datasets
#    - Suppression de la fonction compute_accuracy séparée
#
# 3. Ajout de mesure de temps pour suivre les améliorations de performance
#
# Ces optimisations permettent de réduire considérablement le temps d'entraînement
# en évitant de parcourir les datasets plusieurs fois pour calculer les métriques.

# ==========================================================
# Paramètres généraux
# ==========================================================
DATA_PATH = "donnees/train/"
EXPERIMENTS_DIR = "./experiments"
BATCH_SIZE = 32
NUM_EPOCHS = 10
LEARNING_RATE = 1e-4
VAL_SPLIT = 0.2
NUM_CLASSES = 2  # chiens / chats

# ==========================================================
# Transformations (standard ImageNet)
# ==========================================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])


# ==========================================================
# Fonction pour charger et adapter un modèle de transfert
# ==========================================================
def load_transfer_model(model_name, num_classes):
    if model_name == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        for param in model.parameters():
            param.requires_grad = False
        num_features = model.fc.in_features
        model.fc = nn.Linear(num_features, num_classes)

    elif model_name == "mobilenetv2":
        model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        for param in model.parameters():
            param.requires_grad = False
        num_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(num_features, num_classes)

    elif model_name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        for param in model.parameters():
            param.requires_grad = False
        num_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(num_features, num_classes)

    else:
        raise ValueError(f"Modèle {model_name} non supporté.")

    return model

# ==========================================================
# Programme principal
# ==========================================================
if __name__ == "__main__":
    multiprocessing.freeze_support()
    # Création du répertoire d'expériences
    os.makedirs(EXPERIMENTS_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Chargement dataset et split
    dataset = datasets.ImageFolder(root=DATA_PATH, transform=transform)
    total_size = len(dataset)
    val_size = int(VAL_SPLIT * total_size)
    train_size = total_size - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    # Optimisation des DataLoaders avec pin_memory pour accélérer les transferts GPU
    train_loader = DataLoader(
        train_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        num_workers=4,  # Augmentation du nombre de workers
        pin_memory=True,  # Accélère les transferts vers le GPU
        prefetch_factor=2  # Préchargement des données
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=BATCH_SIZE*2,  # Batch size plus grand pour la validation
        shuffle=False, 
        num_workers=4,
        pin_memory=True,
        prefetch_factor=2
    )

    print(f"Total images : {total_size}")
    print(f"Train : {train_size}, Validation : {val_size}")
    print(f"Classes : {dataset.classes}")

    # ==========================================================
    # Liste des modèles à entraîner
    # ==========================================================
    model_names = ["resnet18", "mobilenetv2", "efficientnet_b0"]

    for model_name in model_names:
        print(f"\n=== Entraînement du modèle : {model_name.upper()} ===")

        # Création du dossier pour cette expérience
        MODEL_DIR = os.path.join(EXPERIMENTS_DIR, model_name)
        os.makedirs(MODEL_DIR, exist_ok=True)
        LOG_FILE = os.path.join(MODEL_DIR, "training_log.csv")

        # Chargement du modèle
        model = load_transfer_model(model_name, NUM_CLASSES).to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE)

        # Fichier de log CSV
        with open(LOG_FILE, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "val_loss", "train_accuracy", "val_accuracy"])

        # Boucle d'entraînement
        for epoch in range(NUM_EPOCHS):
            epoch_start_time = time.time()
            
            # Phase d'entraînement avec calcul de précision intégré
            model.train()
            running_loss = 0.0
            train_correct = 0
            train_total = 0
            progress_bar = tqdm(train_loader, desc=f"{model_name} | Époque {epoch+1}/{NUM_EPOCHS}", leave=False)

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
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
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

            print(f"{model_name} - Époque [{epoch+1}/{NUM_EPOCHS}] - "
                  f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, "
                  f"Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%, "
                  f"Temps: {epoch_time:.2f}s")

            # Écriture CSV
            with open(LOG_FILE, mode="a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([epoch+1, train_loss, val_loss, train_acc, val_acc])

            # Checkpoint
            checkpoint = {
                "epoch": epoch + 1,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_accuracy": train_acc,
                "val_accuracy": val_acc
            }
            torch.save(checkpoint, os.path.join(MODEL_DIR, f"checkpoint_epoch_{epoch+1}.pth"))

        # Sauvegarde du modèle final
        torch.save(model.state_dict(), os.path.join(MODEL_DIR, "model_final.pth"))
        print(f"Modèle {model_name.upper()} terminé et sauvegardé dans : {MODEL_DIR}")
