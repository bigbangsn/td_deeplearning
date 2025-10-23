import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from entrainement import CNNModel  # Import CNNModel from entrainement.py

# Définir le device (GPU si disponible, sinon CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Utilisation de : {device}")

# ==========================================================
# ⚙1. Charger le modèle entraîné
# ==========================================================
model = CNNModel().to(device)
# Charger le modèle
model_name = "cnn_custom"  # Nom du modèle utilisé dans entrainement.py
checkpoint_path = f"experiments/{model_name}/model_cats_dogs_final.pth"
# Ancien chemin pour référence:
# checkpoint_path = "checkpoints/model_cats_dogs_final.pth"
# checkpoint_path = "checkpoints/checkpoint_epoch_3.pth"

checkpoint = torch.load(checkpoint_path, map_location=device)
# Vérifier si le checkpoint est un state_dict ou un dictionnaire complet
if isinstance(checkpoint, dict) and 'model_state' in checkpoint:
    # C'est un checkpoint complet (sauvegardé pendant l'entraînement)
    state_dict = checkpoint['model_state']
else:
    # C'est juste le state_dict du modèle (sauvegardé à la fin de l'entraînement)
    state_dict = checkpoint

model.load_state_dict(state_dict)
model.eval()  # mode évaluation (désactive dropout, etc.)
print(f" Modèle chargé et prêt pour le test.")

# ==========================================================
# 2. Charger le dataset de test
# ==========================================================
test_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5],
                         std=[0.5, 0.5, 0.5])
])

test_dataset = datasets.ImageFolder(root="donnees/test", transform=test_transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

print(f" Nombre d'images de test : {len(test_dataset)}")
print(f" Classes : {test_dataset.classes}")

# ==========================================================
# 3. Boucle de test (sans gradients)
# ==========================================================
all_preds = []
all_labels = []

with torch.no_grad():  # désactive le calcul des gradients (plus rapide)
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# ==========================================================
# 4. Évaluation globale
# ==========================================================
acc = accuracy_score(all_labels, all_preds)
print(f" Précision sur le jeu de test : {acc * 100:.2f}%")

# ==========================================================
#  5. Matrice de confusion
# ==========================================================
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=test_dataset.classes,
            yticklabels=test_dataset.classes)
plt.xlabel("Prédiction")
plt.ylabel("Vérité terrain")
plt.title("Matrice de confusion")
plt.show()
