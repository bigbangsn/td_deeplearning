# Classification d'Images Chiens vs Chats avec PyTorch

Ce projet implémente deux approches pour la classification d'images de chiens et de chats en utilisant PyTorch :
1. Un modèle CNN personnalisé
2. Des modèles pré-entraînés avec transfer learning (ResNet18, MobileNetV2, EfficientNet-B0)

## Description du Projet

Le projet comprend :
- Un modèle CNN personnalisé pour la classification binaire (chien/chat)
- Une implémentation de transfer learning avec plusieurs architectures populaires
- Des scripts d'entraînement qui sauvegardent des points de contrôle à chaque époque
- Un script de test pour évaluer les performances des modèles
- Visualisation des résultats avec une matrice de confusion

## Prérequis Système

- Python 3.8 ou supérieur
- CUDA compatible (pour l'accélération GPU)
- Au moins 4 Go de RAM
- Espace disque suffisant pour stocker le dataset et les checkpoints
- attention ! la versions de torch téléchargée sur windows ne prend pas en charge la carte graphique de l'ordinateur, c'est pour cela j'ai utilisé ubuntu pour faire les entrainements et les tests. 

## Structure du Projet

```
.
├── entrainement.py                # Script d'entraînement du CNN personnalisé
├── entrainement_par_transfert.py  # Script d'entraînement avec transfer learning
├── test_model.py                  # Script d'évaluation du modèle
├── requirements.txt               # Dépendances du projet
├── checkpoints/                   # Dossier où sont sauvegardés les modèles CNN personnalisés
│   ├── checkpoint_epoch_*.pth     # Points de contrôle pour chaque époque
│   └── model_cats_dogs_final.pth  # Modèle final entraîné
├── experiments/                   # Dossier pour les expériences de transfer learning
│   ├── resnet18/                  # Résultats pour ResNet18
│   ├── mobilenetv2/               # Résultats pour MobileNetV2 (si généré)
│   └── efficientnet_b0/           # Résultats pour EfficientNet-B0 (si généré)
└── donnees/                       # Dossier contenant les données
    ├── train/                     # Images d'entraînement
    │   ├── cat/                   # Images de chats pour l'entraînement
    │   └── dog/                   # Images de chiens pour l'entraînement
    └── test/                      # Images de test
        ├── cat/                   # Images de chats pour le test
        └── dog/                   # Images de chiens pour le test
```

## Installation

1. Clonez ce dépôt ou téléchargez les fichiers source

2. Créez un environnement virtuel Python (recommandé) :
   ```bash
   python -m venv venv
   source venv/bin/activate  # Sur Linux/macOS
   venv\Scripts\activate     # Sur Windows
   ```

3. Installez les dépendances requises :
   ```bash
   pip install -r requirements.txt
   ```

   Note : L'installation de PyTorch avec support CUDA peut prendre un certain temps.

## Préparation des Données

1. Préparez votre dataset d'images de chiens et chats avec la structure suivante :
   ```
   donnees/
   ├── train/
   │   ├── cat/       # Placez ici vos images de chats pour l'entraînement
   │   └── dog/       # Placez ici vos images de chiens pour l'entraînement
   └── test/
       ├── cat/       # Placez ici vos images de chats pour le test
       └── dog/       # Placez ici vos images de chiens pour le test
   ```

2. Assurez-vous que les images sont au format JPG ou PNG.

## Utilisation

### Entraînement du Modèle CNN Personnalisé

Pour entraîner le modèle CNN personnalisé, exécutez :

```bash
python entrainement.py
```

Le script :
- Chargera les images depuis le dossier `donnees/train/`
- Redimensionnera les images à 128x128 pixels
- Entraînera le modèle pendant 20 époques
- Sauvegardera un checkpoint après chaque époque dans le dossier `checkpoints/`
- Sauvegardera le modèle final sous `checkpoints/model_cats_dogs_final.pth`

### Entraînement avec Transfer Learning

Pour entraîner les modèles avec transfer learning, exécutez :

```bash
python entrainement_par_transfert.py
```

Le script :
- Chargera les images depuis le dossier `donnees/train/`
- Redimensionnera les images à 224x224 pixels (taille standard pour ImageNet)
- Entraînera trois modèles pré-entraînés : ResNet18, MobileNetV2 et EfficientNet-B0
- Entraînera chaque modèle pendant 15 époques
- Sauvegardera les checkpoints et les modèles finaux dans le dossier `experiments/[nom_du_modèle]/`

### Test du Modèle

Pour tester le modèle CNN personnalisé, exécutez :

```bash
python test_model.py
```

Le script :
- Chargera le modèle entraîné depuis `checkpoints/model_cats_dogs_final.pth`
- Évaluera le modèle sur les images du dossier `donnees/test/`
- Affichera la précision globale du modèle
- Générera une matrice de confusion pour visualiser les performances

## Personnalisation

### Modèle CNN Personnalisé (`entrainement.py`)

Vous pouvez modifier les paramètres suivants :
- `DATA_PATH` : Chemin vers le dossier d'entraînement
- `SAVE_PATH` : Dossier où sauvegarder les modèles
- `num_epochs` : Nombre d'époques d'entraînement (par défaut : 20)
- Paramètres du modèle CNN (taille d'entrée, nombre de filtres, etc.)

### Transfer Learning (`entrainement_par_transfert.py`)

Vous pouvez modifier les paramètres suivants :
- `DATA_PATH` : Chemin vers le dossier d'entraînement
- `EXPERIMENTS_DIR` : Dossier où sauvegarder les résultats
- `NUM_EPOCHS` : Nombre d'époques d'entraînement (par défaut : 15)
- `LEARNING_RATE` : Taux d'apprentissage (par défaut : 1e-4)
- `model_names` : Liste des modèles à entraîner

## Dépannage

- **Erreur CUDA** : Si vous rencontrez des erreurs liées à CUDA, vérifiez que votre version de PyTorch est compatible avec votre installation CUDA. Vous pouvez également modifier la ligne `device = torch.device("cuda")` en `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")` dans les scripts pour utiliser automatiquement le CPU si CUDA n'est pas disponible.

- **Problèmes de mémoire** : Si vous rencontrez des problèmes de mémoire, essayez de réduire la taille du batch (`BATCH_SIZE`) dans les DataLoaders.

- **Performances** : Pour améliorer les performances, vous pouvez augmenter la taille des images, ajouter des couches au modèle CNN personnalisé, ou essayer d'autres architectures de transfer learning.