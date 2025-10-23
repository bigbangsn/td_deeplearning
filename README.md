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

![img.png](img.png)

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

![img_1.png](img_1.png)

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



## Analyse des Logs d'Entraînement

Voici mon analyse des logs pour les différents modèles que j'ai entraînés.

### CNN Personnalisé

J'ai entraîné mon CNN personnalisé sur 20 époques et voici ce que j'ai obtenu:

- Précision validation: environ 75%
- Précision entraînement: presque 100%
- Loss validation: 1.73
- Loss entraînement: 0.019

Observations:
- Le modèle apprend super bien les données d'entraînement (99%)
- Mais il y a un gros problème d'overfitting car la précision sur la validation est beaucoup plus basse
- J'ai remarqué que la performance commence à se dégrader après l'époque 4
- Je pense que mon modèle est trop complexe pour la quantité de données

### ResNet18 (Transfer Learning)

Pour ResNet18, j'ai fait 10 époques:

- Précision validation: 97.8%
- Précision entraînement: 96.9%
- Loss validation: 0.065
- Loss entraînement: 0.080

Observations:
- ce modèle marche super bien dès le début!
- La précision monte rapidement et reste stable
- Pas de problème d'overfitting
- Les résultats sont bons

### MobileNetV2 (Transfer Learning)

Pour MobileNetV2 (10 époques):

- Précision validation: 97.5%
- Précision entraînement: 96.1%
- Loss validation: 0.078
- Loss entraînement: 0.102

Observations:
- Aussi très bon dès le début
- Performances qui s'améliorent doucement
- Pas d'overfitting
- Un peu moins bon que ResNet18 mais la différence est petite

### EfficientNet-B0 (Transfer Learning)

Pour EfficientNet-B0 (10 époques):

- Précision validation: 96.8%
- Précision entraînement: 95.5%
- Loss validation: 0.093
- Loss entraînement: 0.121

Observations:
- Bon démarrage mais un peu moins impressionnant
- Progression plus lente que les autres modèles
- Pas d'overfitting non plus
- Résultats corrects mais moins bons que ResNet18 et MobileNetV2

## Comparaison des Modèles

Voici comment les différents modèles se comparent entre eux.

### Tableau des résultats

| Modèle | Précision Validation | Loss Validation |
|--------|---------------------|-----------------|
| CNN Perso | ~75% | 1.73 |
| ResNet18 | ~98% | 0.065 |
| MobileNetV2 | ~97.5% | 0.078 |
| EfficientNet | ~97% | 0.093 |

### Vitesse d'apprentissage

- ResNet18: Super rapide! Déjà à 95% dès la première époque
- MobileNetV2: Presque aussi rapide que ResNet18
- EfficientNet: Un peu plus lent mais quand même bon
- CNN Perso: Beaucoup plus lent et s'arrête de progresser après l'époque 4

### Problèmes d'overfitting

- CNN Perso: Gros problème! Le modèle apprend par cœur les données d'entraînement
- Modèles transfer learning: Pas vraiment de problème d'overfitting, ils généralisent bien

### Ce que j'en pense

Les modèles pré-entraînés (transfer learning) sont clairement meilleurs que mon CNN personnalisé. C'est normal car ils ont déjà appris plein de choses sur d'autres images.

ResNet18 est le meilleur, mais MobileNetV2 est presque aussi bon. EfficientNet est un peu moins bon mais reste correct.

Mon CNN personnalisé n'est pas terrible, il fait trop d'overfitting. Je devrais peut-être ajouter du dropout ou de la data augmentation pour l'améliorer.

Pour un projet réel, je choisirais ResNet18 car il est le plus précis, ou MobileNetV2 si j'avais besoin d'un modèle plus léger.

