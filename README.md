# Apprentissage et simulation de processus stochastiques

Projet consacré à l’étude et à la simulation numérique de processus stochastiques, ainsi qu’à l’identification de leurs coefficients à partir de trajectoires.

## Contenu du dépôt

- `rapport/` : rapport final du projet au format PDF.
- `code/code_pour_les_methodes_classiques.ipynb` : notebook consacré aux méthodes classiques de simulation.
- `code/code_sur_la_partie_reseaux_neurones.py` : code Python relatif à l’apprentissage des coefficients de dérive et de diffusion et à la modélisation score-based.
- `images/` : image fournie avec les fichiers du projet.
- `requirements.txt` : dépendances Python.

## Thèmes abordés

- Mouvement brownien et équations différentielles stochastiques.
- Simulation numérique par les schémas d’Euler–Maruyama et d’Euler–Milstein.
- Apprentissage des coefficients de dérive et de diffusion à partir de trajectoires.
- Estimation de loi stationnaire par une approche score-based.

## Installation

Créer un environnement virtuel puis installer les dépendances :

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Pour ouvrir le notebook :

```bash
jupyter notebook code/code_pour_les_methodes_classiques.ipynb
```

## Auteurs

Projet réalisé par Oumar DIONE, Mor SALL et Mohamed BOUKAABA.
