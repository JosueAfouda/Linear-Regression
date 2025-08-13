# Projet : Fondamentaux de la Régression Linéaire

Ce projet explore les concepts fondamentaux de la régression linéaire, une technique statistique et d'apprentissage automatique largement utilisée pour modéliser la relation entre une variable dépendante et une ou plusieurs variables indépendantes.

## Objectifs du Projet

L'objectif principal de ce projet est de démontrer diverses facettes de la régression linéaire, y compris :

*   **Régression Linéaire Simple et Multiple :** Comprendre comment modéliser des relations linéaires avec une ou plusieurs variables d'entrée.
*   **Régression Polynomiale :** Étendre la régression linéaire pour capturer des relations non linéaires en transformant les caractéristiques.
*   **Optimisation par Descente de Gradient :** Appliquer l'algorithme de descente de gradient pour trouver les coefficients optimaux du modèle, en particulier lorsque les solutions en forme fermée sont impraticables.
*   **Régularisation (L1 et L2) :** Introduire les techniques de régularisation Lasso (L1) et Ridge (L2) pour prévenir le surapprentissage et améliorer la généralisation du modèle.
*   **Applications Réelles :** Appliquer la régression linéaire à des ensembles de données concrets, tels que la loi de Moore et la prédiction de la pression artérielle systolique.

## Structure du Projet

Le projet est organisé de manière modulaire pour faciliter la compréhension et la réutilisation du code :

```
linear_regression_project/
├───data/                     # Contient les ensembles de données bruts et générés
│   ├───data_1d.csv           # Données 1D synthétiques
│   ├───data_2d.csv           # Données 2D synthétiques
│   ├───data_poly.csv         # Données polynomiales synthétiques
│   ├───moore.csv             # Données sur la loi de Moore
│   └───mlr02.xls             # Données sur la pression artérielle systolique
├───src/
│   ├───models/
│   │   ├───linear_regression_closed_form.py  # Implémentations de la régression linéaire (1D, 2D, polynomiale) avec solution en forme fermée
│   │   └───linear_regression_gd.py           # Implémentation de la régression linéaire avec descente de gradient et régularisation (L1, L2)
│   ├───utils/
│   │   ├───data_generator.py                 # Fonctions pour générer des données synthétiques
│   │   ├───data_loader.py                    # Fonctions pour charger les données réelles (Moore, Systolic)
│   │   └───plotting.py                       # Fonctions utilitaires pour la visualisation des données et des résultats
│   └───main.py               # Script principal pour exécuter tous les exemples et démonstrations
├───notebooks/
│   └───linear_regression_exploration.ipynb   # Notebook Jupyter pour l'exploration interactive et la visualisation
└───requirements.txt          # Liste des dépendances Python
```

## Installation et Configuration

Pour exécuter ce projet, suivez les étapes ci-dessous :

1.  **Cloner le dépôt :**
    ```bash
    git clone <URL_DU_DEPOT>
    cd <NOM_DU_DEPOT>
    ```

2.  **Créer un environnement virtuel (recommandé) :**
    ```bash
    python -m venv venv
    source venv/bin/activate  # Sur Windows: .\venv\Scripts\activate
    ```

3.  **Installer les dépendances :**
    ```bash
    pip install -r linear_regression_project/requirements.txt
    ```

## Utilisation

Pour exécuter toutes les démonstrations de régression linéaire, y compris la génération de données, l'entraînement des modèles et la visualisation des résultats, exécutez le script `main.py` :

```bash
python linear_regression_project/src/main.py
```

Pour une exploration interactive et une meilleure compréhension des concepts, ouvrez le notebook Jupyter :

```bash
jupyter notebook linear_regression_project/notebooks/linear_regression_exploration.ipynb
```

## Technologies Utilisées

*   **Python 3.x**
*   **NumPy :** Pour les opérations numériques et les calculs matriciels.
*   **Matplotlib :** Pour la visualisation des données et des résultats.
*   **Pandas :** Pour la manipulation et le chargement des données (notamment les fichiers Excel).
*   **xlrd :** Dépendance de Pandas pour la lecture des fichiers `.xls`.

## Guide d'Onboarding pour les Développeurs

Si vous êtes un nouveau développeur souhaitant contribuer ou comprendre ce projet :

1.  **Familiarisez-vous avec la structure :** Commencez par explorer les dossiers `src/models` et `src/utils` pour comprendre comment les différentes parties du code sont organisées.
2.  **Examinez `main.py` :** Ce script est le point d'entrée et montre comment les modèles et les utilitaires sont utilisés ensemble.
3.  **Explorez les notebooks :** Le notebook `linear_regression_exploration.ipynb` fournit une approche pas à pas pour comprendre les implémentations et visualiser les résultats.
4.  **Comprenez les implémentations :** Les fichiers `linear_regression_closed_form.py` et `linear_regression_gd.py` contiennent les logiques clés des algorithmes. Les commentaires et les exemples d'utilisation dans `if __name__ == '__main__':` vous aideront.

## Points Forts et Améliorations Futures

Ce projet met en évidence ma capacité à :

*   Implémenter des algorithmes d'apprentissage automatique à partir de zéro (sans utiliser de bibliothèques de haut niveau comme scikit-learn pour les modèles de base).
*   Structurer un projet ML de manière propre et modulaire.
*   Créer des utilitaires réutilisables pour la génération de données, le chargement et la visualisation.
*   Appliquer des concepts théoriques (régression, descente de gradient, régularisation) à des problèmes pratiques.

**Améliorations Futures Possibles :**

*   Ajouter des tests unitaires pour les implémentations des modèles.
*   Intégrer des techniques de validation croisée pour une évaluation plus robuste du modèle.
*   Ajouter des visualisations interactives dans le notebook (par exemple, avec Plotly ou Bokeh).
*   Implémenter d'autres variantes de la descente de gradient (par exemple, SGD, Adam).
*   Généraliser la régression polynomiale pour accepter un degré arbitraire via un paramètre.
*   Ajouter une interface en ligne de commande (CLI) pour une exécution plus flexible des exemples.
