# Plan du Projet : Fine-tuning d'un LLM Médical

Ce document détaille le plan pour le développement d'un modèle de langage spécialisé pour le domaine médical.

## 1. Objectif

L'objectif est de produire un LLM capable de comprendre et de générer du texte dans le contexte médical, en s'appuyant sur des techniques de fine-tuning et de RAG.

## 2. Jeux de Données

- **Source** : Données de notes cliniques (par exemple, MIMIC-III). Pour ce projet, un jeu de données factice (`notes.csv`) sera utilisé comme point de départ.
- **Prétraitement** : Anonymisation pour supprimer les informations personnelles identifiables (noms, dates, etc.) et nettoyage du texte.

## 3. Modèles

- **Modèle de base** : Un modèle pré-entraîné open-source comme `meta-llama/Llama-2-7b-hf` ou `mistralai/Mistral-7B-v0.1`.
- **Modèle d'embedding** : Un modèle comme `sentence-transformers/all-MiniLM-L6-v2` sera utilisé pour le pipeline RAG.

## 4. Méthodologie

### Étape 1 : Exploration et Prétraitement
- Analyse exploratoire des données (EDA) pour comprendre la distribution, la longueur des textes, etc.
- Développement d'un script de nettoyage et d'anonymisation.
- Tokenization des données et création des splits (train/validation/test).

### Étape 2 : Fine-tuning
- Utilisation de la librairie PEFT (Parameter-Efficient Fine-Tuning) avec la méthode LoRA.
- Entraînement du modèle sur le jeu de données médical anonymisé.
- Évaluation de la performance sur un jeu de validation.

### Étape 3 : Retrieval-Augmented Generation (RAG)
- Création d'un index vectoriel des documents médicaux en utilisant FAISS.
- Développement d'une fonction de recherche qui, pour une question donnée, récupère les `top-K` documents les plus pertinents.
- Intégration de ces documents dans le prompt du LLM pour générer des réponses contextuellement riches.

### Étape 4 : Déploiement
- Création d'une API REST avec FastAPI pour exposer le modèle.
- Développement d'une interface de démonstration simple avec Gradio.

## 5. Livrables

- Code source complet et reproductible.
- Notebooks d'analyse et d'entraînement.
- Modèle fine-tuné (checkpoints).
- Documentation (README, plan de projet, carte du modèle).
- API et application de démonstration.
