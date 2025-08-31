# Fine-tuning d'un LLM Médical

Ce projet a pour objectif de construire un pipeline complet pour le fine-tuning d'un modèle de langage (LLM) spécialisé pour le domaine médical.

## Fonctionnalités

- **Prétraitement et Anonymisation** : Nettoyage des données médicales et suppression des informations sensibles.
- **Fine-tuning** : Spécialisation d'un LLM pré-entraîné (ex: Llama 2, Mistral) sur des notes cliniques en utilisant la technique LoRA/PEFT.
- **Retrieval-Augmented Generation (RAG)** : Intégration d'un système de recherche sémantique avec FAISS pour fournir du contexte au LLM.
- **API et Démonstration** : Exposition du modèle via une API FastAPI et une interface utilisateur Gradio.

## Structure du projet

```
medical-llm-finetune/
│── README.md
│── requirements.txt
│── .gitignore
│
├── data/
│    ├── raw/
│    └── processed/
│
├── notebooks/
│    ├── 01_eda.ipynb
│    ├── 02_preprocessing.ipynb
│    └── 03_finetune_lora.ipynb
│
├── src/
│    ├── preprocess.py
│    ├── train_lora.py
│    ├── retrieval.py
│    └── api.py
│
├── models/
│
└── docs/
     └── project_plan.md
```

## Installation

1. Clonez le dépôt :
   ```bash
   git clone https://github.com/votre-utilisateur/medical-llm-finetune.git
   cd medical-llm-finetune
   ```

2. Installez les dépendances :
   ```bash
   pip install -r requirements.txt
   ```

## Utilisation

1. **Prétraitement des données** :
   ```bash
   python src/preprocess.py
   ```

2. **Exploration et fine-tuning** :
   Suivez les notebooks dans le répertoire `notebooks/` dans l'ordre numérique.

3. **Lancer l'API et l'interface** :
   ```bash
   uvicorn src.api:app --reload
   ```
   (Un script pour lancer l'application Gradio sera également fourni).
