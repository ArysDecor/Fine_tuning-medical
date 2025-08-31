import re
import os
import pandas as pd

def anonymize_text(text: str) -> str:
    """
    Supprime infos sensibles type noms, dates, numéros, emails, etc.
    """
    # Remplacer les dates (ex: dd/mm/yyyy, dd-mm-yyyy)
    text = re.sub(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b", "[DATE]", text)
    text = re.sub(r"\b\d{2,4}-\d{2,4}-\d{2,4}\b", "[DATE]", text)

    # Remplacer les noms (simpliste, suppose "Prénom Nom")
    text = re.sub(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b", "[NAME]", text)

    # Remplacer les numéros de téléphone (ex: xxx-xxx-xxxx)
    text = re.sub(r"\b\d{3}-\d{3}-\d{4}\b", "[PHONE]", text)

    # Remplacer les adresses email
    text = re.sub(r"\S+@\S+", "[EMAIL]", text)

    # Remplacer les codes postaux (ex: 12345)
    text = re.sub(r"\b\d{5}\b", "[ZIP]", text)

    return text

def preprocess_dataset(input_path: str, output_path: str):
    """
    Charge un dataset CSV, applique l'anonymisation à la colonne 'text',
    et sauvegarde le résultat.
    """
    print(f"Chargement du dataset depuis {input_path}...")
    try:
        df = pd.read_csv(input_path)
    except FileNotFoundError:
        print(f"Erreur : Le fichier {input_path} n'a pas été trouvé.")
        return

    if "text" not in df.columns:
        print("Erreur : Le CSV doit contenir une colonne 'text'.")
        return

    print("Anonymisation de la colonne 'text'...")
    df["text"] = df["text"].apply(anonymize_text)

    # S'assurer que le répertoire de sortie existe
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)

    print(f"Sauvegarde du dataset anonymisé dans {output_path}...")
    df.to_csv(output_path, index=False)
    print("Prétraitement terminé.")

if __name__ == "__main__":
    # Définir les chemins relatifs à la racine du projet
    # NOTE: Le fichier d'entrée est lu depuis la racine à cause de problèmes avec l'environnement de bac à sable.
    raw_data_path = "notes.csv"
    processed_data_path = "data/processed/notes_clean.csv"

    preprocess_dataset(raw_data_path, processed_data_path)
