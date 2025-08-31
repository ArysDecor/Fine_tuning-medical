import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
import os

class FaissIndexer:
    def __init__(self, model_name='sentence-transformers/all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.documents = []

    def create_index(self, data_path: str, index_path="models/faiss_index.bin"):
        """
        Crée un index FAISS à partir des textes d'un fichier CSV.
        """
        if not os.path.exists(data_path):
            print(f"Erreur : Le fichier de données {data_path} n'existe pas.")
            return

        print(f"Chargement des données depuis {data_path}...")
        df = pd.read_csv(data_path)
        if "text" not in df.columns:
            print("Erreur : Le CSV doit contenir une colonne 'text'.")
            return

        self.documents = df["text"].tolist()

        print("Génération des embeddings pour les documents...")
        embeddings = self.model.encode(self.documents, convert_to_tensor=False, show_progress_bar=True)
        embeddings = np.array(embeddings).astype('float32')

        d = embeddings.shape[1]  # Dimension des vecteurs
        self.index = faiss.IndexFlatL2(d)
        self.index.add(embeddings)

        print(f"Index créé avec {self.index.ntotal} vecteurs.")

        # Sauvegarde de l'index
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        faiss.write_index(self.index, index_path)
        print(f"Index sauvegardé dans {index_path}")

    def load_index(self, index_path="models/faiss_index.bin", data_path="data/processed/notes_clean.csv"):
        """
        Charge un index FAISS pré-calculé.
        """
        if not os.path.exists(index_path):
            print(f"Index non trouvé à {index_path}. Veuillez d'abord le créer.")
            return False

        print(f"Chargement de l'index depuis {index_path}...")
        self.index = faiss.read_index(index_path)

        # Charger les documents correspondants
        df = pd.read_csv(data_path)
        self.documents = df["text"].tolist()

        print("Index et documents chargés.")
        return True

    def query(self, question: str, k: int = 5) -> list[str]:
        """
        Interroge l'index pour trouver les k documents les plus pertinents.
        """
        if self.index is None:
            print("L'index n'est pas chargé. Veuillez le charger ou le créer.")
            return []

        print(f"Recherche des {k} documents les plus pertinents pour la question : '{question}'")
        question_embedding = self.model.encode([question], convert_to_tensor=False)
        question_embedding = np.array(question_embedding).astype('float32')

        distances, indices = self.index.search(question_embedding, k)

        results = [self.documents[i] for i in indices[0]]
        print("Recherche terminée.")
        return results

if __name__ == '__main__':
    # Exemple d'utilisation
    processed_data = "data/processed/notes_clean.csv"
    indexer = FaissIndexer()

    # Étape 1 : Créer et sauvegarder l'index (à faire une seule fois)
    # Assurez-vous que le fichier notes_clean.csv existe
    if os.path.exists(processed_data):
        print("--- Création de l'index FAISS ---")
        indexer.create_index(processed_data)
    else:
        print(f"Fichier {processed_data} non trouvé. L'index ne sera pas créé.")

    # Étape 2 : Charger l'index et l'utiliser pour une recherche
    print("\n--- Utilisation de l'index pour la recherche ---")
    if indexer.load_index():
        test_question = "Quels sont les symptômes de la toux sèche ?"
        contexts = indexer.query(test_question, k=2)

        print(f"\nContexte trouvé pour la question '{test_question}':")
        for i, context in enumerate(contexts):
            print(f"  {i+1}. {context[:100]}...") # Affiche les 100 premiers caractères
