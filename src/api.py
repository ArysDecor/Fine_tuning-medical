from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

# Importer le système de recherche
from .retrieval import FaissIndexer

# --- Configuration ---
# Chemin vers le modèle de base
base_model_name = "meta-llama/Llama-2-7b-hf"
# Chemin vers les poids LoRA fine-tunés
peft_model_path = "./models/finetuned_llm/final_checkpoint"
# Chemin vers l'index FAISS
faiss_index_path = "models/faiss_index.bin"
# Chemin vers les données pour le contexte
processed_data_path = "data/processed/notes_clean.csv"

# --- Initialisation de l'API ---
app = FastAPI(
    title="API pour LLM Médical",
    description="API pour interagir avec un LLM fine-tuné avec un pipeline RAG.",
)

# --- Modèles de données Pydantic ---
class QueryRequest(BaseModel):
    question: str
    top_k_retrieval: int = 3

class QueryResponse(BaseModel):
    question: str
    context: list[str]
    answer: str

# --- Chargement des modèles (au démarrage de l'API) ---
# NOTE: Cette section est lourde et nécessite une machine avec GPU.
# Elle est commentée pour permettre au reste du code de fonctionner dans un environnement sans GPU.
"""
print("Chargement du tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(base_model_name)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("Chargement du modèle de base...")
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_name,
    load_in_8bit=True,
    device_map="auto",
    torch_dtype=torch.float16
)

print(f"Chargement du modèle PEFT depuis {peft_model_path}...")
model = PeftModel.from_pretrained(base_model, peft_model_path)
model.eval()
print("Modèle complet chargé et prêt.")
"""

# --- Initialisation du système de recherche ---
print("Initialisation du système de recherche FAISS...")
indexer = FaissIndexer()
is_index_loaded = indexer.load_index(index_path=faiss_index_path, data_path=processed_data_path)
if not is_index_loaded:
    print("AVERTISSEMENT : L'index FAISS n'a pas pu être chargé. La recherche de contexte sera désactivée.")

# --- Point de terminaison de l'API ---
@app.post("/predict", response_model=QueryResponse)
async def predict(request: QueryRequest):
    """
    Prend une question, récupère un contexte pertinent et génère une réponse.
    """
    question = request.question

    # 1. Récupération du contexte avec FAISS
    if is_index_loaded:
        context_docs = indexer.query(question, k=request.top_k_retrieval)
    else:
        context_docs = ["L'index FAISS n'est pas disponible."]

    # 2. Construction du prompt
    context_str = "\n\n".join(context_docs)
    prompt = f"""
    Vous êtes un assistant médical expert. En vous basant sur le contexte suivant, répondez à la question de l'utilisateur.
    Si le contexte ne contient pas la réponse, indiquez que vous ne savez pas.

    [CONTEXTE]
    {context_str}

    [QUESTION]
    {question}

    [RÉPONSE]
    """

    # 3. Génération de la réponse avec le LLM
    # NOTE: La génération réelle est commentée. Une réponse factice est retournée.
    answer = "Ceci est une réponse factice car le modèle LLM n'est pas chargé."
    """
    try:
        inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.7,
                do_sample=True,
                top_p=0.95
            )
        answer = tokenizer.decode(outputs[0], skip_special_tokens=True)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur lors de la génération de la réponse : {e}")
    """

    return QueryResponse(
        question=question,
        context=context_docs,
        answer=answer
    )

@app.get("/", summary="Endpoint de base", description="Vérifie si l'API est en cours d'exécution.")
def read_root():
    return {"message": "Bienvenue sur l'API du LLM Médical"}

# Fonction pour être utilisée par Gradio
def query_model(question: str) -> str:
    """
    Fonction simple pour être appelée par l'interface Gradio.
    """
    # Simule l'appel à l'API en interne.
    if not is_index_loaded:
        return "Erreur : Le système de recherche (index FAISS) n'est pas chargé."

    context_docs = indexer.query(question, k=3)
    context_str = "\n".join(context_docs)

    # Simule la génération du modèle
    answer = f"RÉPONSE FACTICE\nContexte trouvé:\n- {context_str[:200]}...\n\nLe modèle LLM n'est pas chargé, donc ceci est une simulation."

    return answer
