import gradio as gr
import requests
import json

# --- Configuration ---
# L'URL de votre API FastAPI.
# Assurez-vous que l'API est en cours d'exécution avant de lancer cette application.
API_URL = "http://127.0.0.1:8000/predict"

def get_api_response(message: str):
    """
    Envoie une requête au backend FastAPI et retourne la réponse.
    """
    try:
        payload = {"question": message}
        response = requests.post(API_URL, json=payload, timeout=120)
        response.raise_for_status()  # Lève une exception pour les codes d'erreur HTTP

        data = response.json()

        # Formatter la réponse pour l'affichage
        context_str = "\n- ".join(data['context'])
        formatted_answer = f"""
**Réponse du modèle :**
{data['answer']}

---
**Contexte utilisé pour la réponse :**
- {context_str}
        """
        return formatted_answer

    except requests.exceptions.RequestException as e:
        return f"Erreur de connexion à l'API : {e}\n\nVeuillez vous assurer que le serveur FastAPI est lancé avec `uvicorn src.api:app --reload`."
    except json.JSONDecodeError:
        return "Erreur : La réponse de l'API n'est pas un JSON valide."


def chatbot_fn(message: str, history: list):
    """
    Fonction principale pour l'interface Gradio.
    'history' est géré automatiquement par Gradio.
    """
    return get_api_response(message)

# --- Création de l'interface Gradio ---
demo = gr.ChatInterface(
    fn=chatbot_fn,
    title="Assistant Médical LLM",
    description="Posez une question sur des notes cliniques. Le LLM utilisera un système RAG pour trouver des informations pertinentes et répondre.",
    examples=[
        ["Quels sont les symptômes de la toux sèche ?"],
        ["Quel est le traitement pour un patient avec des antécédents de diabète ?"],
        ["Y a-t-il des notes sur un patient nommé John Smith ?"]
    ]
)

if __name__ == "__main__":
    print("Lancement de l'interface Gradio...")
    print(f"Assurez-vous que l'API FastAPI tourne sur {API_URL.rsplit('/', 1)[0]}")
    # server_name="0.0.0.0" pour rendre accessible sur le réseau local
    demo.launch(server_name="0.0.0.0", server_port=7860)
