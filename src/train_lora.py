import os
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model
from datasets import load_dataset

def train_model():
    """
    Charge un modèle, le configure pour le fine-tuning avec LoRA,
    et lance l'entraînement.
    """
    # --- Configuration ---
    model_name = "meta-llama/Llama-2-7b-hf"  # Exemple, peut être changé
    dataset_path = "data/processed/notes_clean.csv"
    output_dir = "./models/finetuned_llm"
    logging_dir = "./logs"

    # --- Chargement du Tokenizer et du Dataset ---
    print("Chargement du tokenizer et du dataset...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        # S'assurer que le tokenizer a un pad_token
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        dataset = load_dataset("csv", data_files=dataset_path)
    except Exception as e:
        print(f"Erreur lors du chargement des données : {e}")
        print("Assurez-vous que le modèle est accessible et que le fichier CSV existe.")
        return

    # --- Chargement et Configuration du Modèle ---
    print(f"Chargement du modèle de base : {model_name}...")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",  # Répartit le modèle sur les GPUs disponibles
            load_in_8bit=True   # Optimisation pour réduire l'usage mémoire
        )
    except Exception as e:
        print(f"Erreur lors du chargement du modèle : {e}")
        print("Cela peut nécessiter une authentification Hugging Face et une connexion internet.")
        return

    # --- Configuration de LoRA ---
    print("Configuration de PEFT/LoRA...")
    lora_config = LoraConfig(
        r=8,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],  # Cible les modules d'attention
        lora_dropout=0.1,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # --- Configuration de l'Entraînement ---
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=16,
        num_train_epochs=3,
        learning_rate=2e-4,
        logging_dir=logging_dir,
        save_strategy="epoch",
        # evaluation_strategy="epoch", # Nécessite un split 'validation'
        fp16=True,  # Utilise la précision mixte pour accélérer l'entraînement
        report_to="wandb" # Optionnel, pour le suivi des expériences
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        # eval_dataset=dataset["validation"],
    )

    # --- Lancement de l'Entraînement ---
    print("Lancement du fine-tuning...")
    trainer.train()
    print("Entraînement terminé.")

    # --- Sauvegarde du modèle ---
    final_model_path = os.path.join(output_dir, "final_checkpoint")
    model.save_pretrained(final_model_path)
    tokenizer.save_pretrained(final_model_path)
    print(f"Modèle sauvegardé dans {final_model_path}")

if __name__ == "__main__":
    print("--- Script d'Entraînement LoRA ---")
    print("AVERTISSEMENT : Ce script nécessite une configuration matérielle importante (GPU avec >24GB de VRAM) et peut prendre beaucoup de temps.")
    # Décommenter la ligne ci-dessous pour lancer l'entraînement
    # train_model()
    print("Le script est prêt. Pour l'exécuter, décommentez l'appel à `train_model()`.")
