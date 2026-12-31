import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datasets import load_dataset
from unsloth import FastLanguageModel
from trl import GRPOConfig, GRPOTrainer

# ==========================================
# 0. OPTIMISATIONS MATÉRIELLES (RX 7600 XT + 96 Go RAM)
# ==========================================
# Assure la compatibilité ROCm pour RDNA3 (RX 7600 XT = gfx1102)
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "11.0.2")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Chemin vers votre adaptateur SFT (Phase 1) ou le modèle de base Unsloth
# Astuce : vous pouvez aussi mettre le chemin absolu vers le dossier sauvegardé par Unsloth Desktop
MODEL_PATH = "qwen4-cline-sft"

# ==========================================
# 1. CHARGEMENT DU MODÈLE
# ==========================================
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_PATH,
    max_seq_length=8192,
    load_in_4bit=True,
    offload_layers="auto",  # Décharge les couches excédentaires dans vos 96 Go de RAM
)

# Décommentez uniquement si vous partez du modèle brut sans avoir fait l'étape SFT avant :
# model = FastLanguageModel.get_peft_model(
#     model,
#     r=16,
#     target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
#     lora_alpha=16,
#     use_gradient_checkpointing="unsloth",
# )

# ==========================================
# 2. VÉRIFICATEUR LEAN 4 HAUTE VITESSE (EN RAM /dev/shm)
# ==========================================
PROJECT_DIR = os.getcwd()
# Utilise un disque virtuel en RAM (/dev/shm) pour les fichiers temporaires Lean
RAM_TMP_DIR = "/dev/shm/lean_grpo_tmp"
os.makedirs(RAM_TMP_DIR, exist_ok=True)

def verify_single_proof(completion_text):
    code = completion_text
    if "```lean" in code:
        code = code.split("```lean")[1].split("```")[0]
    elif "```" in code:
        code = code.split("```")[1].split("```")[0]

    with tempfile.NamedTemporaryFile(suffix=".lean", dir=RAM_TMP_DIR, delete=False) as tmp:
        tmp.write(code.encode("utf-8"))
        tmp_path = tmp.name

    try:
        # Exécute Lean dans le contexte du projet (cwd=PROJECT_DIR) pour accéder à Mathlib et aux imports locaux
        res = subprocess.run(
            ["lake", "env", "lean", tmp_path],
            cwd=PROJECT_DIR,
            capture_output=True,
            text=True,
            timeout=60  # Laisse 60s pour charger Mathlib si nécessaire
        )

        if res.returncode == 0 and "sorry" not in code:
            # Récompense maximale + bonus de concision
            conciseness_bonus = 0.25 if len(code) < 1500 else 0.0
            return 2.0 + conciseness_bonus
        elif res.returncode == 0 and "sorry" in code:
            return 0.1
        else:
            # Pénalité progressive selon le nombre d'erreurs détectées par Lean
            error_count = res.stderr.count("error:") + res.stdout.count("error:")
            return max(-1.0, -0.25 * max(1, error_count))

    except subprocess.TimeoutExpired:
        return -1.0
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

def lean_compiler_reward(completions, **kwargs):
    texts = [c[0]["content"] for c in completions]
    # Parallélise les 4 compilations sur votre Ryzen 9 9900X
    with ThreadPoolExecutor(max_workers=4) as executor:
        rewards = list(executor.map(verify_single_proof, texts))
    return rewards

# ==========================================
# 3. ENTRAÎNEMENT GRPO
# ==========================================
dataset = load_dataset("json", data_files="lean_grpo_dataset.jsonl", split="train")

training_args = GRPOConfig(
    output_dir="qwen4-lean-grpo-checkpoints",
    learning_rate=5e-6,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    num_generations=4,
    max_prompt_length=2048,
    max_completion_length=4096,
    max_steps=110,
    logging_steps=1,
    save_steps=25,  # Sauvegarde régulière tous les 25 pas
    bf16=True,
)

trainer = GRPOTrainer(
    model=model,
    processing_class=tokenizer,
    reward_funcs=lean_compiler_reward,
    args=training_args,
    train_dataset=dataset,
)

print("Lancement de l'entraînement GRPO (vérification Lean en RAM)...")
trainer.train()

model.save_pretrained_gguf("qwen4-lean-final-adapter", tokenizer, quantization_method="q8_0")
print("Terminé ! Adaptateur GGUF généré dans : qwen4-lean-final-adapter")
