import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datasets import load_dataset
from unsloth import FastLanguageModel
from trl import GRPOConfig, GRPOTrainer

# ==========================================
# 0. OPTIMISATIONS MATÉRIELLES (RX 7600 XT 16 Go + 96 Go RAM)
# ==========================================
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "11.0.2")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ==========================================
# 1. CHARGEMENT DE QWEN4 + VOTRE ADAPTATEUR SFT DE CETTE NUIT
# ==========================================
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="qwen4-cline-sft",
    gguf_packed=True,
    offload_layers="auto",
    max_seq_length=2048,
)

# ==========================================
# 2. VÉRIFICATEUR LEAN 4 DIRECT (SANS VERROU LAKE)
# ==========================================
PROJECT_DIR = os.getcwd()
RAM_TMP_DIR = "/dev/shm/lean_grpo_tmp"
os.makedirs(RAM_TMP_DIR, exist_ok=True)

# Récupère une seule fois le LEAN_PATH complet du projet (Mathlib + vos modules)
lean_env = os.environ.copy()
res_env = subprocess.run(["lake", "env", "printenv", "LEAN_PATH"], cwd=PROJECT_DIR, capture_output=True, text=True)
if res_env.returncode == 0:
    lean_env["LEAN_PATH"] = res_env.stdout.strip()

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
        # Appelle directement le binaire `lean` avec LEAN_PATH pré-chargé (zéro verrou lake)
        res = subprocess.run(
            ["lean", tmp_path],
            cwd=PROJECT_DIR,
            env=lean_env,
            capture_output=True,
            text=True,
            timeout=30
        )

        if res.returncode == 0 and "sorry" not in code:
            conciseness_bonus = 0.25 if len(code) < 1500 else 0.0
            return 2.0 + conciseness_bonus
        elif res.returncode == 0 and "sorry" in code:
            return 0.1
        else:
            error_count = res.stderr.count("error:") + res.stdout.count("error:")
            return max(-1.0, -0.25 * max(1, error_count))

    except subprocess.TimeoutExpired:
        return -1.0
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

def lean_compiler_reward(completions, **kwargs):
    texts = [c[0]["content"] for c in completions]
    rewards = [verify_single_proof(t) for t in texts]
    print(f"Vérification Lean terminée -> récompenses : {rewards}", flush=True)
    return rewards


# ==========================================
# 3. ENTRAÎNEMENT GRPO (CALIBRÉ 16 Go VRAM / ~1h30-2h)
# ==========================================
dataset = load_dataset("json", data_files="lean_grpo_dataset.jsonl", split="train")

training_args = GRPOConfig(
    output_dir="qwen4-lean-grpo-checkpoints",
    learning_rate=5e-6,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,  # 4 au lieu de 8 (2x moins d'attente par pas)
    num_generations=2,
    max_prompt_length=768,
    max_completion_length=512,      # 512 tokens suffisent amplement pour une preuve Lean
    max_steps=45,
    logging_steps=1,
    save_steps=15,
    bf16=True,
)

trainer = GRPOTrainer(
    model=model,
    processing_class=tokenizer,
    reward_funcs=lean_compiler_reward,
    args=training_args,
    train_dataset=dataset,
)

print("Démarrage de l'entraînement GRPO avec vérification Lean en direct...")
trainer.train(resume_from_checkpoint="qwen4-lean-grpo-checkpoints/checkpoint-30")

# Export final au format GGUF Q8_0 directement lisible par Unsloth Desktop
model.save_pretrained_gguf("qwen4-lean-final-adapter", tokenizer, quantization_method="q8_0")
print("Terminé ! Adaptateur final sauvegardé dans : qwen4-lean-final-adapter")
