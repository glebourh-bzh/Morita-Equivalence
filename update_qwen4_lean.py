import os
import re
import json
import glob
import shutil
import subprocess
import tempfile
from datetime import datetime
from datasets import load_dataset
from unsloth import FastLanguageModel
from trl import SFTConfig, SFTTrainer, GRPOConfig, GRPOTrainer

# ==========================================
# 0. CONFIGURATION MATÉRIELLE & CHEMINS
# ==========================================
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "11.0.2")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

PROJECT_DIR = os.getcwd()
DATE_TAG = datetime.now().strftime("%Y-%m-%d_%Hh%M")
CURRENT_ADAPTER = "qwen4-lean-current"
EXPORT_GGUF_DIR = f"qwen4-lean-adapter-{DATE_TAG}"

print(f"=== DÉMARRAGE DE LA MISE À JOUR CONTINUE ({DATE_TAG}) ===", flush=True)

# ==========================================
# 1. EXTRACTION & NETTOYAGE DES SESSIONS CLINE
# ==========================================
print("\n[1/4] Extraction des sessions Cline...", flush=True)
session_files = glob.glob(os.path.expanduser("~/.cline/data/sessions/*/*.messages.json"))
sft_data = []

for f in session_files:
    try:
        with open(f, "r", encoding="utf-8") as file:
            data = json.load(file)
        history = data.get("messages") or data.get("history") or list(data.values()) if isinstance(data, dict) else data
        chunk = []
        for msg in history:
            if isinstance(msg, str):
                try:
                    msg = json.loads(msg)
                except Exception:
                    continue
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            content = msg.get("content") or msg.get("text", "")
            if isinstance(content, list):
                parts = []
                for b in content:
                    if isinstance(b, dict):
                        if "text" in b:
                            parts.append(b["text"])
                        elif b.get("type") == "tool_use":
                            parts.append(f"[OUTIL: {b.get('name')}]\n{json.dumps(b.get('input', {}), ensure_ascii=False)}")
                        elif b.get("type") == "tool_result":
                            parts.append(f"[RÉSULTAT OUTIL]\n{str(b.get('content', ''))[:1500]}")
                text = "\n".join(parts)
            else:
                text = str(content)
            if text.strip() and role in ("user", "assistant"):
                chunk.append({"role": role, "content": text})
            if len(chunk) >= 8:
                if chunk[-1]["role"] == "assistant" and "error:" not in chunk[-1]["content"].lower():
                    sft_data.append({"messages": chunk})
                chunk = []
    except Exception:
        continue

with open("auto_sft.jsonl", "w", encoding="utf-8") as out:
    for entry in sft_data:
        out.write(json.dumps(entry, ensure_ascii=False) + "\n")
print(f"-> {len(sft_data)} séquences Cline propres extraites.", flush=True)

# ==========================================
# 2. EXTRACTION ÉLARGIE LEAN 4 AVEC CONTEXTE LOCAL COMPLET
# ==========================================
print("\n[2/4] Extraction des preuves Lean 4 du projet...", flush=True)
lean_files = [f for f in glob.glob("**/*.lean", recursive=True) if ".lake" not in f]
pattern = re.compile(
    r"((?:theorem|lemma|instance|example)\s*.*?:\s*.*?=\s*(?:by)?)(.*?)(?=\n(?:theorem|lemma|def|structure|inductive|class|instance|example|section|end|namespace|#|\Z))",
    re.DOTALL
)

grpo_data = []
for filepath in lean_files:
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()
    header = "\n".join([l for l in content.splitlines() if l.startswith(("import ", "open ", "variable ", "universe "))])

    for match in pattern.finditer(content):
        statement = match.group(1).strip()
        proof = match.group(2).strip()
        if not proof or "sorry" in proof or len(proof) < 5:
            continue

        # Inclut les imports + toutes les définitions locales (def, structure, etc.) qui précèdent le théorème
        prefix_context = content[:match.start()].strip()
        if len(prefix_context) > 2500:
            prefix_context = header + "\n\n" + prefix_context[-2000:]

        prompt_text = (
            f"Complète la preuve Lean 4 suivante sans utiliser `sorry`.\n\n"
            f"```lean\n{prefix_context}\n\n{statement}\n  sorry\n```"
        )
        grpo_data.append({"prompt": [{"role": "user", "content": prompt_text}]})

with open("auto_grpo.jsonl", "w", encoding="utf-8") as out:
    for entry in grpo_data:
        out.write(json.dumps(entry, ensure_ascii=False) + "\n")
print(f"-> {len(grpo_data)} preuves Lean valides extraites sur {len(lean_files)} fichiers.", flush=True)

# ==========================================
# 3. CHARGEMENT DE L'ADAPTATEUR EXISTANT (OU DE LA BASE)
# ==========================================
if os.path.exists(CURRENT_ADAPTER):
    base_to_load = CURRENT_ADAPTER
elif os.path.exists("qwen4-lean-grpo-checkpoints"):
    ckpts = sorted(glob.glob("qwen4-lean-grpo-checkpoints/checkpoint-*"), key=os.path.getmtime)
    base_to_load = ckpts[-1] if ckpts else "qwen4-cline-sft"
else:
    base_to_load = "qwen4-cline-sft"

print(f"\n[3/4] Chargement de l'adaptateur existant : {base_to_load}", flush=True)
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=base_to_load,
    gguf_packed=True,
    offload_layers="auto",
    max_seq_length=2048,
)

# ==========================================
# 4. PHASE A : SFT INCRÉMENTAL (1 ÉPOQUE SUR 250 SÉQUENCES RÉCENTES)
# ==========================================
sft_dataset = load_dataset("json", data_files="auto_sft.jsonl", split="train")
if len(sft_dataset) > 250:
    sft_dataset = sft_dataset.select(range(len(sft_dataset) - 250, len(sft_dataset)))

sft_dataset = sft_dataset.map(
    lambda ex: {"text": [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False) for m in ex["messages"]]},
    batched=True
)

sft_trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=sft_dataset,
    args=SFTConfig(
        output_dir="tmp_sft_update",
        dataset_text_field="text",
        max_seq_length=2048,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=1,
        learning_rate=1e-4,
        logging_steps=5,
        bf16=True,
        optim="adamw_8bit",
    ),
)
print("Lancement de la passe SFT incrémentale...", flush=True)
sft_trainer.train()

# ==========================================
# 5. PHASE B : GRPO INCRÉMENTAL (25 DUELS CONTRE LEAN 4)
# ==========================================
print("\n[4/4] Lancement de la passe GRPO contre Lean 4...", flush=True)
RAM_TMP_DIR = "/dev/shm/lean_grpo_tmp"
os.makedirs(RAM_TMP_DIR, exist_ok=True)

lean_env = os.environ.copy()
res_env = subprocess.run(["lake", "env", "printenv", "LEAN_PATH"], cwd=PROJECT_DIR, capture_output=True, text=True)
if res_env.returncode == 0:
    lean_env["LEAN_PATH"] = res_env.stdout.strip()

def verify_single_proof(code):
    if "```lean" in code:
        code = code.split("```lean")[1].split("```")[0]
    elif "```" in code:
        code = code.split("```")[1].split("```")[0]
    with tempfile.NamedTemporaryFile(suffix=".lean", dir=RAM_TMP_DIR, delete=False) as tmp:
        tmp.write(code.encode("utf-8"))
        tmp_path = tmp.name
    try:
        res = subprocess.run(["lean", tmp_path], cwd=PROJECT_DIR, env=lean_env, capture_output=True, text=True, timeout=45)
        if res.returncode == 0 and "sorry" not in code:
            return 2.0 + (0.25 if len(code) < 1500 else 0.0)
        elif res.returncode == 0 and "sorry" in code:
            return 0.1
        else:
            err = res.stderr.count("error:") + res.stdout.count("error:")
            return max(-1.0, -0.25 * max(1, err))
    except subprocess.TimeoutExpired:
        return -1.0
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

def lean_compiler_reward(completions, **kwargs):
    rewards = [verify_single_proof(c[0]["content"]) for c in completions]
    print(f"Vérification Lean -> récompenses : {rewards}", flush=True)
    return rewards

grpo_dataset = load_dataset("json", data_files="auto_grpo.jsonl", split="train").shuffle(seed=42)

grpo_trainer = GRPOTrainer(
    model=model,
    processing_class=tokenizer,
    reward_funcs=lean_compiler_reward,
    train_dataset=grpo_dataset,
    args=GRPOConfig(
        output_dir="tmp_grpo_update",
        learning_rate=3e-6,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        num_generations=2,
        max_prompt_length=1024,
        max_completion_length=512,
        max_steps=25,
        logging_steps=1,
        bf16=True,
    ),
)
grpo_trainer.train()

# ==========================================
# 6. SAUVEGARDE & EXPORT GGUF HORODATÉ
# ==========================================
model.save_pretrained(CURRENT_ADAPTER)
tokenizer.save_pretrained(CURRENT_ADAPTER)
model.save_pretrained_gguf(EXPORT_GGUF_DIR, tokenizer, quantization_method="q8_0")

shutil.rmtree("tmp_sft_update", ignore_errors=True)
shutil.rmtree("tmp_grpo_update", ignore_errors=True)

print(f"\n=== MISE À JOUR TERMINÉE ! ===", flush=True)
print(f"Nouvel adaptateur GGUF prêt pour Unsloth Desktop : {EXPORT_GGUF_DIR}/", flush=True)
