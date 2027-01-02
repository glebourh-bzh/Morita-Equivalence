import os
from datasets import load_dataset
from unsloth import FastLanguageModel
from trl import SFTConfig, SFTTrainer

# Compatibilité ROCm RX 7600 XT
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "11.0.2")

# Chemin exact vers la PARTIE 1 de votre modèle déjà en cache (il chargera la partie 2 tout seul)
GGUF_PART1 = "/home/glebourh/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen4-35B-A3B-GGUF",
    gguf_file="UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
    gguf_packed=True,
    offload_layers="auto",
    max_seq_length=2048,  # Réduit de 4096 -> 2048 (gain de vitesse x3 à x4)
)

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_alpha=16,
    use_gradient_checkpointing="unsloth",
)

# Formatage de vos 733 conversations Cline avec le template officiel de Qwen4
dataset = load_dataset("json", data_files="cline_sft_clean.jsonl", split="train")

def format_prompts(examples):
    texts = [
        tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        for msgs in examples["messages"]
    ]
    return {"text": texts}

dataset = dataset.map(format_prompts, batched=True)

trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=dataset,
    args=SFTConfig(
        output_dir="qwen4-cline-sft-checkpoints",
        dataset_text_field="text",
        max_seq_length=4096,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=2,
        learning_rate=2e-4,
        logging_steps=5,
        bf16=True,
        optim="adamw_8bit",
    ),
)

print("Démarrage de l'entraînement SFT sur vos 733 séquences Cline...")
trainer.train()

# Sauvegarde de l'adaptateur LoRA pour l'enchaîner directement avec train_lean_grpo.py
model.save_pretrained("qwen4-cline-sft")
tokenizer.save_pretrained("qwen4-cline-sft")
print("Terminé ! Adaptateur SFT sauvegardé dans le dossier : qwen4-cline-sft")
