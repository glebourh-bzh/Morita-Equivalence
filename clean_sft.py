import json

clean_data = []
with open("cline_sft_dataset.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        entry = json.loads(line)
        msgs = entry["messages"]
        # Vérifie que le dernier message vient de l'assistant et ne contient pas d'erreur Lean bloquante
        last_msg = msgs[-1]["content"]
        if msgs[-1]["role"] == "assistant" and "error:" not in last_msg.lower():
            clean_data.append(entry)

with open("cline_sft_clean.jsonl", "w", encoding="utf-8") as out:
    for entry in clean_data:
        out.write(json.dumps(entry, ensure_ascii=False) + "\n")

print(f"Exemples conservés après nettoyage : {len(clean_data)} / 1745")
