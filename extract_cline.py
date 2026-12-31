import os, json, glob

tasks_dir = os.path.expanduser("~/.config/VSCodium/User/globalStorage/saoudrizwan.claude-dev/tasks")
task_folders = [f for f in glob.glob(os.path.join(tasks_dir, "*")) if os.path.isdir(f)]

print(f"Nombre de dossiers de tâches trouvés : {len(task_folders)}")

dataset = []

for folder in task_folders:
    api_file = os.path.join(folder, "api_conversation_history.json")
    if not os.path.exists(api_file):
        continue

    with open(api_file, "r", encoding="utf-8") as f:
        history = json.load(f)

    print(f"Dossier {os.path.basename(folder)} -> {len(history)} messages bruts")

    # Découpage d'une longue session en séquences de 6 à 12 échanges
    current_chunk = []
    for msg in history:
        role = msg.get("role")
        content = msg.get("content")

        # Extraction universelle (texte, appels d'outils, code Lean)
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, dict):
                    if "text" in block:
                        parts.append(block["text"])
                    elif block.get("type") == "tool_use":
                        parts.append(f"[OUTIL: {block.get('name')}]\n{json.dumps(block.get('input', {}), ensure_ascii=False)}")
                    elif block.get("type") == "tool_result":
                        parts.append(f"[RÉSULTAT OUTIL]\n{str(block.get('content', ''))[:1500]}")
            text = "\n".join(parts)
        else:
            text = str(content)

        if text.strip():
            current_chunk.append({"role": role, "content": text})

        # Dès qu'on a un bloc cohérent de 8 messages, on l'enregistre comme un exemple
        if len(current_chunk) >= 8:
            dataset.append({"messages": current_chunk})
            current_chunk = []

    if len(current_chunk) >= 4:
        dataset.append({"messages": current_chunk})

with open("cline_lean_dataset.jsonl", "w", encoding="utf-8") as out:
    for entry in dataset:
        out.write(json.dumps(entry, ensure_ascii=False) + "\n")

print(f"Séquences d'entraînement générées : {len(dataset)}")
