import os, json, glob

session_files = glob.glob(os.path.expanduser("~/.cline/data/sessions/*/*.messages.json"))
dataset = []

for f in session_files:
    try:
        with open(f, "r", encoding="utf-8") as file:
            data = json.load(file)

        # Si le JSON est un dictionnaire, on récupère la liste interne des messages
        if isinstance(data, dict):
            history = data.get("messages") or data.get("history") or list(data.values())
        else:
            history = data

        chunk = []
        for msg in history:
            # Si le message est lui-même une chaîne JSON encodée, on la décode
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
                dataset.append({"messages": chunk})
                chunk = []

        if len(chunk) >= 4:
            dataset.append({"messages": chunk})
    except Exception as e:
        print(f"Erreur sur {f}: {e}")

with open("cline_sft_dataset.jsonl", "w", encoding="utf-8") as out:
    for entry in dataset:
        out.write(json.dumps(entry, ensure_ascii=False) + "\n")

print(f"Sessions trouvées : {len(session_files)} | Exemples SFT générés : {len(dataset)}")
