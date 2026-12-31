import os
import re
import json
import glob

# Scanne tous les fichiers .lean du projet en ignorant le dossier caché .lake
lean_files = [f for f in glob.glob("**/*.lean", recursive=True) if ".lake" not in f]

# Capture les théorèmes et lemmes suivis de leur preuve
pattern = re.compile(
    r"((?:theorem|lemma)\s+[a-zA-Z0-9_'.]+.*?:=\s*(?:by)?)(.*?)(?=\n(?:theorem|lemma|def|structure|inductive|class|instance|section|end|namespace|#|\Z))",
    re.DOTALL
)

dataset = []

for filepath in lean_files:
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    # Récupère les imports, open et variables en haut du fichier pour donner tout le contexte à Qwen4
    header_lines = [
        line for line in content.splitlines()
        if line.startswith(("import ", "open ", "variable ", "universe "))
    ]
    header = "\n".join(header_lines)

    for match in pattern.finditer(content):
        statement = match.group(1).strip()
        proof = match.group(2).strip()

        # On ignore les preuves vides ou incomplètes contenant 'sorry'
        if not proof or "sorry" in proof:
            continue

        prompt_text = (
            f"Complète la preuve Lean 4 suivante sans utiliser `sorry`.\n\n"
            f"```lean\n{header}\n\n{statement}\n  sorry\n```"
        )

        dataset.append({
            "prompt": [{"role": "user", "content": prompt_text}],
            "reference_proof": proof,
            "file": filepath
        })

with open("lean_grpo_dataset.jsonl", "w", encoding="utf-8") as out:
    for entry in dataset:
        out.write(json.dumps(entry, ensure_ascii=False) + "\n")

print(f"Fichiers .lean scannés : {len(lean_files)}")
print(f"Théorèmes et lemmes valides extraits : {len(dataset)}")
