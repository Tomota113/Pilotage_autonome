#!/usr/bin/env bash
# Produit le dossier compressé de remise : F1-RL-Lab_remise.zip (à la racine du dépôt).
#
# Contenu :
# - le code source et les fichiers suivis par git (sim/, env/, agents/, server/, tools/, app/ sans
#   node_modules, tests/, tracks/, configs/, docs/, data/, experiments/JOURNAL.md, README.md,
#   requirements.txt, pytest.ini), sauf les consignes de travail PROMPT_*.md ;
# - l'application compilée (app/dist, reconstruite ici avec `npm run build`) ;
# - les résultats qui permettent de vérifier les chiffres sans réentraîner : results/*.csv (sans
#   les copies .bak), results/figures*/, et pour chaque run runs/<run_id>/config.yaml et
#   progress.csv (courbes d'apprentissage) ;
# - les replays de la démonstration principale : ceux listés dans results/eval_f1_v2.csv
#   (pilotes de référence et meilleure graine de chaque condition sur les 8 circuits F1).
# - les seuls checkpoints évalués (colonne checkpoint de results/*.csv) : un ou deux par run,
#   ≈ 50 Mo ; ils suffisent pour refaire les évaluations et les figures sans réentraîner.
# Exclus : .venv, node_modules, les autres checkpoints (plusieurs Go), les autres replays (dont les
# 1,7 Go de la vitrine eval_showcase_v2.csv), les runs d'essai ou interrompus (runs/_*).
#
# Usage : tools/make_submission.sh       (aucun entraînement n'est lancé)
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
OUT="$ROOT/F1-RL-Lab_remise.zip"
NAME=F1-RL-Lab
PY="${PYTHON:-.venv/bin/python}"

echo "Compilation de l'application (app/dist)…"
npm --prefix app run build > /dev/null

LIST=$(mktemp)
STAGE=$(mktemp -d)
trap 'rm -f "$LIST"; rm -rf "$STAGE"' EXIT

# 1. Fichiers suivis par git (code, configs, circuits, docs, tests…)
git ls-files | grep -v -E '^PROMPT_[^/]*\.md$' > "$LIST"
# 2. Application compilée
find app/dist -type f >> "$LIST"
# 3. Résultats agrégés et figures
find results -maxdepth 1 -type f -name '*.csv' >> "$LIST"
find results -path 'results/figures*' -type f -name '*.png' >> "$LIST"
# 4. Configuration et progression de chaque run réel (les dossiers runs/_* sont des essais)
find runs -mindepth 2 -maxdepth 2 \( -name config.yaml -o -name progress.csv \) -not -path 'runs/_*' >> "$LIST"
# 5. Replays de la démonstration (circuits F1), d'après la colonne replay_path
"$PY" - >> "$LIST" <<'EOF'
import csv
from pathlib import Path

with open("results/eval_f1_v2.csv", encoding="utf-8", newline="") as f:
    paths = sorted({row["replay_path"] for row in csv.DictReader(f) if row.get("replay_path")})
missing = [p for p in paths if not Path(p).is_file()]
if missing:
    raise SystemExit(f"replays manquants : {missing[:5]}…")
print("\n".join(paths))
EOF
# 6. Checkpoints évalués, d'après la colonne checkpoint des fichiers d'évaluation
"$PY" - >> "$LIST" <<'EOF'
import csv
from pathlib import Path

paths = set()
for eval_csv in sorted(Path("results").glob("*.csv")):
    with open(eval_csv, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            checkpoint, run_id = row.get("checkpoint"), row.get("run_id")
            if checkpoint and checkpoint != "none" and run_id:
                found = list(Path("runs", run_id, "checkpoints").glob(f"{checkpoint}.*"))
                if not found:
                    raise SystemExit(f"checkpoint manquant : {run_id}/{checkpoint} ({eval_csv})")
                paths.update(found)
print("\n".join(sorted(map(str, paths))))
EOF

# Tout est placé sous un dossier racine F1-RL-Lab/ dans l'archive
mkdir -p "$STAGE/$NAME"
rsync -a --files-from="$LIST" "$ROOT/" "$STAGE/$NAME/"
rm -f "$OUT"
(cd "$STAGE" && zip -q -r -9 "$OUT" "$NAME")

echo "$OUT"
echo "fichiers : $(wc -l < "$LIST")"
echo "taille   : $(du -h "$OUT" | cut -f1) compressé, $(du -sh "$STAGE/$NAME" | cut -f1) décompressé"
