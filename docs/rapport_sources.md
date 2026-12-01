# Où trouver chaque information pour le rapport

Ce fichier ne contient aucun résultat : il indique, pour chaque critère du barème (sur 20), les
fichiers et les sections du dépôt où se trouve l'information. Les chiffres se citent depuis ces
sources (`results/*.csv`, `runs/<run_id>/`, `experiments/JOURNAL.md`, sortie de `pytest`).

État au 01/12/2026 : **il n'existe pas de rapport écrit dans le dépôt**. Les textes existants sont
le guide de l'oral (`docs/guide/`), le diaporama (`docs/soutenance/project/`), le journal
(`experiments/JOURNAL.md`), `docs/EXPLICATIONS.md` et `docs/CONTEXTE_POUR_CLAUDE.md`. Le « Dossier
de conception » et le « Contrat de données » cités dans `CLAUDE.md` ne sont pas dans le dépôt ; le
contrat est résumé dans `docs/CONTEXTE_POUR_CLAUDE.md`, § 15.

## Modélisation (3 points) — états, actions, transitions, récompenses, terminaison

| Information | Où |
|---|---|
| Observation (12 valeurs, normalisation, μ non observé) | `docs/guide/03_environnement_mdp.md` « Les 12 observations » ; `docs/CONTEXTE_POUR_CLAUDE.md` § 6 ; code `env/f1_env.py` |
| Actions (continues, `pedal`, `discrete9`) | `docs/guide/03_environnement_mdp.md` « Les actions » ; `docs/guide/07_questions_du_professeur.md` Q8 (pédale unique) |
| État discrétisé des tabulaires (768 états v1, 5760 états v2) | `agents/discretize.py` (docstring) ; `docs/EXPLICATIONS.md` « SARSA et Monte-Carlo » et « Série v2 : pourquoi le premier essai a échoué » |
| Transitions : modèle bicyclette, cercle de friction, voiture F1 | `docs/guide/02_simulateur_et_voiture.md` (toutes sections) ; `CLAUDE.md` « Modèle physique » ; `docs/CONTEXTE_POUR_CLAUDE.md` § 4 ; code `sim/car.py` |
| Récompense terme par terme (formule LaTeX) | `docs/guide/03_environnement_mdp.md` « La récompense, terme par terme » ; `docs/guide/07_questions_du_professeur.md` Q10 |
| Terminaison et troncature, validation d'un tour | `docs/guide/03_environnement_mdp.md` « Un épisode, du départ à la fin » ; `docs/guide/07_questions_du_professeur.md` Q11, Q12 |
| Circuits (générés, 17 réels d'entraînement, 8 F1 de test) | `docs/guide/02_simulateur_et_voiture.md` « Circuits et capteurs » ; `docs/CONTEXTE_POUR_CLAUDE.md` § 5 ; `data/f1_tracks_tum/SOURCE.md` |

## Environnement (3 points) — cohérence, tests, cas limites, reproductibilité

| Information | Où |
|---|---|
| Nombre de tests et résultat, cas limites couverts | `docs/TESTS.md` (tableaux) ; refaire avec `pytest -q` |
| Conformité Gymnasium (`check_env`) | `docs/TESTS.md` ; `tests/test_env.py` |
| Déterminisme pour une graine | `docs/TESTS.md` (lignes « Déterminisme ») |
| Débit du simulateur (pas/s) | `CLAUDE.md` « Contraintes matérielles » ; `tools/benchmark.py` |
| Reproduire : commandes, configs, graines | `README.md` « Reproduire les résultats » ; `requirements.txt` (versions) |
| Défauts trouvés et corrigés | `docs/CONTEXTE_POUR_CLAUDE.md` § 12 ; `docs/guide/05_protocole_et_resultats.md` « Défauts repérés et corrigés » ; `experiments/JOURNAL.md` « Correction : évaluation v2 refaite depuis la ligne de départ » |

## Implémentation AR (5 points) — algorithme correct, mises à jour justifiées, exploration/exploitation

| Information | Où |
|---|---|
| Formules de mise à jour des 11 algorithmes (LaTeX) | `docs/guide/04_algorithmes.md` « Récapitulatif : toutes les formules » ; diaporama `slides/formules.html`, `slides/profondes.html`, `slides/annexe.html` |
| Tabulaires : Q-Learning, SARSA, Monte-Carlo | `docs/guide/04_algorithmes.md` « Les tables et leurs trois cibles » ; `docs/EXPLICATIONS.md` « Q-Learning : act() et update() », « SARSA et Monte-Carlo » ; code `agents/qlearning.py`, `agents/sarsa.py`, `agents/monte_carlo.py`, `agents/tabular.py` |
| Méthodes de valeur profondes (DQN, QR-DQN, Deep SARSA, Deep MC) | `docs/guide/04_algorithmes.md` « Les réseaux qui apprennent la valeur des actions » ; `docs/EXPLICATIONS.md` « Deep SARSA et Deep Monte-Carlo » ; code `agents/deep_value.py` |
| Acteurs-critiques (PPO, SAC, TD3, TQC) | `docs/guide/04_algorithmes.md` « Les mises à jour des acteurs-critiques » ; `agents/train.py`, `agents/algorithms.py` |
| Exploration / exploitation, valeurs réelles (ε, entropie, bruit) | `docs/EXPLORATION.md` ; `docs/guide/01_apprentissage_par_renforcement.md` « Explorer et exploiter », « Sur politique et hors politique » |
| Tests qui vérifient les mises à jour | `docs/TESTS.md` « Tests des algorithmes » |
| Hyperparamètres réellement utilisés | `runs/<run_id>/config.yaml` (bloc `hyperparams`) ; `tools/make_configs.py` |

## Expérimentation (4 points) — référence, métriques, paramètres, interprétation

| Information | Où |
|---|---|
| Références sans apprentissage (pilote classique, trajectoire idéale) | `docs/CONTEXTE_POUR_CLAUDE.md` § 7 ; `docs/guide/04_algorithmes.md` « Les pilotes de référence » ; `docs/guide/07_questions_du_professeur.md` Q23 |
| Protocole (graines, meilleur checkpoint, test sur circuits jamais vus, μ ∈ {1,0 ; 0,8 ; 0,6}) | `docs/guide/05_protocole_et_resultats.md` « Comment on construit une comparaison » ; `docs/CONTEXTE_POUR_CLAUDE.md` § 9 |
| Métriques et colonnes | `README.md` « Reproduire les résultats » (Métriques) ; `docs/CONTEXTE_POUR_CLAUDE.md` § 15 |
| Résultats série v1 | `experiments/JOURNAL.md` « Bilan du 21/11/2026 », « Évaluation des meilleurs checkpoints », « Circuits de F1 réels » ; `results/eval.csv`, `results/eval_best.csv`, `results/eval_f1.csv` ; `results/figures*/` |
| Résultats série v2 (tableau des tours bouclés, temps au tour) | `experiments/JOURNAL.md` « Correction : évaluation v2 refaite depuis la ligne de départ » (chiffres en vigueur) ; `results/eval_f1_v2.csv` ; `docs/guide/08_bilan_serie_v2.md` « Le résultat principal », « Circuit par circuit », « Le temps au tour » |
| Courbes d'apprentissage (moyenne ± écart-type) | `results/figures_v2/learning_curves_selection.png` (PPO ×3, TQC, Deep MC) ; `results/figures_v2/learning_reward.png` (13 conditions) ; données `runs/*/progress.csv` |
| Robustesse à μ | `results/figures_v2/robustness_mu.png`, `robustness_lap_time.png` ; diaporama `slides/robustesse.html` |
| Interprétation, échecs, entraînement ≠ généralisation | `experiments/JOURNAL.md` « Série v2 — fin des entraînements… » (Lecture, Échecs) ; `docs/guide/08_bilan_serie_v2.md` « Comment les agents échouent », « Bien apprendre n'est pas bien généraliser », « Ce qu'on peut affirmer, et ce qu'on ne peut pas » |
| Pourquoi certains algorithmes n'ont qu'une graine | `docs/guide/08_bilan_serie_v2.md` « Pourquoi certains algorithmes n'ont qu'une graine » ; `tools/run_v2_reduced.sh` (en-tête) |

## Qualité logicielle (2 points) — code organisé, README, exécution, démonstration

| Information | Où |
|---|---|
| Arborescence et rôle de chaque fichier | `CLAUDE.md` « Arborescence » ; `docs/guide/06_code_et_application.md` « Où trouver quoi » ; `docs/CONTEXTE_POUR_CLAUDE.md` § 3 |
| Installation, commandes, tests | `README.md` |
| Application (7 pages) et serveur | `docs/guide/06_code_et_application.md` « Les sept pages » ; `docs/CONTEXTE_POUR_CLAUDE.md` § 11 |
| Dossier de remise | `tools/make_submission.sh` (contenu détaillé en en-tête) |

## Rapport et soutenance (3 points) — rigueur, clarté, limites, réponses aux questions

| Information | Où |
|---|---|
| Limites | `docs/CONTEXTE_POUR_CLAUDE.md` § 14 ; `docs/guide/05_protocole_et_resultats.md` « Limites à dire à l'oral » ; `docs/guide/08_bilan_serie_v2.md` « Ce qu'on peut affirmer, et ce qu'on ne peut pas » |
| Diaporama (20 diapositives + annexe) | `docs/soutenance/project/` |
| Questions préparées | `docs/guide/07_questions_du_professeur.md` (25 questions) ; `docs/guide/08_bilan_serie_v2.md` « Questions à préparer » |
| Références bibliographiques | `README.md` « Références » |

## Questions de soutenance du barème → réponse dans le dépôt

| Question | Où |
|---|---|
| Pourquoi avoir choisi cet algorithme ? | `docs/guide/04_algorithmes.md` ; `docs/guide/07_questions_du_professeur.md` Q16, Q17 |
| Comment avez-vous défini les états et actions ? | `docs/guide/03_environnement_mdp.md` ; Q4, Q8 |
| Que se passe-t-il si ε reste élevé ? | Principe : `docs/guide/01_apprentissage_par_renforcement.md` « Explorer et exploiter » ; valeurs : `docs/EXPLORATION.md`. **Aucune expérience du projet ne fait varier ε** : la réponse ne peut être que théorique. |
| Différence entre Q-Learning et SARSA ? | Q13 ; `docs/guide/04_algorithmes.md` « Les tables et leurs trois cibles » ; `docs/EXPLORATION.md` |
| Rôle de γ ? | Q9 |
| Comment avez-vous vérifié que l'agent a appris ? | `results/figures_v2/learning_curves_selection.png` ; test sur circuits jamais vus (`results/eval_f1_v2.csv`) ; Q25 |
| Quelle politique de référence ? | Q23 ; `docs/CONTEXTE_POUR_CLAUDE.md` § 7 |
| Résultats stables avec d'autres graines ? | Q19 ; colonne « Par graine » des tableaux v2 de `experiments/JOURNAL.md` |
| Limites du simulateur ? | `docs/CONTEXTE_POUR_CLAUDE.md` § 14 ; `docs/guide/05_protocole_et_resultats.md` « Limites à dire à l'oral » |
| Que feriez-vous avec une semaine supplémentaire ? | Seulement une ligne : `experiments/JOURNAL.md`, « Décision : série v2 close. Pistes si on continue… ». Pas de section dédiée. |
