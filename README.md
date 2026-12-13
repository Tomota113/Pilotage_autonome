<div align="center">

# 🏎️ F1-RL Lab — Deep Reinforcement Learning for Autonomous Formula 1 Driving

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20RL-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Algorithms](https://img.shields.io/badge/Algorithms-11%20RL%20%2B%202%20Baselines-0F766E?style=for-the-badge)](agents/)
[![Circuits](https://img.shields.io/badge/F1%20Tracks-8%20Unseen%20TUM%20FTM-B45309?style=for-the-badge)](tracks/)

**Systematic benchmark of 11 Reinforcement Learning algorithms against 2 classical controllers on a custom 2D F1 physics simulator, testing zero-shot generalization on 8 unseen real Formula 1 circuits under degrading tire grip.**

</div>

### Executive Summary (English)

- **Scope:** Compares **11 RL algorithms** (`PPO`, `SAC`, `TD3`, `TQC`, `DQN`, `QR-DQN`, `Deep SARSA`, `Deep Monte-Carlo`, tabular `Q-Learning`, `SARSA`, `Monte-Carlo`) against **2 classical non-learning controllers** (Classical Driver & Ideal-Trajectory Driver).
- **Zero-Shot Evaluation Protocol:** Trained on 17 real tracks and evaluated zero-shot across **8 unseen real F1 circuits** (Monza, Spa, Silverstone, Suzuka, Hungaroring, Barcelona, Red Bull Ring, Zandvoort — converted from TUM FTM `racetrack-database`) across 3 grip levels (`μ = 1.0`, `0.8`, `0.6`).
- **Key Verified Findings (`results/eval_f1_v2.csv`, 72 episodes/condition):**
  - **PPO (domain-randomized grip `μ`):** **22 / 72** completed laps on unseen F1 tracks (`13/24` at `μ=1.0`, `9/24` at `μ=0.8`).
  - **PPO (2×64 network):** **15 / 72** completed laps (`10/24` at `μ=1.0`, `5/24` at `μ=0.8`).
  - **TQC & PPO (2×256):** **11 / 72** each; **Deep Monte-Carlo:** **7 / 72**.
  - Honest comparison against classical baselines (`24/24` and `23/24`): highlights the gap in zero-shot out-of-distribution generalization and low-grip (`μ=0.6`) transfer.
- **Full-Stack Telemetry App:** Interactive **FastAPI + React** replay inspector displaying live track trajectories, throttle/steering telemetry, and per-frame neural activations / Q-values.

*Full technical documentation, reproduction commands, experiment journal, and academic references follow below in French.*

---

# F1-RL Lab

Projet de L3 Intelligence Artificielle : des agents d'apprentissage par
renforcement profond apprennent à piloter une monoplace sur des circuits 2D.
Le projet compare onze algorithmes (Q-Learning, SARSA, Monte-Carlo, DQN, QR-DQN, Deep SARSA,
Deep Monte-Carlo, PPO, SAC, TD3, TQC) à deux pilotes sans apprentissage (pilote classique,
pilote trajectoire idéale) et mesure leur robustesse à une baisse d'adhérence.

## Installation

Python 3.11 ou plus récent, Node.js 18 ou plus récent (pour l'application). Versions installées
dans l'environnement du projet au 01/12/2026 : Python 3.14.4, Node.js 24.18.0, et les bibliothèques
de `requirements.txt` (versions exactes).

```bash
python3 -m venv .venv
source .venv/bin/activate
# PyTorch en version CPU (le PC n'a pas de GPU utile ; la version CUDA pèse plusieurs Go)
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
npm --prefix app install
```

Toutes les commandes `python`, `pytest` et `uvicorn` ci-dessous supposent l'environnement
activé : taper `source .venv/bin/activate` dans le terminal (avec `source` : le fichier ne
s'exécute pas directement). Sinon, un autre Python du PATH (par exemple celui de
PlatformIO) est utilisé et il manque les dépendances : préfixer alors par `.venv/bin/`.

## Lancer les tests

```bash
pytest                 # Python (simulateur, environnement, agents, serveur)
npm --prefix app test  # parties pures de l'application
```

## Commandes principales

| But | Commande |
|-----|----------|
| Régénérer les circuits | `python -m tools.generate_tracks` |
| Vérifier un fichier du contrat | `python tools/validate.py tracks/*.json results/eval.csv` |
| Mesurer le débit du simulateur | `python -m tools.benchmark` |
| Régénérer les 24 configurations | `python -m tools.make_configs` |
| Un entraînement | `python -m agents.train configs/ppo_mufixe_s0.yaml` (`--steps 20000` pour un essai court) |
| Les entraînements de la nuit | `systemd-inhibit --what=sleep tools/run_night.sh` (reprend là où il s'est arrêté) |
| Une partie seulement | `tools/run_night.sh configs/sac_*.yaml` |
| Évaluer un checkpoint | `python -m agents.evaluate runs/<run_id>/checkpoints/step_1000000.zip --tracks gen_10 --mu 1.0 0.6 --with-activations` |
| Évaluer tous les runs + le pilote classique | `python -m tools.evaluate_all` |
| Figures | `python -m tools.plots` (PNG dans `results/figures/`) |
| Serveur + application (développement) | `tools/start_app.sh` puis http://localhost:5173 (Ctrl+C arrête les deux) |
| Application compilée, une seule adresse | `npm --prefix app run build` (une fois) puis `.venv/bin/uvicorn server.app:app --port 8000` et http://localhost:8000 |
| Dossier de remise (zip) | `tools/make_submission.sh` → `F1-RL-Lab_remise.zip` (code, application compilée, résultats, checkpoints évalués, replays des circuits F1 ; ≈ 81 Mo) |

Sans serveur, l'application affiche des données factices `fixture_*.json`,
signalées « FIXTURE » à l'écran : elles ne doivent jamais servir en démonstration.

## Reproduire les résultats

Les résultats présentés (série v2 : voiture F1, 17 circuits réels d'entraînement, 8 circuits de F1
jamais vus en test) se refont avec quatre commandes, environnement activé.

```bash
# 1. Entraîner une condition pour une graine (exemple : PPO μ variable, graine 0)
python -m agents.train configs/ppo_f1_mualea_s0.yaml
# 2. Évaluer tous les runs et les deux pilotes de référence sur les 8 circuits F1 (μ = 1,0 ; 0,8 ; 0,6)
python -m tools.evaluate_f1 --series v2          # -> results/eval_f1_v2.csv
# 3. Figures
python -m tools.plots --series v2                # -> results/figures_v2/*.png
# 4. Application (serveur + interface)
tools/start_app.sh                               # puis http://localhost:5173
```

- **Configurations** : `configs/<condition>_f1*_s{0,1,2}.yaml`, une par condition et par graine
  (générées par `python -m tools.make_configs`). Conditions : `ppo_f1`, `ppo_f1_mualea`,
  `ppo_f1_net64`, `sac_f1`, `td3_f1`, `tqc_f1`, `dqn_f1`, `qrdqn_f1`, `deep_sarsa_f1`,
  `deep_mc_f1`, `qlearning_f1`, `sarsa_f1`, `montecarlo_f1`.
- **Graines** : 0, 1 et 2 (champ `seed` de la config). La graine fixe l'environnement, le réseau
  et l'exploration : le simulateur est déterministe pour une graine donnée (voir `docs/TESTS.md`).
  SAC, TD3, QR-DQN et Deep SARSA n'ont été entraînés qu'avec la graine 0 (choix noté le 22/11/2026
  dans le journal). La série a été lancée par `tools/run_v2_reduced.sh`.
- **Configuration réellement utilisée** : chaque run recopie sa configuration dans
  `runs/<run_id>/config.yaml` ; c'est elle qui fait foi. Les budgets sont dans les configs : par
  exemple TQC fait 1 M de pas avec la graine 0 et 500 000 avec les graines 1 et 2
  (`tools/make_configs.py`, `F1_SEED_BUDGETS`).
- **Métriques** : pendant l'entraînement, `runs/<run_id>/progress.csv` (récompense moyenne,
  taux de tours, temps au tour, sorties par épisode ; évaluation déterministe tous les 100 000 pas,
  5 épisodes) ; en test, `results/eval_f1_v2.csv` (issue de l'épisode, temps au tour, par circuit,
  μ et graine).
- **Journal** : `experiments/JOURNAL.md` note chaque run (date, `run_id`, configuration, graine,
  résultat mesuré, décision), dont les tableaux de résultats de la série v2.
- **Durée** (PC Intel Core i3-1115G4, sans GPU, plusieurs runs en parallèle) : d'environ 0,3 h
  (Deep MC, 1,5 M pas) à 13 h (TQC, 1 M pas) par run, d'après la colonne `wall_time_s` des
  `progress.csv`. Pour un essai rapide : `--steps 20000`.
- **Exploration** et paramètres de chaque algorithme : `docs/EXPLORATION.md`.

## Circuits de F1 réels

Les 8 circuits `tracks/f1_*.json` (Monza, Spa, Silverstone, Suzuka, Hungaroring, Barcelone,
Red Bull Ring, Zandvoort) sont convertis par `python -m tools.import_f1_tracks` depuis la base
publique **racetrack-database** de l'Université technique de Munich (TUM FTM,
https://github.com/TUMFTM/racetrack-database), sous licence LGPL-3.0 : voir
`data/f1_tracks_tum/SOURCE.md`. Évaluation de tous les agents : `python -m tools.evaluate_f1`.

## Organisation

- `docs/EXPLICATIONS.md` : ce qui a été fait à chaque mission, et pourquoi.
- `CLAUDE.md` : arborescence, modèle physique, règles du projet.
- `experiments/JOURNAL.md` : journal des expériences (chaque run réel, avec son `run_id`).
- `docs/TESTS.md` : les tests et les cas limites qu'ils couvrent.
- `docs/EXPLORATION.md` : exploration et exploitation, algorithme par algorithme, avec les vraies valeurs.
- `docs/rapport_sources.md` : où trouver chaque information demandée par le barème.

## Références

Ouvrage de référence

- Sutton, R. S. et Barto, A. G. (2018). *Reinforcement Learning: An Introduction*, 2e édition.
  MIT Press. ISBN 978-0-262-03924-6. http://incompleteideas.net/book/the-book-2nd.html

Articles d'origine des algorithmes utilisés

- Q-Learning : Watkins, C. J. C. H. et Dayan, P. (1992). Q-learning. *Machine Learning*, 8,
  279–292. https://doi.org/10.1007/BF00992698
- SARSA : Rummery, G. A. et Niranjan, M. (1994). *On-line Q-learning using connectionist systems*.
  Rapport technique CUED/F-INFENG/TR 166, Université de Cambridge.
- DQN : Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A. A., Veness, J., Bellemare, M. G., Graves, A.,
  Riedmiller, M., Fidjeland, A. K., Ostrovski, G., Petersen, S., Beattie, C., Sadik, A.,
  Antonoglou, I., King, H., Kumaran, D., Wierstra, D., Legg, S. et Hassabis, D. (2015). Human-level
  control through deep reinforcement learning. *Nature*, 518(7540), 529–533.
  https://doi.org/10.1038/nature14236
- QR-DQN : Dabney, W., Rowland, M., Bellemare, M. G. et Munos, R. (2018). Distributional
  Reinforcement Learning with Quantile Regression. *AAAI-18*, 32(1), 2892–2901.
  https://doi.org/10.1609/aaai.v32i1.11791 (arXiv:1710.10044)
- PPO : Schulman, J., Wolski, F., Dhariwal, P., Radford, A. et Klimov, O. (2017). Proximal Policy
  Optimization Algorithms. arXiv:1707.06347. https://arxiv.org/abs/1707.06347
- SAC : Haarnoja, T., Zhou, A., Abbeel, P. et Levine, S. (2018). Soft Actor-Critic: Off-Policy
  Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor. *ICML 2018*, PMLR 80,
  1861–1870. https://proceedings.mlr.press/v80/haarnoja18b.html
- SAC, réglage automatique de l'entropie (utilisé ici par SAC et TQC, `ent_coef="auto"`) :
  Haarnoja, T., Zhou, A., Hartikainen, K., Tucker, G., Ha, S., Tan, J., Kumar, V., Zhu, H.,
  Gupta, A., Abbeel, P. et Levine, S. (2018). Soft Actor-Critic Algorithms and Applications.
  arXiv:1812.05905. https://arxiv.org/abs/1812.05905
- TD3 : Fujimoto, S., van Hoof, H. et Meger, D. (2018). Addressing Function Approximation Error in
  Actor-Critic Methods. *ICML 2018*, PMLR 80, 1587–1596.
  https://proceedings.mlr.press/v80/fujimoto18a.html
- TQC : Kuznetsov, A., Shvechikov, P., Grishin, A. et Vetrov, D. (2020). Controlling Overestimation
  Bias with Truncated Mixture of Continuous Distributional Quantile Critics. *ICML 2020*, PMLR 119,
  5556–5566. https://proceedings.mlr.press/v119/kuznetsov20a.html

Deep SARSA et Deep Monte-Carlo (`agents/deep_value.py`) sont les méthodes SARSA et Monte-Carlo du
livre de Sutton et Barto, avec la table remplacée par un réseau : pas d'article d'origine propre.

Bibliothèques et données

- Gymnasium : documentation https://gymnasium.farama.org/ ; Towers, M., Kwiatkowski, A., Terry, J.,
  Balis, J. U., De Cola, G., Deleu, T., Goulão, M., Kallinteris, A., Krimmel, M., KG, A.,
  Perez-Vicente, R., Pierré, A., Schulhoff, S., Tai, J. J., Tan, H. et Younis, O. G. (2024).
  Gymnasium: A Standard Interface for Reinforcement Learning Environments. arXiv:2407.17032.
- Stable-Baselines3 : documentation https://stable-baselines3.readthedocs.io/ ; Raffin, A., Hill, A.,
  Gleave, A., Kanervisto, A., Ernestus, M. et Dormann, N. (2021). Stable-Baselines3: Reliable
  Reinforcement Learning Implementations. *Journal of Machine Learning Research*, 22(268), 1–8.
  https://jmlr.org/papers/v22/20-1364.html
- sb3-contrib (TQC, QR-DQN) : documentation https://sb3-contrib.readthedocs.io/
- TUM racetrack-database : Institut de technique automobile (FTM), Université technique de Munich.
  https://github.com/TUMFTM/racetrack-database, licence LGPL-3.0, consulté le 21/11/2026 (contact
  indiqué : Alexander Heilmeier). Le dépôt ne demande pas de citer d'article.
- NumPy https://numpy.org/doc/ ; Matplotlib https://matplotlib.org/stable/ ; PyTorch
  https://pytorch.org/docs/
