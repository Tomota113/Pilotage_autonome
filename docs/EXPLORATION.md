# Exploration et exploitation, algorithme par algorithme

Valeurs relevées le 01/12/2026 dans le code (`agents/`), dans les `config.yaml` **réellement
utilisés** par les runs (`runs/<run_id>/config.yaml`) et, quand la config ne fixe rien, dans les
valeurs par défaut des bibliothèques installées (Stable-Baselines3 2.9.2, sb3-contrib 2.9.2,
lues avec `inspect.signature`). Les « pas » sont des décisions de l'agent (une toutes les 0,05 s).

## Série v2 (voiture F1, circuits F1 réels)

| Algorithme | Mécanisme d'exploration | Valeurs | D'où vient la valeur |
|---|---|---|---|
| Q-Learning, SARSA, Monte-Carlo (tabulaires, 5760 états) | ε-greedy, ε décroît linéairement | ε : 1,0 → 0,05 en **1 000 000 pas**, puis 0,05 constant (budget 3 M pas) | `agents/tabular.py` (ε de départ et final) ; `hyperparams.epsilon_decay_steps: 1000000` des configs |
| DQN | ε-greedy linéaire (SB3) + 10 000 premiers pas en actions uniformes | ε : 1,0 → 0,05 sur 20 % du budget de 1,5 M = **300 000 pas** | `exploration_fraction: 0.2`, `learning_starts: 10000` (config) ; ε initial 1,0 et final 0,05 (défauts SB3) |
| QR-DQN | ε-greedy linéaire (sb3-contrib) + 10 000 pas uniformes | ε : 1,0 → **0,01** sur **300 000 pas** | `exploration_fraction: 0.2` (config) ; ε final 0,01 (défaut sb3-contrib, différent de DQN) |
| Deep SARSA, Deep Monte-Carlo | ε-greedy linéaire (écrit à la main) | ε : 1,0 → 0,05 en **200 000 pas** (budget 1,5 M) | défauts de `agents/deep_value.py` (la config ne les change pas) |
| PPO (μ fixe, μ variable, 2 × 64, 2 × 256) | politique stochastique gaussienne : l'action est tirée dans N(μ(s), σ²) ; σ est appris | log σ initial = 0 (σ = 1 sur chaque commande) ; **coefficient d'entropie = 0** (pas de bonus d'entropie) ; 4 environnements en parallèle | défauts SB3 (`ent_coef=0.0`, `log_std_init=0.0`) ; `n_envs: 4` des configs |
| SAC, TQC | politique stochastique (gaussienne écrasée par tanh), **entropie réglée automatiquement** + 10 000 pas uniformes | `ent_coef="auto"` (valeur initiale 1,0, ajustée en continu), entropie cible = −dim(A) = **−2** (actions `pedal` : volant, pédale) | défauts SB3 / sb3-contrib ; `learning_starts: 10000` (config) |
| TD3 | politique déterministe + **bruit gaussien ajouté à l'action** + 10 000 pas uniformes | bruit N(0 ; 0,1²) sur chaque commande ; (lissage de la cible : bruit 0,2 écrêté à 0,5, qui régularise l'apprentissage sans servir à explorer) | `agents/train.py` (`NormalActionNoise`, σ = 0,1) ; défauts SB3 (`target_policy_noise=0.2`, `target_noise_clip=0.5`) |
| Pilote classique, pilote trajectoire idéale | aucune (pas d'apprentissage) | — | `agents/classic_driver.py`, `agents/raceline_driver.py` |

## Série v1 (voiture « v1 », circuits générés)

Les configs v1 (`configs/*_mufixe_s*.yaml`, `configs/*_mualea_s*.yaml`) ont `hyperparams: {}` :
tout vient des valeurs par défaut. Tabulaires (768 états) : ε 1,0 → 0,05 en 200 000 pas.
DQN : ε 1,0 → 0,05 sur 10 % de 1 M = 100 000 pas, 100 pas uniformes au départ. PPO : σ initial 1,
coefficient d'entropie 0. SAC : entropie automatique, cible −3 (actions continues : volant,
accélérateur, frein), 100 pas uniformes.

## En deux lignes par famille

**Tabulaires (Q-Learning, SARSA, Monte-Carlo).** Au début ε = 1 : l'agent joue au hasard et
remplit la table ; ε baisse ensuite jusqu'à 0,05, si bien qu'il exploite ce qu'il a appris tout en
gardant 5 % d'actions aléatoires. SARSA apprend la valeur de cette politique qui explore (on-policy),
Q-Learning celle de la politique gloutonne (off-policy).

**Méthodes de valeur profondes (DQN, QR-DQN, Deep SARSA, Deep MC).** Même principe ε-greedy, mais
la décroissance est plus courte (200 000 ou 300 000 pas) parce que le réseau généralise d'un état à
l'autre. QR-DQN descend jusqu'à 0,01 au lieu de 0,05 : c'est la valeur par défaut de sb3-contrib,
gardée telle quelle.

**PPO.** Pas d'ε : l'exploration vient du tirage de l'action dans une loi normale dont l'écart-type
σ est un paramètre appris ; σ diminue de lui-même quand la politique devient sûre d'elle. Aucun
bonus d'entropie n'est ajouté (`ent_coef = 0`, défaut SB3).

**SAC et TQC.** La récompense est augmentée d'un terme d'entropie α·H(π) ; α est ajusté
automatiquement pour maintenir l'entropie de la politique près de la cible −2. L'agent explore donc
beaucoup au début et de moins en moins, sans calendrier fixé à la main.

**TD3.** La politique est déterministe, donc l'exploration est ajoutée de l'extérieur : un bruit
gaussien d'écart-type 0,1 sur chaque commande, constant pendant tout l'entraînement. Les 10 000
premiers pas sont joués au hasard pour remplir la mémoire de rejeu.

## Au test, la politique est déterministe

Toutes les évaluations (pendant l'entraînement pour `progress.csv`, puis sur les circuits F1 pour
`results/eval_*.csv`) utilisent la politique **sans exploration** : argmax de Q pour les tabulaires,
DQN, QR-DQN, Deep SARSA et Deep MC (`greedy=True`) ; `model.predict(obs, deterministic=True)` pour
PPO, SAC, TQC et TD3 (moyenne de la loi, sans tirage ni bruit). Voir `agents/evaluate.py`,
`agents/train.py` (`evaluate_now`), `agents/tabular.py` et `agents/deep_value.py`. Les évaluations
partent en plus de la ligne de départ (`random_start: false`), même si l'entraînement utilisait des
départs aléatoires.
