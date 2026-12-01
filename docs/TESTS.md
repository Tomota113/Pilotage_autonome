# Tests du projet (critère « Environnement » du barème)

Mesuré le 01/12/2026 sur le PC du projet (Python 3.14.0 du `.venv`) :

| Suite | Commande | Résultat |
|---|---|---|
| Python | `pytest -q` | **220 tests, 220 réussis** (2 avertissements de dépréciation, sans effet) |
| Application | `npm --prefix app test` | **116 tests, 116 réussis** (14 fichiers) |

Avant cette mise en conformité, `pytest -q` donnait 218 tests réussis. Deux tests ont été
ajoutés (marqués ★ ci-dessous) : la règle « sortie = terminé, limite de pas = tronqué » n'était
vérifiée que sur la fonction d'aide `_is_truncated`, jamais sur un vrai `step()`.

## Cas limites couverts

| Ce que le test vérifie | Fichier (test) |
|---|---|
| **Marche arrière** : rouler à l'envers donne une récompense négative à chaque pas et ne valide aucun checkpoint | `tests/test_env.py` (`test_driving_backwards_is_not_rewarded`) |
| Δs négatif en marche arrière, Δs plafonné si la projection saute (50 m en un pas) | `tests/test_env.py` (`test_progress_is_clipped_and_signed`) |
| **Virage coupé** : téléporté au-delà des checkpoints 1 et 2, la voiture ne valide rien et ne gagne presque rien (Δs plafonné) | `tests/test_env.py` (`test_cutting_a_corner_does_not_validate_checkpoints`) |
| **Checkpoints dans l'ordre** : le 2 ne compte pas avant le 1 ; pas de validation en reculant ni sur un saut de projection ; le tour n'est validé qu'après le 19e puis la ligne | `tests/test_env.py` (`test_checkpoints_are_validated_in_order`) |
| **Départ sur la ligne** : `reset()` pose la voiture à l'arrêt sur la ligne de départ, au cap de la piste | `tests/test_env.py` (`test_reset_places_car_at_rest_on_start_line`) |
| L'évaluation part toujours de la ligne, même si l'entraînement utilisait des départs aléatoires | `tests/test_evaluate.py` (`test_evaluation_starts_on_the_line_even_after_random_start_training`) |
| Départs aléatoires : points de départ variés, checkpoints recalés à partir du point de départ, tour complet possible | `tests/test_env.py` (`test_random_start_spreads_start_points_and_checkpoints`, `test_lap_from_a_random_start`) |
| **Troncature vs terminaison** (règle) : tronqué à 3000 pas ou après 100 pas sans progrès | `tests/test_env.py` (`test_truncation_rule`) |
| Voiture arrêtée, frein serré : tronquée (pas terminée) exactement au 100e pas | `tests/test_env.py` (`test_stalled_car_is_truncated`) |
| ★ **Sortie de piste** via `step()` : `terminated=True`, `truncated=False`, `off_track` vrai, pénalité dans la récompense du dernier pas | `tests/test_env.py` (`test_leaving_the_track_terminates_with_the_penalty`) |
| ★ **Limite de pas** via `step()` : en roulant normalement, l'épisode est tronqué (pas terminé) au pas `max_steps` | `tests/test_env.py` (`test_step_limit_truncates_without_terminating`) |
| Tour complet : terminé, 20 checkpoints validés, bonus de tour sur le dernier pas, temps au tour = pas × 0,05 s | `tests/test_env.py` (`test_full_lap_on_demo_oval`) |
| Épisodes avec actions aléatoires : finissent toujours, récompenses finies (actions continues et discrètes) | `tests/test_env.py` (`test_random_episodes_always_end`) |
| Sortie de piste détectée au bon pas (calcul à la main : 61e pas) | `tests/test_sensors.py` (`test_off_track_detected_at_the_right_step`) |
| Hors piste dès que la distance au centre dépasse la demi-largeur | `tests/test_track.py` (`test_off_track_when_distance_exceeds_half_width`) |
| Passage de la ligne d'arrivée : l'abscisse curviligne est « déroulée » (pas de saut de −L) | `tests/test_track.py` (`test_progress_delta_unwraps_finish_line`) |
| Projection : retombe sur une recherche globale si l'indice de départ est faux | `tests/test_track.py` (`test_projection_falls_back_to_global_search_when_hint_is_wrong`) |
| **Déterminisme par graine** de l'environnement : même graine → même circuit, même μ, même trajectoire (50 pas) | `tests/test_env.py` (`test_reset_is_deterministic_for_a_seed`) |
| Déterminisme du simulateur (voiture v1 et F1) | `tests/test_car.py` (`test_determinism`, `test_f1_determinism`) |
| Déterminisme du générateur de circuits ; circuits du dépôt identiques à ceux régénérés | `tests/test_generate_tracks.py` (`test_generation_is_deterministic_per_seed`, `test_committed_tracks_match_the_generator`, `test_committed_f1_tracks_match_the_importer`) |
| Physique : vitesse de pointe ≈ √(a_max / c_d) ; pas de rotation à l'arrêt ; sous-virage si v²/R > μg ; freinage plus long sur faible adhérence | `tests/test_car.py` (`test_top_speed_tends_to_sqrt_a_max_over_c_d`, `test_no_rotation_when_stopped`, `test_understeer_at_radius_50`, `test_braking_distance_longer_on_low_grip`) |
| Braquage limité en angle et en vitesse de variation ; μ négatif refusé | `tests/test_car.py` (`test_steering_angle_and_rate_limits`, `test_negative_mu_is_rejected`) |
| Observation bornée dans [−1, 1] ; μ observé seulement avec `observe_mu` | `tests/test_env.py` (`test_observation_is_clipped_and_observe_mu`) |
| Action continue hors bornes ramenée dans les bornes | `tests/test_env.py` (`test_continuous_action_is_clipped`) |
| Récompense : formule exacte (progrès, coût du temps, pénalité de sortie, bonus de tour, λ\|Δδ\|) ; pénalité de sortie qui croît avec la vitesse | `tests/test_env.py` (`test_reward_formula`, `test_crash_penalty_grows_with_speed`) |
| Conformité Gymnasium (`check_env`) pour les actions continues, `pedal` et `discrete9`, et pour l'état discrétisé | `tests/test_env.py` (`test_gymnasium_check_env`, `test_pedal_action_space`), `tests/test_discretize.py` (`test_gymnasium_check`) |
| Discrétisation : les 768 états (série v1) sont atteignables et décodables ; 5760 états pour la voiture F1 (série v2), qui voient le virage suivant ; l'enveloppe ne change pas les transitions | `tests/test_discretize.py` (`test_encode_decode_cover_all_states`, `test_f1_scheme_has_more_states_and_sees_the_next_bend`, `test_wrapper_preserves_transition_during_random_episode`) |
| Capteurs : distances exactes sur un cercle, plafonnées à la portée | `tests/test_sensors.py` (`test_sensors_match_exact_circle_distances`, `test_sensors_are_capped_at_range`) |

## Tests des algorithmes (critère « Implémentation AR »)

| Ce que le test vérifie | Fichier (test) |
|---|---|
| ε décroît linéairement puis reste borné ; la politique gloutonne prend l'argmax | `tests/test_qlearning.py` (`test_epsilon_decays_linearly_and_stays_bounded`, `test_act_greedy_chooses_argmax`) |
| Mise à jour Q-Learning vers la cible de Bellman r + γ max Q(s′, ·) | `tests/test_qlearning.py` (`test_update_toward_bellman_target`) |
| SARSA utilise l'action suivante réellement choisie ; pas de terme futur si `terminated` | `tests/test_tabular.py` (`test_sarsa_update_uses_the_next_action_actually_chosen`) |
| Monte-Carlo première visite : retours calculés à la main | `tests/test_tabular.py` (`test_monte_carlo_first_visit_returns`) |
| Q-Learning, SARSA, Monte-Carlo apprennent sur un couloir jouet | `tests/test_qlearning.py`, `tests/test_tabular.py` (`test_corridor_learns_to_move_right`) |
| Deep SARSA : cible avec l'action suivante, perte de Huber ; on continue d'amorcer (bootstrap) sur une troncature | `tests/test_deep_value.py` (`test_sarsa_uses_next_action_and_huber_loss`, `test_sarsa_carries_next_action_and_bootstraps_at_truncation`) |
| Deep Monte-Carlo : régression sur les retours actualisés | `tests/test_deep_value.py` (`test_monte_carlo_regresses_on_discounted_returns`) |
| Un court entraînement écrit `config.yaml`, `progress.csv`, les checkpoints | `tests/test_train.py` (`test_short_training_writes_run_files`), `tests/test_deep_value.py` (`test_short_car_training_writes_checkpoints_and_replay`) |
| Aucune figure sans données réelles ; les runs d'essai n'entrent dans aucune condition | `tests/test_experiments.py` (`test_no_figure_without_real_data`, `test_trial_runs_belong_to_no_condition`) |

Le reste des 220 tests couvre le contrat de données (`tests/test_validate.py`), l'évaluation et
les replays (`tests/test_evaluate.py`), le serveur (`tests/test_server.py`) et la génération
des circuits (`tests/test_generate_tracks.py`).
