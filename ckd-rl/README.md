# Reinforcement-Learning CKD Stage Assignment (Q-Learning & DQN)

Code accompanying the paper **"Reinforcement Learning-Driven CKD Stage Detection in
HIV-Positive Patients: A Reward-Guided Clinical Decision Framework"**
(Nishikant Singh, IJFMR, Vol. 8, Issue 2, Mar-Apr 2026).

The repository implements the pipeline described in the paper:

| Paper section | Code |
|---|---|
| 3.1 Data cleaning (whitespace, `?`, string-typed `pcv`/`wc`/`rc`, median/mode imputation) | `ckd_rl/data.py` |
| 3.2 State representation (8 features, one-hot + standardisation, 5-bin discretisation) | `ckd_rl/data.py`, `ckd_rl/agents.py` (`Discretizer`) |
| 3.3 MDP (6 actions, rewards +1 / +0.3 / -0.5, gamma = 0.92) | `ckd_rl/agents.py` |
| 3.4 Tabular Q-Learning (alpha = 0.1, epsilon 1.0 -> 0.05, 500 episodes) | `ckd_rl/agents.py` (`QLearningAgent`) |
| 3.5 DQN (128-64 ReLU MLP, Adam 1e-3, replay 5000, batch 64, target sync every 20 episodes) | `ckd_rl/agents.py` (`DQNAgent`) |
| 4.x Metrics, confusion matrices, K-Means / HAC baselines | `ckd_rl/evaluation.py`, `run_experiment.py` |

## Quick start

```bash
git clone <your-repo-url> && cd <your-repo>
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. put the dataset at data/kidney_disease.csv  (see data/README.md)

# 2. smoke test (30 episodes, a couple of minutes)
python run_experiment.py --data data/kidney_disease.csv --quick

# 3. full run, 5 seeds, held-out evaluation
python run_experiment.py --data data/kidney_disease.csv --seeds 0 1 2 3 4

# 4. paper-style protocol (train and evaluate on the same 400 patients)
python run_experiment.py --data data/kidney_disease.csv --test-size 0
```

No dataset handy? `python scripts/make_synthetic_data.py` creates a **random** file with the
same schema, for testing that the code runs. Never report numbers from it.

Outputs are written to `results/`: `all_runs.csv`, `summary_*.csv`, `convergence.png`,
`confusion_*.png`, `config.json`.

Useful flags: `--episodes`, `--seeds`, `--test-size`, `--assumed-sex {mean,male,female}`,
`--include-age`, `--gamma`, `--alpha`, `--skip-dqn`, `--dqn-train-every N` (faster DQN),
`--device cuda`.

## Evaluation protocol

Two sets of numbers are reported for every run:

* **held_out** - stratified 80/20 split; imputation, scaling, discretisation and the
  stage-to-binary mapping are fitted on the training part only. This is the honest estimate.
* **full_cohort_resubstitution** - agents evaluated on all 400 patients, *including the ones
  they trained on*. This mirrors the protocol described in the paper and is optimistic.

Predicted six-stage labels are converted to CKD / not-CKD with the **dominant-class mapping**
(each predicted stage is assigned the majority true class among training patients given that stage),
the same mapping used for the K-Means / HAC baselines.

Besides the paper's binary metrics, the code also reports six-stage exact accuracy,
within-one-stage accuracy, macro-F1 and Stage-3 F1 (G3a + G3b merged), and includes two supervised
Random-Forest reference models.

## Reproducibility notes (please read)

1. **The public CKD file has no GFR, no CKD-stage column, no sex column and no HIV-status column.**
   Six-stage KDIGO labels are therefore *derived* here from serum creatinine and age with the
   CKD-EPI 2021 equation; sex is unavailable, so the male/female estimates are averaged by default
   (`--assumed-sex`). These are proxy labels, not clinician-assigned stages.
2. **The reward is computed from those derived labels**, so training is label-driven. The agents
   do not discover stages without supervision.
3. **Patients are shuffled independently each episode**, so the next state s' does not depend on
   the chosen action. The task is effectively a contextual bandit and the gamma term only adds
   noise (`--gamma 0` gives the cleaner bandit form). gamma = 0.92 is kept as the paper default.
4. **Numbers will not match the paper exactly.** Results depend on the label derivation, the
   split, the seed and the binary mapping. Report mean +/- std over several seeds from the
   `held_out` table, and compare against the supervised Random-Forest rows, which show how
   much of the binary task is solvable by a standard classifier.
5. The tabular agent cannot generalise to unseen discretised states by itself; unseen states
   back off to the nearest visited state (L1 distance on bin indices).
6. The encoded state has 11 dimensions with the features listed in the paper (the paper states 12).

## Citation

If you use this code, please cite the paper above and the original CKD dataset
(Soundarapandian, Rubini & Eswaran, 2015, UCI Machine Learning Repository).

## Disclaimer

Research code only. Not a medical device and not validated for clinical use.
