#!/usr/bin/env python3
"""Train / evaluate the Q-Learning and DQN CKD-staging agents.

Examples
--------
    python run_experiment.py --data data/kidney_disease.csv
    python run_experiment.py --data data/kidney_disease.csv --seeds 0 1 2 3 4
    python run_experiment.py --data data/kidney_disease.csv --quick          # smoke test
    python run_experiment.py --data data/kidney_disease.csv --test-size 0    # paper protocol (train = test)
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from ckd_rl.agents import DQNAgent, QLearningAgent
from ckd_rl.data import STAGE_NAMES, build_dataset, load_raw
from ckd_rl.evaluation import (
    convergence_episode, evaluate_agent, plot_confusions, plot_convergence, run_baselines,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/kidney_disease.csv")
    p.add_argument("--out", default="results")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--test-size", type=float, default=0.2,
                   help="Held-out fraction. 0 = train and evaluate on all patients (paper protocol).")
    p.add_argument("--assumed-sex", choices=["mean", "male", "female"], default="mean",
                   help="Dataset has no sex column; sex term of CKD-EPI 2021 must be assumed.")
    p.add_argument("--include-age", action="store_true", help="Add age to the state (not in the paper).")
    p.add_argument("--gamma", type=float, default=0.92)
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--skip-dqn", action="store_true")
    p.add_argument("--dqn-train-every", type=int, default=1, help="Gradient step every N env steps (raise to speed up).")
    p.add_argument("--device", default="cpu")
    p.add_argument("--quick", action="store_true", help="30 episodes, for smoke-testing only.")
    return p.parse_args()


def fmt(x):
    return f"{x:.4f}" if isinstance(x, (float, np.floating)) else str(x)


def main():
    args = parse_args()
    if args.quick:
        args.episodes = 30
    os.makedirs(args.out, exist_ok=True)
    df = load_raw(args.data)
    print(f"Loaded {len(df)} patients  (ckd={int((df['class'] == 'ckd').sum())}, notckd={int((df['class'] == 'notckd').sum())})")

    rows = []  # one row per (seed, method, split)
    first_seed_artifacts = {}

    for seed in args.seeds:
        print(f"\n===== seed {seed} =====")
        ds = build_dataset(df, test_size=args.test_size, seed=seed, assumed_sex=args.assumed_sex, include_age=args.include_age)
        if seed == args.seeds[0]:
            counts = np.bincount(ds.stage_all, minlength=6)
            print("Derived stage distribution (CKD-EPI 2021 proxy labels):",
                  {n: int(c) for n, c in zip(STAGE_NAMES, counts)})
            print(f"State dimension after encoding: {ds.X_all.shape[1]}  ({ds.feature_names})")

        agents = {}
        t0 = time.time()
        q = QLearningAgent(n_numeric=ds.n_numeric, alpha=args.alpha, gamma=args.gamma, seed=seed)
        q.fit(ds.X_train, ds.stage_train, episodes=args.episodes, log=print)
        print(f"Q-Learning trained in {time.time() - t0:.1f}s; distinct states visited: {q.n_states_visited}")
        agents["Q-Learning"] = q

        if not args.skip_dqn:
            t0 = time.time()
            d = DQNAgent(input_dim=ds.X_train.shape[1], gamma=args.gamma, train_every=args.dqn_train_every,
                         seed=seed, device=args.device)
            d.fit(ds.X_train, ds.stage_train, episodes=args.episodes, log=print)
            print(f"DQN trained in {time.time() - t0:.1f}s")
            agents["DQN"] = d

        cms_test, cms_all = {}, {}
        for name, ag in agents.items():
            conv = convergence_episode(ag.history["train_stage_acc"])
            for split, label in [("test", "held_out"), ("all", "full_cohort_resubstitution")]:
                r = evaluate_agent(ag, ds, split)
                cm = r.pop("cm")
                (cms_test if split == "test" else cms_all)[name] = cm
                rows.append({"seed": seed, "method": name, "split": label, "convergence_episode": conv, **r})

        for name, r in run_baselines(ds, ds.tr_idx, ds.te_idx, seed=seed).items():
            rows.append({"seed": seed, "method": name, "split": "held_out", "convergence_episode": None, **r})

        if seed == args.seeds[0]:
            first_seed_artifacts = {k: v.history for k, v in agents.items()}
            plot_convergence(first_seed_artifacts, os.path.join(args.out, "convergence.png"))
            plot_confusions(cms_test, os.path.join(args.out, "confusion_held_out.png"), f"Held-out set (seed {seed})")
            plot_confusions(cms_all, os.path.join(args.out, "confusion_full_cohort.png"),
                            f"Full cohort, includes training rows (seed {seed})")

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(args.out, "all_runs.csv"), index=False)

    metric_cols = ["accuracy", "precision", "recall", "f1", "auc_roc",
                   "stage_exact_acc", "stage_within1_acc", "stage_macro_f1", "stage3_f1"]
    for split in ["held_out", "full_cohort_resubstitution"]:
        sub = res[res["split"] == split]
        if sub.empty:
            continue
        g = sub.groupby("method")[metric_cols]
        summary = g.mean().round(4).astype(str) + " ± " + g.std(ddof=0).fillna(0).round(4).astype(str)
        summary = summary.where(g.count() > 0)
        title = {"held_out": "HELD-OUT TEST SET (honest estimate)",
                 "full_cohort_resubstitution": "FULL COHORT incl. training rows (paper-style; optimistic)"}[split]
        print(f"\n--- {title}  [mean ± std over {len(args.seeds)} seed(s)] ---")
        print(summary.to_string())
        summary.to_csv(os.path.join(args.out, f"summary_{split}.csv"))

    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    print(f"\nSaved results to {args.out}/")


if __name__ == "__main__":
    main()
