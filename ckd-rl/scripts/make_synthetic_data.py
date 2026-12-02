#!/usr/bin/env python3
"""Generate a SYNTHETIC CSV with the same schema as the UCI CKD dataset.

For smoke-testing the code only. The numbers are random and have no clinical
meaning - never report results obtained from this file.
"""
import argparse

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic_kidney_disease.csv")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    n_ckd = int(a.n * 0.625)
    cls = np.array(["ckd"] * n_ckd + ["notckd"] * (a.n - n_ckd))
    ckd = cls == "ckd"
    age = np.clip(rng.normal(52, 17, a.n), 2, 90).round()
    sc = np.where(ckd, rng.lognormal(0.8, 0.9, a.n), rng.normal(1.0, 0.2, a.n)).clip(0.4, 20).round(1)
    bu = np.where(ckd, 20 + 12 * sc + rng.normal(0, 15, a.n), rng.normal(33, 8, a.n)).clip(5, 200).round(1)
    hemo = np.where(ckd, 15 - 0.8 * sc + rng.normal(0, 1.6, a.n), rng.normal(15, 1.2, a.n)).clip(3, 17.8).round(1)
    pcv = (hemo * 3 + rng.normal(0, 2.5, a.n)).clip(9, 54).round()
    wc = rng.normal(8400, 2800, a.n).clip(2200, 26400).round()
    rc = rng.normal(4.7, 0.8, a.n).clip(2.1, 8.0).round(1)
    df = pd.DataFrame({
        "age": age, "bp": rng.choice([60, 70, 80, 90, 100], a.n), "sg": rng.choice([1.005, 1.01, 1.015, 1.02, 1.025], a.n),
        "al": np.where(ckd, rng.choice([0, 1, 2, 3, 4], a.n), rng.choice([0, 0, 0, 1], a.n)),
        "su": rng.choice([0, 0, 0, 1, 2], a.n),
        "rbc": rng.choice(["normal", "abnormal"], a.n), "pc": rng.choice(["normal", "abnormal"], a.n),
        "pcc": rng.choice(["present", "notpresent"], a.n), "ba": rng.choice(["present", "notpresent"], a.n),
        "bgr": rng.normal(130, 50, a.n).clip(70, 490).round(), "bu": bu, "sc": sc,
        "sod": rng.normal(137, 6, a.n).round(), "pot": rng.normal(4.6, 0.8, a.n).clip(2.5, 7).round(1),
        "hemo": hemo, "pcv": pcv.astype(str), "wc": wc.astype(str), "rc": rc.astype(str),
        "htn": np.where(ckd, rng.choice(["yes", "no"], a.n, p=[0.6, 0.4]), rng.choice(["yes", "no"], a.n, p=[0.05, 0.95])),
        "dm": np.where(ckd, rng.choice(["yes", "no"], a.n, p=[0.45, 0.55]), "no"),
        "cad": rng.choice(["yes", "no"], a.n, p=[0.08, 0.92]), "appet": rng.choice(["good", "poor"], a.n, p=[0.8, 0.2]),
        "pe": rng.choice(["yes", "no"], a.n, p=[0.2, 0.8]), "ane": rng.choice(["yes", "no"], a.n, p=[0.15, 0.85]),
        "classification": cls,
    })
    # mimic real-data messiness: tabs, '?', missing values, string-typed numerics
    df["dm"] = df["dm"].map(lambda v: "\t" + v if rng.random() < 0.2 else v)
    df["classification"] = df["classification"].map(lambda v: v + "\t" if rng.random() < 0.05 else v)
    for col in ["pcv", "wc", "rc"]:
        df.loc[rng.random(a.n) < 0.1, col] = "\t?"
    for col in ["sc", "bu", "hemo", "age", "htn", "al"]:
        df.loc[rng.random(a.n) < 0.04, col] = np.nan
    df.insert(0, "id", range(a.n))
    df.to_csv(a.out, index=False)
    print(f"Wrote {a.out} ({a.n} rows)")


if __name__ == "__main__":
    main()
