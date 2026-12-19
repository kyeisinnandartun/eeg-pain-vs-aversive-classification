"""Baseline: band-power features + logistic regression, evaluated within- and cross-participant.

Run on synthetic data (code test only):   python loso_baseline.py
Run on real data (after data.py is done): python loso_baseline.py --data-dir path/to/data
"""
import argparse
import csv
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import load_dataset
from features import band_power


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def main(data_dir=None, out_csv="results.csv"):
    subjects, sfreq = load_dataset(data_dir)
    feats = [band_power(X, sfreq) for X, _ in subjects]
    labels = [y for _, y in subjects]

    # Within-participant: 3-fold CV inside each person's own data
    within = []
    for F, y in zip(feats, labels):
        cv = StratifiedKFold(3, shuffle=True, random_state=0)
        within.append(cross_val_score(make_model(), F, y, cv=cv).mean())

    # Cross-participant: leave one subject out (train on everyone else)
    F_all = np.vstack(feats)
    y_all = np.concatenate(labels)
    groups = np.concatenate([[i] * len(y) for i, y in enumerate(labels)])
    cross = cross_val_score(make_model(), F_all, y_all, groups=groups, cv=LeaveOneGroupOut())

    print(f"Within-participant accuracy: {np.mean(within):.3f} +/- {np.std(within):.3f}")
    print(f"Cross-participant (LOSO) accuracy: {np.mean(cross):.3f} +/- {np.std(cross):.3f}")

    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", "within_acc", "cross_acc"])
        for i, (a, b) in enumerate(zip(within, cross)):
            w.writerow([i, round(a, 4), round(b, 4)])
    print(f"Saved per-subject results to {out_csv}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=None)
    main(**{"data_dir": p.parse_args().data_dir})
