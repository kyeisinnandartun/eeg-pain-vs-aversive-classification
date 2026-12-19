# EEG Classification of Pain vs. Non-Painful Aversive States

**Status: in progress.**

## Goal
Test whether EEG can tell painful stimulation apart from non-painful aversive stimulation, and whether
a model trained on some people still works on a new person. This is a step toward the question of
separating pain-related brain activity from stress or arousal.

## Data
Public EEG dataset of thermal pain vs. aversive sound (described in Rezzouk et al., 2025,
arXiv:2508.11691). Healthy participants, experimental pain only. Check the paper for the current
download location before using it. Nothing here claims results on chronic pain.

## Plan
- [x] Starter pipeline: band-power features, logistic regression, within- vs. cross-participant evaluation
- [ ] Write the real-data loader in `data.py`
- [ ] Run the baseline on the real data and record the numbers
- [ ] Add a CNN (PyTorch) and compare
- [ ] Write up what generalizes across people and what doesn't

## Run
```
pip install -r requirements.txt
python loso_baseline.py                  # synthetic data, tests the code only
python loso_baseline.py --data-dir PATH  # real data, after data.py is done
```
Synthetic-data output is not a scientific result.
