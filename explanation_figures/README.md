# Explanation figures: pictures and numbers that explain the pipeline

Figures and tables made **to explain** the project step by step (they are not new results).
Every one is computed from the real data with the project's own code in `scripts/`, so each
picture shows exactly what the pipeline does. They are used in the team's walkthrough slides
(shared separately, not in git).

## What is in this folder

| File | What it makes |
|---|---|
| `make_walkthrough_figures.py` | the explainer figures in `figures/`: raw vs clean EEG, spectrum before/after filtering, epoch rejection (h04), GFP peak histogram, labelling one sample and one epoch, polarity, the 4 maps with electrode names; also copies the 8 toy-notebook pictures (`toy_1` ... `toy_8`) |
| `make_pipeline_figures.py` | `figures/pipeline_fig1..4.png` (the filter on one electrode, GFP peaks before/after filtering, one peak = 19 numbers = one map, 1 second of labels -> segments) and `numbers_per_subject.csv` (recording length, GFP peaks, peaks per second for every person) |
| `make_fold_and_matrix_numbers.py` | the train/test split fold by fold for the main model (`fold_by_fold_with_s14.csv`, `fold_by_fold_without_s14.csv`), how the 19 x 225,000 matrix of h01 shrinks (`matrix_numbers_h01.csv`) and its picture (`figures/data_matrix.png`) |
| `figures/` | the pictures |

## Rebuild (only if something changes)

From the `MLproject` folder (needs `dataset/` and the files in `outputs/`):

```powershell
eeg_env\Scripts\python.exe explanation_figures\make_walkthrough_figures.py
eeg_env\Scripts\python.exe explanation_figures\make_pipeline_figures.py
eeg_env\Scripts\python.exe explanation_figures\make_fold_and_matrix_numbers.py
```

With 28 subjects every result is exploratory.
