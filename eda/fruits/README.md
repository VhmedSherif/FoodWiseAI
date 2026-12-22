# Layer 1B — 16-Class Fresh & Rotten Fruits EDA (`eda/fruits/`)

Executed exploratory analysis on the **Fresh & Rotten Fruits (`bdd69gyhv8-1`)** original unaugmented image dataset.

## Contents
- `Fruits_EDA.ipynb` — Executed notebook auditing `3,200` raw image files across `16` classes (`8` fruit species × `Fresh` vs. `Rotten`), isolating `1` corrupted file (`3,199` verified RGB images), verifying stratified `70/15/15` anti-leakage splitting (`2,239` Train / `480` Val / `480` Test), and inspecting image resolutions and RGB spoilage shifts.
- `fruits_class_counts.csv` — Balanced class distribution summary across all `16` produce categories.
