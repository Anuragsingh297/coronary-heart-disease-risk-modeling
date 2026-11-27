# Dataset Instructions

This project uses the **Framingham Heart Study** dataset (`framingham.csv`, 4,240 patient records, 15 clinical/demographic attributes + `TenYearCHD` target).

## Option 1: Use the Official Framingham Dataset
1. Download `framingham.csv` from the Framingham Heart Study dataset on Kaggle.
2. Place it inside this folder as `data/framingham.csv`.

## Option 2: Run Immediately Without Manual Download
If `data/framingham.csv` is not present, `src/data_loader.py` automatically generates a clinically realistic synthetic dataset following the exact Framingham schema (4,240 rows, ~15% positive 10-year CHD prevalence) so the full pipeline runs out of the box.
