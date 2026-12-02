# Data

Place the CKD dataset here as `data/kidney_disease.csv`.

The code expects the widely used **UCI "Chronic Kidney Disease" dataset**
(400 rows, 250 `ckd` / 150 `notckd`). Both common distributions load without
changes:

* UCI Machine Learning Repository (Soundarapandian et al., 2015) - converted to CSV
* Kaggle "Chronic Kidney Disease dataset" (`kidney_disease.csv`, has an `id`
  column and a `classification` column)

Expected columns: `age, bp, sg, al, su, rbc, pc, pcc, ba, bgr, bu, sc, sod, pot,
hemo, pcv, wc, rc, htn, dm, cad, appet, pe, ane` plus the label column
(`classification` or `class`).

> The dataset is not redistributed in this repository. Please download it from
> the original source and respect its licence/citation requirements.
