# Diagnosing Knee MRI Scans: Image + Report Text Fusion

IS755 Advanced AI (UMBC) final project. We predict 12 knee findings from MRI studies in the Kaggle
[RSNA Knee Abnormality Detection](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection)
competition, and compare an image-only model with a late fusion of image and radiology-report text predictions.

**Live demo:** https://knee-mri-fusion-demo.streamlit.app/  
Demo source: https://github.com/supakitboon/knee-mri-fusion-demo

## Findings predicted
ACL, MCL, Medial Meniscus, Lateral Meniscus, Medial OA, Lateral OA, PF OA, Effusion, Synovitis, Baker's cyst, Contusion, Fracture.

## Pipeline
All notebooks were written for and run on Kaggle (GPU). They read the competition data from `/kaggle/input/...`
and chain together through each other's outputs.

| Notebook | What it does |
|---|---|
| `knee-prep-cache.ipynb` | Mines 12 soft labels from the reports, builds 5-fold splits (the 58 hand-labelled gold studies are held out), and caches 24 slices per study (12 sagittal + 12 coronal) at 224x224. |
| `knee-report-scrub.ipynb` | Uses a local LLM to scrub label-revealing wording from the reports, so the text model can't just copy the answer. |
| `knee-image-baseline.ipynb` | Trains the image model (DenseNet121, 5 folds, 12 epochs) on the cached slices and saves out-of-fold and gold predictions. |
| `knee-text-classic.ipynb` | Classic text models on TF-IDF of the scrubbed reports (logistic regression, Linear SVM, Complement NB, LightGBM). |
| `knee-text-embeddings.ipynb` | Text model using sentence embeddings (e5) of the scrubbed reports plus logistic regression. |
| `knee-fusion-eval.ipynb` | Late fusion of image and text predictions (percentile-rank average, image weight 0.15 picked on out-of-fold data, never on gold) and final evaluation on the gold-58 set. |

## Results on the gold-58 test set (macro over 12 findings)

| Model | AUC | F1 |
|---|---|---|
| Image only (DenseNet121) | 0.648 | 0.513 |
| Text only (TF-IDF + Linear SVM) | 0.696 | 0.540 |
| Fusion (Linear SVM text + image, w_image = 0.15) | 0.696 | 0.530 |

Fusion beat image-only by about 0.05 AUC (95% CI -0.016 to +0.114, so not significant on 58 studies) and did better
on 10 of 12 findings. It tied the text-only model. Text-only is a partly circular ablation, because the training labels
are mined from the same reports, so the main comparison is image vs. image + text.

## Data
The data (~500 GB of DICOM plus reports) is not included in this repo. It stays on Kaggle under the competition's terms.
To rerun, open the notebooks on Kaggle and attach the competition data and the upstream notebook outputs.

## Credits
- The label miner, image caching and base training loop were adapted from the public Kaggle notebook `top-1-gold.ipynb`.
  The report scrubbing, text models, fusion and evaluation are new.
- `knee-text-classic` and `knee-text-embeddings` were written by teammate Sachin Pathak.
