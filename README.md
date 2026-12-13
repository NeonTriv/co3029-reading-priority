# CO3029 – Prioritizing What to Read Next

Kaggle competition "Assignment Data Mining - 261" · Đặng Trí Vương, 2353344 · CO3029 Data Mining, Semester 261, HCMUT · Kaggle team: TheCommanderCat

Report: [`report/main.pdf`](report/main.pdf)

## Final submissions

| Version | File | Content | Nested CV | Public |
|---|---|---|---|---|
| v6 | `submission_v6_ft.csv` | v5 + fine-tuned BGE-small | 0.6326 | 0.66759 |
| v5 | `submission_v5_random6.csv` | Blend of 6 Ridge recipes from random search | 0.6278 | 0.66056 |
| v4 | `submission_v4_embed9.csv` | Blend of 9 models with frozen embeddings | 0.6235 | 0.64107 |

Every file submitted to Kaggle is in `submitted/`.

## Reproduce the submissions

1. Install Python 3.13 and the packages:
   ```bash
   pip install -r requirements.txt
   ```
2. Put `train.csv`, `Test.csv` and `Submission.csv` from the competition page in `data/`.
3. Run:
   ```bash
   python reproduce.py
   ```

The script cleans the data, rebuilds v4, v5 and v6 into `outputs/` and compares them with `submitted/`. It takes about
5 minutes on a CPU and needs no internet access or GPU.

Expected result:

| Version | Excluded papers | Same reading position |
|---|---|---|
| v4 | identical, 264 of 596 | 322 of 332 |
| v5 | identical, 239 of 596 | 339 of 357 |
| v6 | identical, 261 of 596 | 331 of 335 |

On the original Windows machine the rebuilt files match the submitted files byte for byte. On Linux, floating-point
differences swap a few neighboring papers; the excluded papers are always the same.

## Local validation

- Metric: the official score in `lego_lab.py`, relevance and coverage combined as on the Evaluation page.
- Split: 5-fold `StratifiedKFold` on `train.csv`, repeated over several seeds. Every fitted step, including TF-IDF,
  SVD, KMeans and the exclusion threshold, uses only the training rows of the fold.
- The exclusion threshold is chosen by an inner 5-fold CV inside each outer training fold.
- Baseline: Ridge on title TF-IDF, `python -I experiments/03_baseline_cv.py D OUT`.

| Model | Command | Seeds | Expected CV |
|---|---|---|---|
| Baseline | `experiments/03_baseline_cv.py` | 0–2 | 0.5827, threshold 0.45 |
| v4 | `experiments/final_candidate_v4.py` | 100–104 | 0.6235, nested |
| v5 | `experiments/final_candidate_v5.py` | 100–104 | 0.6278, nested |
| v6 | `experiments/dirA.py`, weight 0.25 | 0–3 | 0.6326 nested, v5 on the same seeds 0.6275 |

Saved outputs are in `results/`. The v6 check needs the fine-tuning files in `artifacts/`.

## Random seeds

CV splits use `random_state=seed` for the seeds above. SVD, KMeans and LightGBM use `random_state=0`. Fine-tuning
uses seeds 0, 1, 2 and 3. The submission scripts fix all seeds, so they give the same output on every run.

## Repository layout

```
reproduce.py     rebuild v4, v5, v6 and compare with submitted/
lego_lab.py      feature blocks, model heads, metric, cross-validation
run_lab.py       run one recipe from the command line
preprocessing/   data cleaning, title embeddings, DOI metadata
finetune/        fine-tuning of BGE-small
experiments/     one script per table of the report
submissions/     scripts that build each submission
artifacts/       frozen embeddings, DOI metadata, fine-tuning predictions
results/         saved outputs of every experiment
submitted/       files submitted to Kaggle
report/          LaTeX source and PDF of the report
data/            Kaggle CSV files, not committed
```

## Rebuild the artifacts

`reproduce.py` uses the files in `artifacts/`. To rebuild them, with `D` as the data folder:

```bash
python -I preprocessing/01_clean_data.py D
python -I preprocessing/embed_titles.py D
python -I preprocessing/embed_more.py D
python -I preprocessing/fetch_doi_meta.py D
python finetune/finetune_cv.py D BAAI/bge-small-en-v1.5 0
python finetune/finetune_cv.py D BAAI/bge-small-en-v1.5 1
python finetune/finetune_cv.py D BAAI/bge-small-en-v1.5 2
python finetune/finetune_epochs.py D BAAI/bge-small-en-v1.5 3
```

These steps need internet access and about 35 minutes per fine-tuning seed on a CPU. The DOI metadata change over
time, so rebuilt artifacts give slightly different submissions.

To build one submission into a folder `OUT`:

```bash
python -I submissions/make_submission_v5.py D OUT
```

Any experiment runs with `python -I experiments/<script>.py D OUT`.

## Environment

- Python 3.13.18, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, scikit-learn 1.9.1, lightgbm 4.7.0
- Embeddings and fine-tuning: torch 2.8.0, transformers 5.5.0, sentence-transformers 6.2.0
- Intel Core i5-12400F, 32 GB RAM, NVIDIA RTX 5050, Windows

## Data use

- No test labels, no manual labeling, no use of the Public score to infer labels.
- Test titles are used without labels for LSA, kNN, KMeans and embeddings.
- External data: OpenAlex and Semantic Scholar by DOI. Pre-trained models: SPECTER, all-MiniLM-L6-v2, BGE-small,
  E5-base, BGE-base.

Vietnamese version: [`README_vi.md`](README_vi.md)
