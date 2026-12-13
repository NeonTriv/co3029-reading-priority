# CO3029 – Prioritizing What to Read Next (Kaggle "Assignment Data Mining - 261")

Đặng Trí Vương (2353344) · CO3029 Data Mining, Semester 261, HCMUT · Kaggle team: **TheCommanderCat** · individual work

The task is to assign a reading priority to 596 research papers (`Test.csv`), learning from 2,494 rated papers
(`train.csv`, ratings 1–5). The score is the harmonic mean of a position-weighted relevance Q and the coverage R of
papers rated 2–5; priority 0 excludes a paper. The full method, experiments and evaluation are in
[`report/main.pdf`](report/main.pdf).

## Final submissions

The three submissions selected for the Private leaderboard:

| Version | File | Content | Nested CV | Public |
|---|---|---|---|---|
| v6 | `submission_v6_ft.csv` | v5 + fine-tuned BGE-small (4 seeds, weight 0.25) | 0.6326 | 0.66759 |
| v5 | `submission_v5_random6.csv` | Blend of 6 Ridge recipes chosen by random search | 0.6278 | 0.66056 |
| v4 | `submission_v4_embed9.csv` | Blend of 9 models with frozen embeddings | 0.6235 | 0.64107 |

All files submitted to Kaggle, including earlier versions and control submissions, are in `submitted/`.

## Quick reproduction (about 5 minutes on a laptop CPU)

1. Install Python 3.13 and the pinned packages:
   ```bash
   pip install -r requirements.txt
   ```
2. Download `train.csv`, `Test.csv` and `Submission.csv` from the competition page and put them in `data/`.
   The competition data are not redistributed in this repository.
3. Run:
   ```bash
   python reproduce.py
   ```

`reproduce.py` cleans the data, rebuilds v4, v5 and v6 into `outputs/`, and compares each file with the one in
`submitted/`. It uses the frozen artifacts in `artifacts/`, so no internet access, GPU or fine-tuning is needed.

### Expected result

| Version | Excluded papers | Reading order vs submitted file |
|---|---|---|
| v4 | identical (264 of 596) | 322 of 332 positions identical, Spearman 1.000000 |
| v5 | identical (239 of 596) | 339 of 357 positions identical, Spearman 1.000000 |
| v6 | identical (261 of 596) | 331 of 335 positions identical, Spearman 1.000000 |

On the original Windows machine (see Environment) the rebuilt files are byte-identical to the submitted files
(MD5 below). On Linux, floating-point differences in the linear algebra libraries change a few priorities in the
fourth decimal place, which swaps a few neighboring papers; the excluded set is always identical.

| File | MD5 of the submitted file |
|---|---|
| `submission_v4_embed9.csv` | `9f1a4407a13031856a2067c1b9af1fde` |
| `submission_v5_random6.csv` | `9f38dc23d772ffa15180dfbc3f72c577` |
| `submission_v6_ft.csv` | `4f7460cb40620bc32c37da771b74889c` |

## Repository layout

```
reproduce.py         one-command rebuild of v4, v5, v6 and comparison with submitted/
lego_lab.py          library: feature blocks (@register), model heads, competition metric, CV
run_lab.py           run one recipe or comparison from the command line
preprocessing/       data cleaning, title embeddings, DOI metadata
finetune/            fine-tuning of BGE-small (only needed to rebuild the v6 artifacts)
experiments/         one script per table or conclusion of the report
submissions/         scripts that build each submission (v2 ... v6c)
artifacts/           frozen inputs: title embeddings, DOI metadata, fine-tuned model predictions
results/             saved outputs (txt/csv) of every experiment
submitted/           the CSV files submitted to Kaggle
report/              LaTeX source and PDF of the report
data/                put the Kaggle CSV files here (not committed)
```

## Frozen artifacts (`artifacts/`)

These files are inputs to the final submissions. They are included because rebuilding them needs internet access
or a long training run, and because external data change over time.

| File | Built by | Note |
|---|---|---|
| `emb_bge.npy`, `emb_e5base.npy`, `emb_specter.npy`, `emb_minilm.npy`, `emb_bgebase.npy` | `preprocessing/embed_titles.py`, `preprocessing/embed_more.py` | Title embeddings from pre-trained models; rows = training papers then test papers |
| `doi_meta.csv` | `preprocessing/fetch_doi_meta.py` | Citation and reference counts from OpenAlex and Semantic Scholar (public data, about 70% coverage) |
| `ft_bge-small-en-v1.5_s{0,1,2}_{oof,test}.csv`, `ft_bge-small-en-v1.5_s3_e{2,3,5,8}_{oof,test}.csv` | `finetune/finetune_cv.py`, `finetune/finetune_epochs.py` | Out-of-fold and test predictions of the fine-tuned BGE-small, used by v6 |

To rebuild the artifacts from scratch instead of using the frozen files (`D` = a folder with the cleaned data):

```bash
python -I preprocessing/01_clean_data.py D
python -I preprocessing/embed_titles.py D                      # SPECTER, MiniLM, BGE-small
python -I preprocessing/embed_more.py D                        # E5-base, BGE-base, MPNet, GTE-base
python -I preprocessing/fetch_doi_meta.py D                    # needs internet; results change over time
python finetune/finetune_cv.py D BAAI/bge-small-en-v1.5 0      # repeat for seeds 1 and 2 (~35 min per seed on CPU)
python finetune/finetune_epochs.py D BAAI/bge-small-en-v1.5 3  # seed 3, saves epochs 2, 3, 5, 8
```

Re-encoding or re-fine-tuning on other hardware gives slightly different numbers, so the final files then differ
more than in the table above.

## Building one submission manually

```bash
python -I submissions/make_submission_v5.py D OUT   # D = data + artifacts, OUT = output folder
```

Control submissions: `make_submission_v6b.py D OUT <epoch>` (seed 3, 5 or 8 epochs) and
`make_submission_v6c.py D OUT <w_order> <w_gate> <global|venue> <name>` (run `experiments/dirA.py D OUT` first).

## Validation protocol

- 5-fold CV repeated over many seeds, stratified by venue and rating; only validation papers outside `iclp` are scored,
  because the test set has no `iclp` paper.
- Paired comparison on the same folds; a difference counts as real when it exceeds two standard errors across seeds.
- Every learned step uses only the training rows of the fold. The exclusion threshold is chosen by nested CV
  (inner 5-fold CV, smoothed over 3 grid cells, grid 0.25–0.75).
- `lego_lab.competition_score(ids, priority, y)` implements the competition metric and returns (Q, R, score).
- Any experiment can be re-run with `python -I experiments/<script>.py D OUT`; the saved outputs of every experiment
  are in `results/` and `results/lab_log.csv`.

## Environment

- Ridge, CV and blending: Python 3.13.18, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, scikit-learn 1.9.1, lightgbm 4.7.0.
- Embeddings and fine-tuning: torch 2.8.0, transformers 5.5.0, sentence-transformers 6.2.0.
- Original machine: Intel Core i5-12400F, 32 GB RAM, NVIDIA RTX 5050, Windows.
- Seeds: screening 0–4, confirmation 100–107, final v5 evaluation 100–104, fine-tuning 0–3. All other randomness is
  fixed in the code.

## Data use

- No test labels, no manual labeling, and no inference of hidden labels from the Public score.
- Test titles are used without labels for LSA, kNN, KMeans and embeddings; the embedding scaler is fit on training only.
- `id_nb` uses ratings of training papers with neighboring IDs in the same venue and year (leave-one-out).
- External data: OpenAlex and Semantic Scholar by DOI; pre-trained models SPECTER, all-MiniLM-L6-v2, BGE-small, E5-base,
  BGE-base. References are in the report.

A Vietnamese version of this README is in [`README_vi.md`](README_vi.md).
