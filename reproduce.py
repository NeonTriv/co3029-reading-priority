"""
reproduce.py - Rebuild the three final submissions (v4, v5, v6) from the raw Kaggle files in one command.

Usage:
    python reproduce.py [--data data] [--work work] [--out outputs]

Steps:
    1. Copy the raw Kaggle files (train.csv, Test.csv, Submission.csv) from --data and the frozen artifacts
       from artifacts/ (title embeddings, DOI metadata, fine-tuned BGE-small predictions) into --work.
    2. Clean the data (preprocessing/01_clean_data.py).
    3. Build submission_v4_embed9.csv, submission_v5_random6.csv and submission_v6_ft.csv into --out.
    4. Compare each rebuilt file with the file submitted to Kaggle (submitted/): MD5, excluded set and reading order.

Only the competition CSV files must be downloaded from Kaggle; everything else is in the repository.
"""
import argparse, hashlib, os, shutil, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = ["train.csv", "Test.csv", "Submission.csv"]
TARGETS = [("v4", "submissions/make_submission_v4.py", "submission_v4_embed9.csv"),
           ("v5", "submissions/make_submission_v5.py", "submission_v5_random6.csv"),
           ("v6", "submissions/make_submission_v6.py", "submission_v6_ft.csv")]


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def run(script, *args):
    cmd = [sys.executable, "-I", os.path.join(ROOT, script), *args]
    print(">", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def compare(new_path, ref_path):
    import pandas as pd
    from scipy.stats import spearmanr
    a = pd.read_csv(new_path, dtype={"id": str}); b = pd.read_csv(ref_path, dtype={"id": str})
    m = a.merge(b, on="id", suffixes=("_new", "_ref"))
    same_excluded = ((m.priority_new == 0) == (m.priority_ref == 0)).all()

    def order(col):
        d = m[m[col] > 0].sort_values([col, "id"], ascending=[False, True])
        return list(d.id)

    on, orf = order("priority_new"), order("priority_ref")
    same_pos = sum(x == y for x, y in zip(on, orf))
    rho = spearmanr(m.priority_new, m.priority_ref)[0]
    return same_excluded, same_pos, len(orf), rho


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(ROOT, "data"), help="folder with train.csv, Test.csv, Submission.csv")
    ap.add_argument("--work", default=os.path.join(ROOT, "work"), help="intermediate files (created)")
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs"), help="rebuilt submissions (created)")
    args = ap.parse_args()

    missing = [f for f in RAW if not os.path.exists(os.path.join(args.data, f))]
    if missing:
        sys.exit(f"Missing {missing} in {args.data}. Download them from the Kaggle competition page.")
    os.makedirs(args.work, exist_ok=True); os.makedirs(args.out, exist_ok=True)
    for f in RAW:
        shutil.copy(os.path.join(args.data, f), args.work)
    art = os.path.join(ROOT, "artifacts")
    for f in sorted(os.listdir(art)):
        if f.endswith((".npy", ".csv")):
            shutil.copy(os.path.join(art, f), args.work)

    t0 = time.time()
    run("preprocessing/01_clean_data.py", args.work)
    for name, script, _ in TARGETS:
        run(script, args.work, args.out)

    print("\n=== Comparison with the files submitted to Kaggle (submitted/) ===")
    for name, _, fname in TARGETS:
        new, ref = os.path.join(args.out, fname), os.path.join(ROOT, "submitted", fname)
        same_excl, same_pos, n, rho = compare(new, ref)
        identical = md5(new) == md5(ref)
        print(f"{name}: md5 {md5(new)} | identical file: {identical} | same excluded papers: {same_excl} | "
              f"same reading position: {same_pos}/{n} | Spearman of priorities: {rho:.6f}")
    print(f"\nDone in {time.time() - t0:.0f} s. Rebuilt files are in {args.out}")


if __name__ == "__main__":
    main()
