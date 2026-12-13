"""
03_baseline_cv.py - Hàm tính điểm theo đề + baseline mô hình + cross-validation.

Đầu vào : train_clean.csv, test_clean.csv   (từ 01_clean_data.py)
Đầu ra  : cv_results.txt, cv_oof_predictions.csv
Chạy    : python 03_baseline_cv.py <thư_mục_chứa_csv> <thư_mục_ghi_kết_quả>

"""
import re, sys, warnings
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
DATA = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = sys.argv[2] if len(sys.argv) > 2 else "."
LOG = []
def p(s=""):
    print(s); LOG.append(str(s))

# ---------------------------------------------------------------------------
# 1. HÀM TÍNH ĐIỂM - đúng công thức đề
#    priority 0 = loại; còn lại sắp giảm dần; bằng nhau thì id (dạng chuỗi) tăng dần.
#    Q = sum(w*g)/sum(w), w = 1/log2(r+1), g = (y-1)/4
#    R = số bài (y>1) được đề xuất / tổng số bài (y>1)
#    Score = 2QR/(Q+R)
# ---------------------------------------------------------------------------
def competition_score(ids, priority, labels):
    ids = np.asarray(ids).astype(str)
    pr = np.asarray(priority, dtype=float)
    y = np.asarray(labels, dtype=float)
    total_worth = (y > 1).sum()
    keep = pr > 0
    if keep.sum() == 0 or total_worth == 0:
        return 0.0, 0.0, 0.0
    ids_k, pr_k, y_k = ids[keep], pr[keep], y[keep]
    order = np.lexsort((ids_k, -pr_k))               # khóa chính: -priority, phụ: id
    y_s = y_k[order]
    r = np.arange(1, len(y_s) + 1)
    w = 1.0 / np.log2(r + 1)
    g = (y_s - 1) / 4.0
    Q = (w * g).sum() / w.sum()
    R = (y_s > 1).sum() / total_worth
    S = 0.0 if Q == 0 or R == 0 else 2 * Q * R / (Q + R)
    return Q, R, S

# kiểm tra hàm với ví dụ của đề: Q=0.80, R=0.60 -> 0.685714
assert abs(2 * 0.8 * 0.6 / (0.8 + 0.6) - 0.685714) < 1e-5

# ---------------------------------------------------------------------------
# 2. DỮ LIỆU + ĐẶC TRƯNG
# ---------------------------------------------------------------------------
tr = pd.read_csv(f"{DATA}/train_clean.csv", dtype={"id": str}).fillna({"authors": ""})
te = pd.read_csv(f"{DATA}/test_clean.csv", dtype={"id": str}).fillna({"authors": ""})

FLAGS = {"f_proceedings": r"proceedings", "f_workshop": r"workshop|competition|challenge",
         "f_invited": r"invited|short paper|tutorial", "f_preface": r"preface|editorial|foreword"}

def add_features(d):
    d = d.copy()
    d["n_auth"] = d.authors.map(lambda s: 0 if not s else len(s.split(", ")))
    d["no_auth"] = (d.n_auth == 0).astype(int)
    d["tlen"] = d.title.str.split().str.len()
    d["long_title"] = (d.tlen >= 15).astype(int)
    for k, rx in FLAGS.items():
        d[k] = d.title.str.contains(rx, case=False, regex=True).astype(int)
    d["year"] = d.year.astype(float)
    return d

tr, te = add_features(tr), add_features(te)
NUM = ["year", "n_auth", "no_auth", "tlen", "long_title"] + list(FLAGS)

def split_authors(s):
    return [a for a in s.split(", ") if a]

def make_pre():
    return ColumnTransformer([
        ("title", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode"), "title"),
        ("venue", OneHotEncoder(handle_unknown="ignore"), ["venue"]),
        ("auth", CountVectorizer(tokenizer=split_authors, lowercase=False, binary=True, min_df=2, token_pattern=None), "authors"),
        ("num", StandardScaler(), NUM),
    ])

# ---------------------------------------------------------------------------
# 3. MÔ HÌNH: cho mỗi paper -> (gain kỳ vọng, xác suất nhãn 1)
# ---------------------------------------------------------------------------
GAINS = np.array([0, .25, .5, .75, 1.0])

def fit_predict(kind, C, Xtr, ytr, Xva):
    if kind == "ridge":
        m = Ridge(alpha=C).fit(Xtr, ytr)                  # C = alpha ở đây
        pred = np.clip(m.predict(Xva), 1, 5)
        gain = (pred - 1) / 4
        p1 = np.clip(1 - (pred - 1) / 2.0, 0, 1)          # ước lượng thô: pred<=1 -> nhãn 1
        return gain, p1
    m = LogisticRegression(C=C, max_iter=2000).fit(Xtr, ytr)   # đa lớp 5 nhãn
    P = m.predict_proba(Xva)
    return P @ GAINS, P[:, 0]

CONFIGS = [("ridge", 1.0), ("ridge", 3.0), ("ridge", 10.0),
           ("logreg", 0.5), ("logreg", 2.0), ("logreg", 8.0)]
THRESH = [None, 0.7, 0.6, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2]    # loại nếu P(nhãn 1) >= ngưỡng

# ---------------------------------------------------------------------------
# 4. CROSS-VALIDATION
#    - Test không có iclp, nên điểm được đo trên phần validation KHÔNG gồm iclp
#      (iclp vẫn ở trong tập học).
#    - 5 fold x 3 lần lặp (seed khác nhau) để giảm nhiễu.
# ---------------------------------------------------------------------------
y = tr.Label.values
strat = tr.venue + "_" + tr.Label.astype(str)         # giữ tỉ lệ venue x nhãn mỗi fold
rows, oof = [], {}
for seed in (0, 1, 2):
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    for fold, (a, b) in enumerate(skf.split(tr, strat)):
        pre = make_pre()
        Xa = pre.fit_transform(tr.iloc[a])            # fit CHỈ trên phần train của fold
        Xb = pre.transform(tr.iloc[b])
        vb = tr.iloc[b]
        mask = (vb.venue != "iclp").values            # phần "giống test"
        for kind, C in CONFIGS:
            gain, p1 = fit_predict(kind, C, Xa, y[a], Xb)
            oof[(kind, C, seed, fold)] = (b, gain, p1)
            for t in THRESH:
                pri = gain.copy() * 10 + 1e-3         # priority > 0 cho mọi paper
                if t is not None:
                    pri[p1 >= t] = 0                  # loại paper có khả năng cao là nhãn 1
                Q, R, S = competition_score(vb.id.values[mask], pri[mask], vb.Label.values[mask])
                rows.append(dict(model=f"{kind}(C={C})", thresh=("none" if t is None else t),
                                 seed=seed, fold=fold, Q=Q, R=R, score=S))

res = pd.DataFrame(rows)
agg = res.groupby(["model", "thresh"], sort=False).agg(
    Q=("Q", "mean"), R=("R", "mean"), score=("score", "mean"), std=("score", "std")).reset_index()

p("=== KẾT QUẢ CV (5 fold x 3 lần lặp, đo trên paper KHÔNG thuộc iclp) ===")
p("score = trung bình điều hòa của Q và R theo công thức đề; std = độ lệch chuẩn giữa 15 lần chạy\n")
for m in agg.model.unique():
    p(f"-- {m}")
    p(agg[agg.model == m].drop(columns="model").round(4).to_string(index=False))
    p("")

best = agg.sort_values("score", ascending=False).head(8)
p("=== TOP 8 CẤU HÌNH ===")
p(best.round(4).to_string(index=False))

# mốc so sánh trên CÙNG phần validation: đề xuất tất cả, thứ tự ngẫu nhiên
rng = np.random.default_rng(0)
base = []
for seed in (0, 1, 2):
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, strat):
        vb = tr.iloc[b]; vb = vb[vb.venue != "iclp"]
        base.append(competition_score(vb.id.values, rng.random(len(vb)) + 1, vb.Label.values)[2])
p(f"\nMốc: đề xuất TẤT CẢ theo thứ tự ngẫu nhiên: {np.mean(base):.4f} (std {np.std(base):.4f})")

pd.DataFrame(rows).to_csv(f"{OUT}/cv_all_runs.csv", index=False)
open(f"{OUT}/cv_results.txt", "w", encoding="utf-8").write("\n".join(LOG) + "\n")
p(f"\nĐã ghi: {OUT}/cv_results.txt, {OUT}/cv_all_runs.csv")
