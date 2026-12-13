"""
08_h8_h4_h5_features.py - Thí nghiệm H8, H4, H5 (mỗi cái đổi MỘT thứ so với baseline Ridge alpha=3).

  A      baseline
  H8a    huấn luyện KHÔNG có paper iclp (test không có iclp)
  H8b    giữ iclp nhưng trọng số 0,5
  H4     thêm đặc trưng tác giả làm trơn (target encoding, tính out-of-fold trong tập huấn luyện)
  H5_30 / H5_100   thêm 30 / 100 chiều chủ đề LSA (SVD của TF-IDF title, fit trên title train+test, KHÔNG dùng nhãn)

Khung đánh giá giống 03: 5 fold x 3 lần lặp, chấm trên paper không thuộc iclp.
Chạy: python 08_h8_h4_h5_features.py <thư_mục_csv> <thư_mục_ghi>
"""
import os, sys, warnings, numpy as np, pandas as pd, scipy.sparse as sp
from collections import defaultdict
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")

DATA = sys.argv[1]; OUT = sys.argv[2]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "03_baseline_cv.py"), encoding="utf-8").read().split("# 4. CROSS-VALIDATION")[0].rsplit("# ----", 1)[0]
ns = {"__name__": "feat"}
sys.argv = ["x", DATA, OUT]
exec(compile(src, "03_features", "exec"), ns)
tr, te, make_pre, score, split_authors = ns["tr"], ns["te"], ns["make_pre"], ns["competition_score"], ns["split_authors"]

LOG = []
def p(s=""):
    print(s); LOG.append(str(s))

THRESH = [None, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]
y_all = tr.Label.values
strat = tr.venue + "_" + tr.Label.astype(str)

def ridge_fp(Xa, ya, Xb, w=None):
    pred = np.clip(Ridge(alpha=3.0).fit(Xa, ya, sample_weight=w).predict(Xb), 1, 5)
    return (pred - 1) / 4, np.clip(1 - (pred - 1) / 2.0, 0, 1)       # gain; xác suất nhãn 1 (mẹo ánh xạ như baseline)

# ---------- H5: chủ đề LSA, fit một lần trên title train+test (không dùng nhãn) ----------
all_titles = pd.concat([tr.title, te.title]).values
tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode").fit_transform(all_titles)
LSA = {d: TruncatedSVD(d, random_state=0).fit_transform(tf)[:len(tr)] for d in (30, 100)}

# ---------- H4: đặc trưng tác giả làm trơn ----------
K_SMOOTH = 5.0
def author_stats(auth_list, labels):
    st = defaultdict(lambda: [0.0, 0.0, 0])                          # tổng nhãn, tổng (nhãn==1), số bài
    for s, l in zip(auth_list, labels):
        for a in split_authors(s):
            e = st[a]; e[0] += l; e[1] += (l == 1); e[2] += 1
    return st

def author_feats(auth_list, st, gm, g1):
    F = np.zeros((len(auth_list), 5))
    for i, s in enumerate(auth_list):
        lab, p1, n_known = [], [], 0
        for a in split_authors(s):
            if a in st and st[a][2] > 0:
                sm, s1, n = st[a]
                lab.append((sm + K_SMOOTH * gm) / (n + K_SMOOTH)); p1.append((s1 + K_SMOOTH * g1) / (n + K_SMOOTH)); n_known += 1
        F[i] = [np.mean(lab), np.max(lab), np.min(lab), np.mean(p1), n_known] if lab else [gm, gm, gm, g1, 0]
    return F

def te_train_val(a, b):
    """Đặc trưng tác giả cho dòng train (tính out-of-fold bên trong tập huấn luyện, tránh dùng nhãn của chính nó) và cho dòng val."""
    auth = tr.authors.values; ya = y_all[a]
    gm, g1 = ya.mean(), (ya == 1).mean()
    Fa = np.zeros((len(a), 5))
    for ia, ib in KFold(5, shuffle=True, random_state=0).split(a):
        st = author_stats(auth[a][ia], ya[ia]); Fa[ib] = author_feats(auth[a][ib], st, ya[ia].mean(), (ya[ia] == 1).mean())
    Fb = author_feats(auth[b], author_stats(auth[a], ya), gm, g1)
    return Fa, Fb

def add_dense(Xa, Xb, Fa, Fb):
    sc = StandardScaler().fit(Fa)
    return sp.hstack([Xa, sp.csr_matrix(sc.transform(Fa))]).tocsr(), sp.hstack([Xb, sp.csr_matrix(sc.transform(Fb))]).tocsr()

rows = []
for seed in (0, 1, 2):
    for fold, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, strat)):
        vb = tr.iloc[b]; m = (vb.venue != "iclp").values
        ids, y = vb.id.values[m], vb.Label.values[m]
        pre = make_pre(); Xa = pre.fit_transform(tr.iloc[a]); Xb = pre.transform(vb)
        cand = {"A_baseline": ridge_fp(Xa, y_all[a], Xb)}

        # H8a: bỏ iclp khỏi tập huấn luyện (tiền xử lý cũng fit lại không có iclp)
        keep = (tr.venue.values[a] != "iclp")
        pre8 = make_pre(); Xa8 = pre8.fit_transform(tr.iloc[a[keep]])
        cand["H8a_bo_iclp"] = ridge_fp(Xa8, y_all[a[keep]], pre8.transform(vb))
        # H8b: iclp trọng số 0,5
        cand["H8b_iclp_x0.5"] = ridge_fp(Xa, y_all[a], Xb, w=np.where(tr.venue.values[a] == "iclp", 0.5, 1.0))
        # H4: thêm đặc trưng tác giả làm trơn
        Fa, Fb = te_train_val(a, b); Xa4, Xb4 = add_dense(Xa, Xb, Fa, Fb)
        cand["H4_tac_gia_lam_tron"] = ridge_fp(Xa4, y_all[a], Xb4)
        # H5: thêm chủ đề LSA
        for d, Z in LSA.items():
            Xa5, Xb5 = add_dense(Xa, Xb, Z[a], Z[b])
            cand[f"H5_LSA{d}"] = ridge_fp(Xa5, y_all[a], Xb5)

        for name, (g, p1) in cand.items():
            g, p1 = g[m], p1[m]; w = y > 1
            auc = roc_auc_score((y == 1).astype(int), p1)
            rho = pd.Series(g[w]).rank().corr(pd.Series(y[w]).rank())
            for t in THRESH:
                pri = g * 10 + 1e-3
                if t is not None: pri = np.where(p1 >= t, 0.0, pri)
                Q, R, S = score(ids, pri, y)
                rows.append(dict(method=name, thresh=("none" if t is None else t), seed=seed, fold=fold, Q=Q, R=R, score=S, auc=auc, rho=rho))

res = pd.DataFrame(rows); res.to_csv(f"{OUT}/h8_h4_h5_all_runs.csv", index=False)
agg = res.groupby(["method", "thresh"], sort=False).agg(score=("score", "mean"), std=("score", "std")).reset_index()
p("=== ĐIỂM CV THEO NGƯỠNG ===")
for mth in agg.method.unique():
    p(f"-- {mth}"); p(agg[agg.method == mth].drop(columns="method").round(4).T.to_string(header=False)); p("")

base = res[(res.method == "A_baseline") & (res.thresh == 0.45)].set_index(["seed", "fold"]).score
out = []
for mth in agg.method.unique():
    sub = agg[(agg.method == mth) & (agg.thresh != "none")]; bt = sub.loc[sub.score.idxmax(), "thresh"]
    s_fix = res[(res.method == mth) & (res.thresh == 0.45)].set_index(["seed", "fold"])
    s_best = res[(res.method == mth) & (res.thresh == bt)].set_index(["seed", "fold"])
    d_fix, d_best = s_fix.score - base, s_best.score - base
    out.append(dict(method=mth, score_at_0_45=s_fix.score.mean(), diff_fix=d_fix.mean(), win_fix=(d_fix > 0).mean(),
                    best_thresh=bt, score_best=s_best.score.mean(), diff_best=d_best.mean(), diff_best_std=d_best.std(),
                    win_best=(d_best > 0).mean(), AUC=s_best.auc.mean(), rho=s_best.rho.mean()))
p("=== SO SÁNH THEO CẶP VỚI BASELINE A (ngưỡng 0,45) ===")
p("diff_fix: chênh ở ngưỡng cố định 0,45 (không tối ưu ngưỡng); diff_best: mỗi cách ở ngưỡng tốt nhất của chính nó (hơi lạc quan)")
p(pd.DataFrame(out).round(4).to_string(index=False))
open(f"{OUT}/h8_h4_h5_results.txt", "w", encoding="utf-8").write("\n".join(LOG) + "\n")
