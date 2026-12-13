"""
09_discovery_screen.py - Vòng KHÁM PHÁ: mỗi thí nghiệm chỉ đổi MỘT thứ so với baseline, đo bằng 50 lần chạy.

Khung: 10 lần lặp (seed) x 5 fold; chấm trên paper không thuộc iclp; baseline = Ridge(alpha=3), loại nếu p1>=0,45.
Sai số: với mỗi seed lấy trung bình 5 fold, rồi tính chênh với baseline theo từng seed; SE = std(chênh)/sqrt(10).
Dấu * nghĩa là |chênh| > 2 x SE (có dấu hiệu thật), vẫn cần kiểm lại trên seed mới trước khi tin.

Các thí nghiệm:
  ABL_*       bỏ một nhóm đặc trưng khỏi baseline (để biết tín hiệu nằm ở đâu)
  LSA_d       thêm d chiều chủ đề LSA (d = 10, 20, 30, 50)
  KNN10       thêm đặc trưng hàng xóm gần nhất (k=10) theo độ giống title
  CHAR35      thêm TF-IDF ký tự (3-5) trên title
  VENUE_YEAR  thêm one-hot venue x năm
Chỉ số: score@0,45 (ngưỡng cố định), score_band (trung bình ngưỡng 0,40..0,60), AUC (tách nhãn 1 khỏi >=2),
        rho (xếp hạng trong nhóm >=2), order_only (đề xuất tất cả, chỉ xét thứ tự).
Chạy: python 09_discovery_screen.py <thư_mục_csv> <thư_mục_ghi>
"""
import os, sys, warnings, numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
warnings.filterwarnings("ignore")

DATA = sys.argv[1]; OUT = sys.argv[2]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "03_baseline_cv.py"), encoding="utf-8").read().split("# 4. CROSS-VALIDATION")[0].rsplit("# ----", 1)[0]
ns = {"__name__": "feat"}
sys.argv = ["x", DATA, OUT]
exec(compile(src, "03_features", "exec"), ns)
tr, te, make_pre, score = ns["tr"], ns["te"], ns["make_pre"], ns["competition_score"]
split_authors, NUM = ns["split_authors"], ns["NUM"]

LOG = []
def p(s=""):
    print(s); LOG.append(str(s))

y_all = tr.Label.values
strat = tr.venue + "_" + tr.Label.astype(str)
tr["venue_year"] = tr.venue + "_" + tr.year.astype(int).astype(str)
BAND = [0.4, 0.45, 0.5, 0.55, 0.6]
SEEDS = range(10)

def ridge_fp(Xa, ya, Xb):
    pred = np.clip(Ridge(alpha=3.0).fit(Xa, ya).predict(Xb), 1, 5)
    return (pred - 1) / 4, np.clip(1 - (pred - 1) / 2.0, 0, 1)

def make_pre_sub(groups):
    comp = []
    if "title" in groups: comp.append(("title", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode"), "title"))
    if "venue" in groups: comp.append(("venue", OneHotEncoder(handle_unknown="ignore"), ["venue"]))
    if "auth" in groups: comp.append(("auth", CountVectorizer(tokenizer=split_authors, lowercase=False, binary=True, min_df=2, token_pattern=None), "authors"))
    if "num" in groups: comp.append(("num", StandardScaler(), NUM))
    return ColumnTransformer(comp)

def add_dense(Xa, Xb, Fa, Fb):
    sc = StandardScaler().fit(Fa)
    return sp.hstack([Xa, sp.csr_matrix(sc.transform(Fa))]).tocsr(), sp.hstack([Xb, sp.csr_matrix(sc.transform(Fb))]).tocsr()

# --- thành phần tính một lần (không dùng nhãn) ---
all_titles = pd.concat([tr.title, te.title]).values
tf_all = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode").fit_transform(all_titles)
LSA = {d: TruncatedSVD(d, random_state=0).fit_transform(tf_all)[:len(tr)] for d in (10, 20, 30, 50)}
S = (tf_all[:len(tr)] @ tf_all[:len(tr)].T).toarray()                # độ giống cosine giữa title train

def knn_feats(rows, pool, self_in_pool, k=10):
    sub = S[np.ix_(rows, pool)].copy()
    if self_in_pool: sub[np.arange(len(rows)), np.arange(len(rows))] = -1.0     # leave-one-out
    top = np.argpartition(-sub, k, axis=1)[:, :k]
    sims = np.take_along_axis(sub, top, 1); labs = y_all[pool][top]
    w = np.clip(sims, 0, None) + 1e-6
    return np.column_stack([(w * labs).sum(1) / w.sum(1), (w * (labs == 1)).sum(1) / w.sum(1), sims.mean(1), sims.max(1)])

oof_g = np.full(len(tr), np.nan); oof_p = np.full(len(tr), np.nan)
rows = []
for seed in SEEDS:
    for fold, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, strat)):
        ta, vb = tr.iloc[a], tr.iloc[b]; m = (vb.venue != "iclp").values
        ids, y = vb.id.values[m], vb.Label.values[m]
        pre = make_pre(); Xa = pre.fit_transform(ta); Xb = pre.transform(vb)
        cand = {"A_baseline": ridge_fp(Xa, y_all[a], Xb)}
        if seed == 0:
            oof_g[b], oof_p[b] = cand["A_baseline"]
        # --- ablation: bỏ từng nhóm ---
        for name, groups in {"ABL_no_title": {"venue", "auth", "num"}, "ABL_no_venue": {"title", "auth", "num"},
                             "ABL_no_authors": {"title", "venue", "num"}, "ABL_no_num": {"title", "venue", "auth"}}.items():
            pr = make_pre_sub(groups); cand[name] = ridge_fp(pr.fit_transform(ta), y_all[a], pr.transform(vb))
        # --- LSA ---
        for d, Z in LSA.items():
            Xa2, Xb2 = add_dense(Xa, Xb, Z[a], Z[b]); cand[f"LSA_{d}"] = ridge_fp(Xa2, y_all[a], Xb2)
        # --- kNN ---
        Xa2, Xb2 = add_dense(Xa, Xb, knn_feats(a, a, True), knn_feats(b, a, False)); cand["KNN10"] = ridge_fp(Xa2, y_all[a], Xb2)
        # --- char n-gram ---
        ch = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True).fit(ta.title)
        cand["CHAR35"] = ridge_fp(sp.hstack([Xa, ch.transform(ta.title)]).tocsr(), y_all[a], sp.hstack([Xb, ch.transform(vb.title)]).tocsr())
        # --- venue x năm ---
        oh = OneHotEncoder(handle_unknown="ignore").fit(ta[["venue_year"]])
        cand["VENUE_YEAR"] = ridge_fp(sp.hstack([Xa, oh.transform(ta[["venue_year"]])]).tocsr(), y_all[a],
                                      sp.hstack([Xb, oh.transform(vb[["venue_year"]])]).tocsr())

        for name, (g, p1) in cand.items():
            g, p1 = g[m], p1[m]; w = y > 1
            sc = {t: score(ids, np.where(p1 >= t, 0.0, g * 10 + 1e-3), y)[2] for t in BAND}
            rows.append(dict(method=name, seed=seed, fold=fold, s045=sc[0.45], band=np.mean(list(sc.values())),
                             order_only=score(ids, g * 10 + 1e-3, y)[2], auc=roc_auc_score((y == 1).astype(int), p1),
                             rho=pd.Series(g[w]).rank().corr(pd.Series(y[w]).rank())))

res = pd.DataFrame(rows); res.to_csv(f"{OUT}/discovery_all_runs.csv", index=False)
per_seed = res.groupby(["method", "seed"]).mean(numeric_only=True).reset_index()
base = per_seed[per_seed.method == "A_baseline"].set_index("seed")
out = []
for mth in per_seed.method.unique():
    s = per_seed[per_seed.method == mth].set_index("seed"); r = dict(method=mth, score_045=res[res.method == mth].s045.mean())
    for k in ("s045", "band", "auc", "rho", "order_only"):
        d = s[k] - base[k]; se = d.std() / np.sqrt(len(d))
        r[f"d_{k}"] = d.mean(); r[f"se_{k}"] = se; r[f"sig_{k}"] = "*" if mth != "A_baseline" and abs(d.mean()) > 2 * se else ""
    out.append(r)
o = pd.DataFrame(out)
p("=== VÒNG KHÁM PHÁ: chênh so với baseline (10 seed x 5 fold; SE tính theo seed) ===")
p(f"baseline: score@0,45 = {res[res.method=='A_baseline'].s045.mean():.4f} | band = {res[res.method=='A_baseline'].band.mean():.4f} | "
  f"AUC = {res[res.method=='A_baseline'].auc.mean():.4f} | rho = {res[res.method=='A_baseline'].rho.mean():.4f} | order_only = {res[res.method=='A_baseline'].order_only.mean():.4f}\n")
show = o[o.method != "A_baseline"]
p(f"{'thí nghiệm':14s} {'d_score@.45':>14s} {'d_band':>14s} {'d_AUC':>14s} {'d_rho':>14s} {'d_order_only':>14s}")
for _, r in show.iterrows():
    f = lambda k: f"{r['d_'+k]:+.4f}±{r['se_'+k]:.4f}{r['sig_'+k] or ' '}"
    p(f"{r.method:14s} {f('s045'):>14s} {f('band'):>14s} {f('auc'):>14s} {f('rho'):>14s} {f('order_only'):>14s}")

# --- phân tích lỗi (seed 0, dự đoán out-of-fold của baseline) ---
d = tr.assign(g=oof_g, p1=oof_p)
d = d[(d.venue != "iclp") & d.g.notna()]
p("\n=== PHÂN TÍCH LỖI (baseline, seed 0, không gồm iclp) ===")
fp_ = d[d.Label == 1].sort_values("g", ascending=False).head(12)
fn_ = d[d.Label >= 4].sort_values("g").head(12)
p("A. Mô hình tin là ĐÁNG ĐỌC nhưng thực tế nhãn 1:")
for _, r in fp_.iterrows(): p(f"  [{r.venue} {int(r.year)}] g={r.g:.2f}  {r.title[:95]}")
p("B. Mô hình tin là DỞ nhưng thực tế nhãn >= 4:")
for _, r in fn_.iterrows(): p(f"  [{r.venue} {int(r.year)}] nhãn={r.Label} g={r.g:.2f}  {r.title[:95]}")
open(f"{OUT}/discovery_results.txt", "w", encoding="utf-8").write("\n".join(LOG) + "\n")
