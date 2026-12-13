"""
07_h1_h2_gate_ordinal.py - Thí nghiệm H1 và H2.

  A  baseline : Ridge(alpha=3) cho thứ tự; xác suất nhãn 1 suy thô từ nhãn dự đoán (mẹo ánh xạ)
  H1          : thứ tự vẫn do Ridge, nhưng cổng chọn là Logistic nhị phân P(y>1)
  H2          : phân rã thứ tự: 4 Logistic nhị phân P(y>k), k=1..4
                gain kỳ vọng = (P(y>1)+P(y>2)+P(y>3)+P(y>4))/4   (đúng bằng E[(y-1)/4])
                cổng chọn = P(y>1)

Khung đánh giá giống 03_baseline_cv.py: 5 fold x 3 lần lặp, chấm trên paper không thuộc iclp.
Chạy: python 07_h1_h2_gate_ordinal.py <thư_mục_csv> <thư_mục_ghi>
"""
import os, sys, warnings, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings("ignore")

DATA = sys.argv[1]; OUT = sys.argv[2]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "03_baseline_cv.py"), encoding="utf-8").read().split("# 4. CROSS-VALIDATION")[0].rsplit("# ----", 1)[0]
ns = {"__name__": "feat"}
sys.argv = ["x", DATA, OUT]
exec(compile(src, "03_features", "exec"), ns)
tr, make_pre, fit_predict, score = ns["tr"], ns["make_pre"], ns["fit_predict"], ns["competition_score"]

LOG = []
def p(s=""):
    print(s); LOG.append(str(s))

THRESH = [None, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75]     # loại nếu P(nhãn 1) >= ngưỡng
CS = [0.5, 2.0, 8.0]
y_all = tr.Label.values
strat = tr.venue + "_" + tr.Label.astype(str)

def ordinal_probs(Xa, ya, Xb, C):
    """P(y>k) cho k=1..4, mỗi k là một Logistic nhị phân."""
    return np.column_stack([
        LogisticRegression(C=C, max_iter=2000).fit(Xa, (ya > k).astype(int)).predict_proba(Xb)[:, 1]
        for k in (1, 2, 3, 4)])

rows = []
for seed in (0, 1, 2):
    for fold, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, strat)):
        pre = make_pre(); Xa = pre.fit_transform(tr.iloc[a]); Xb = pre.transform(tr.iloc[b])
        vb = tr.iloc[b]; m = (vb.venue != "iclp").values
        ids, y = vb.id.values[m], vb.Label.values[m]
        g_ridge, p1_ridge = fit_predict("ridge", 3.0, Xa, y_all[a], Xb)

        cand = {"A_baseline": (g_ridge, p1_ridge)}
        for C in CS:
            P = ordinal_probs(Xa, y_all[a], Xb, C)
            cand[f"H1_ridge+gateLR(C={C})"] = (g_ridge, 1 - P[:, 0])
            cand[f"H2_ordinal(C={C})"] = (P.mean(axis=1), 1 - P[:, 0])

        for name, (g, p1) in cand.items():
            g, p1 = g[m], p1[m]
            w = y > 1
            auc = roc_auc_score((y == 1).astype(int), p1)
            rho = pd.Series(g[w]).rank().corr(pd.Series(y[w]).rank())
            for t in THRESH:
                pri = g * 10 + 1e-3
                if t is not None: pri = np.where(p1 >= t, 0.0, pri)
                Q, R, S = score(ids, pri, y)
                rows.append(dict(method=name, thresh=("none" if t is None else t), seed=seed, fold=fold,
                                 Q=Q, R=R, score=S, auc=auc, rho=rho))

res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/h1_h2_all_runs.csv", index=False)

# --- tổng hợp ---
agg = res.groupby(["method", "thresh"], sort=False).agg(Q=("Q", "mean"), R=("R", "mean"),
        score=("score", "mean"), std=("score", "std")).reset_index()
p("=== H1 / H2: ĐIỂM CV THEO NGƯỠNG (5 fold x 3 lần lặp, paper không thuộc iclp) ===")
for mth in agg.method.unique():
    p(f"-- {mth}")
    p(agg[agg.method == mth].drop(columns="method").round(4).to_string(index=False)); p("")

# so sánh theo cặp với baseline tại cấu hình cố định của nó (ngưỡng 0,45)
base = res[(res.method == "A_baseline") & (res.thresh == 0.45)].set_index(["seed", "fold"]).score
p("=== SO SÁNH THEO CẶP VỚI BASELINE A (ngưỡng 0,45), mỗi phương pháp ở ngưỡng tốt nhất của chính nó ===")
p("Lưu ý: ngưỡng tốt nhất chọn trên cùng dữ liệu CV nên hơi lạc quan; 15 lần chạy không hoàn toàn độc lập.")
out = []
for mth in agg.method.unique():
    sub = agg[(agg.method == mth) & (agg.thresh != "none")]
    bt = sub.loc[sub.score.idxmax(), "thresh"]
    s = res[(res.method == mth) & (res.thresh == bt)].set_index(["seed", "fold"])
    diff = s.score - base
    out.append(dict(method=mth, best_thresh=bt, score=s.score.mean(), diff_vs_A=diff.mean(),
                    diff_std=diff.std(), win_rate=(diff > 0).mean(), AUC_gate=s.auc.mean(), rho_within=s.rho.mean()))
o = pd.DataFrame(out)
p(o.round(4).to_string(index=False))

none = agg[agg.thresh == "none"].set_index("method").score
p("\n=== CHỈ XÉT THỨ TỰ (đề xuất tất cả, không loại): ===")
p(none.round(4).to_string())
open(f"{OUT}/h1_h2_results.txt", "w", encoding="utf-8").write("\n".join(LOG) + "\n")
