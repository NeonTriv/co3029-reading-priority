"""
h10_blend.py - H10: gộp nhiều mô hình (ensemble). Mỗi 'thành viên' = (công thức đặc trưng, mô hình).
Thứ tự (g): trung bình hạng phần trăm của g các thành viên (chỉ quan tâm thứ tự). Gate (p1): trung bình p1.
Vì gộp làm đổi độ hiệu chuẩn của p1, ngoài score@0,45 còn báo 'đỉnh' = điểm cao nhất trên lưới ngưỡng 0,30..0,70 (lạc quan, nhưng công bằng giữa các cách gộp).
Chạy: python3 -I h10_blend.py <thư_mục_csv> <thư_mục_ghi> [số_seed]
"""
import sys, os, itertools, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
import lego_lab as L

DATA, OUT = sys.argv[1], sys.argv[2]; NS = int(sys.argv[3]) if len(sys.argv) > 3 else 10
ctx = L.Context(*L.load_data(DATA)); tr = ctx.tr; y = ctx.y
REF = ["title_tfidf", "venue", "numeric", "char35"]
DENSE = REF + ["lsa:30", "knn:10", "te_auth"]
MEMBERS = {"R": (REF, "ridge:3"), "O": (REF, "ordinal:2"), "Lg": (DENSE, "lgbm:300"), "Lr": (DENSE, "lgbmrank:300"),
           "Rk": (REF + ["lsa:30", "knn:10"], "ridge:3"),
           "R2": (["title_tfidf*0.5", "venue", "numeric", "char:char_wb:2-4:3", "authors_hot*0.3"], "ridge:3")}
BLENDS = {"R": ["R"], "R+O": ["R", "O"], "R+Lg": ["R", "Lg"], "R+Lr": ["R", "Lr"], "R+Rk": ["R", "Rk"], "R+R2": ["R", "R2"],
          "R+O+Lg": ["R", "O", "Lg"], "R+O+Lg+Lr": ["R", "O", "Lg", "Lr"], "R+R2+O": ["R", "R2", "O"], "tat_ca": list(MEMBERS)}
WEIGHTED = {"2R+Lg": {"R": 2, "Lg": 1}, "2R+O+Lg": {"R": 2, "O": 1, "Lg": 1}}
GRID = np.round(np.arange(0.30, 0.701, 0.05), 2)
heads = {h: L.make_head(h) for h in {v[1] for v in MEMBERS.values()}}
strat = tr.venue + "_" + tr.Label.astype(str)
pct = lambda v: rankdata(v) / len(v)

rows = []
for seed in range(NS):
    for fold, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, strat)):
        cache = {}
        def get(s):
            if s not in cache: cache[s] = L.make_block(s).build(ctx, a, b)
            return cache[s]
        mo = (tr.venue.values[b] != "iclp"); ids, yy = tr.id.values[b][mo], y[b][mo]
        pred = {}
        for name, (blocks, h) in MEMBERS.items():
            Xa = sp.hstack([get(s)[0] for s in blocks]).tocsr(); Xb = sp.hstack([get(s)[1] for s in blocks]).tocsr()
            g, p1 = heads[h](Xa, y[a], Xb); pred[name] = (pct(g[mo]), p1[mo])
        combos = {k: {m: 1 for m in v} for k, v in BLENDS.items()}; combos.update(WEIGHTED)
        for name, w in combos.items():
            sw = sum(w.values()); g = sum(w[m] * pred[m][0] for m in w) / sw; p1 = sum(w[m] * pred[m][1] for m in w) / sw
            sc = {t: L.competition_score(ids, np.where(p1 >= t, 0.0, g * 10 + 1e-3), yy)[2] for t in GRID}
            best_t = max(sc, key=sc.get)
            rows.append(dict(blend=name, seed=seed, fold=fold, s045=sc[0.45] if 0.45 in sc else np.nan, band=np.mean([sc[t] for t in GRID if 0.4 <= t <= 0.6]),
                             peak=sc[best_t], best_t=best_t, order_only=L.competition_score(ids, g * 10 + 1e-3, yy)[2]))
res = pd.DataFrame(rows); res.to_csv(f"{OUT}/h10_blend_runs.csv", index=False)
ps = res.groupby(["blend", "seed"])[["s045", "band", "peak", "order_only"]].mean()
lines = [f"=== H10: gộp mô hình ({NS} seed x 5 fold; so với R = ridge trên REF) ===",
         "thành viên: " + "; ".join(f"{k} = [{','.join(v[0])}] + {v[1]}" for k, v in MEMBERS.items()), "",
         f"{'blend':12s} {'score@.45':>9s} {'d_s045':>14s} {'d_band':>14s} {'d_peak':>14s} {'d_order':>14s} {'t*':>5s}"]
for bl in res.blend.unique():
    r = [f"{bl:12s} {res[res.blend==bl].s045.mean():9.4f}"]
    for k in ("s045", "band", "peak", "order_only"):
        d = ps.loc[bl][k] - ps.loc["R"][k]; se = d.std() / np.sqrt(len(d))
        r.append("—".rjust(14) if bl == "R" else f"{d.mean():+.4f}±{se:.4f}{'*' if abs(d.mean()) > 2*se else ' '}".rjust(14))
    r.append(f"{res[res.blend==bl].best_t.mean():5.2f}"); lines.append(" ".join(r))
print("\n".join(lines)); open(f"{OUT}/h10_blend_results.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
