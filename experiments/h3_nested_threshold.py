"""
h3_nested_threshold.py - H3: chọn ngưỡng loại (gate) bằng CV lồng (nested), không dùng nhãn của fold ngoài.

Với mỗi (seed, fold ngoài): chạy 5-fold TRONG tập huấn luyện của fold ngoài để lấy dự đoán out-of-fold,
chọn ngưỡng t* làm điểm tối đa trên các paper không-iclp (làm mượt đường điểm bằng trung bình trượt 3 ô),
rồi áp t* cho fold ngoài bằng mô hình huấn luyện trên toàn bộ tập huấn luyện ngoài.
So sánh: cố định 0,45 | nested t* | 'oracle' (ngưỡng tốt nhất chọn bằng chính fold ngoài: cận trên lạc quan) | không dùng ngưỡng.
Chạy: python3 -I h3_nested_threshold.py <thư_mục_csv> <thư_mục_ghi> [số_seed]
"""
import sys, os, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.model_selection import StratifiedKFold
import lego_lab as L

DATA, OUT = sys.argv[1], sys.argv[2]; NS = int(sys.argv[3]) if len(sys.argv) > 3 else 10
ctx = L.Context(*L.load_data(DATA)); tr = ctx.tr; y = ctx.y
BLOCKS = ["title_tfidf", "venue", "numeric", "char35"]; head = L.make_head("ridge:3")
GRID = np.round(np.arange(0.25, 0.751, 0.025), 3)
strat = tr.venue + "_" + tr.Label.astype(str)

def fit_pred(a, b):
    blocks = [L.make_block(s).build(ctx, a, b) for s in BLOCKS]
    Xa = sp.hstack([x[0] for x in blocks]).tocsr(); Xb = sp.hstack([x[1] for x in blocks]).tocsr()
    return head(Xa, y[a], Xb)

def curve(ids, yy, g, p1):
    return np.array([L.competition_score(ids, np.where(p1 >= t, 0.0, g * 10 + 1e-3), yy)[2] for t in GRID])

rows, chosen = [], []
for seed in range(NS):
    for fold, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, strat)):
        # --- vòng trong: dự đoán out-of-fold bên trong a ---
        G = np.zeros(len(a)); P = np.zeros(len(a))
        for ia, ib in StratifiedKFold(5, shuffle=True, random_state=100 + seed).split(a, strat.values[a]):
            g_, p_ = fit_pred(a[ia], a[ib]); G[ib], P[ib] = g_, p_
        m_in = (tr.venue.values[a] != "iclp")
        cin = curve(tr.id.values[a][m_in], y[a][m_in], G[m_in], P[m_in])
        sm = np.convolve(np.pad(cin, 1, mode="edge"), np.ones(3) / 3, mode="valid")
        t_star = GRID[int(np.argmax(sm))]; chosen.append(t_star)
        # --- fold ngoài ---
        g, p1 = fit_pred(a, b); mo = (tr.venue.values[b] != "iclp")
        ids, yy = tr.id.values[b][mo], y[b][mo]; c = curve(ids, yy, g[mo], p1[mo])
        rows.append(dict(seed=seed, fold=fold, fixed045=c[list(GRID).index(0.45)], nested=c[list(GRID).index(t_star)],
                         oracle=c.max(), no_gate=L.competition_score(ids, g[mo] * 10 + 1e-3, yy)[2], t_star=t_star))
res = pd.DataFrame(rows); res.to_csv(f"{OUT}/h3_nested_runs.csv", index=False)
ps = res.groupby("seed").mean(numeric_only=True)
lines = [f"=== H3: chọn ngưỡng bằng nested CV ({NS} seed x 5 fold ngoài; recipe REF = {', '.join(BLOCKS)}; ridge:3) ===",
         f"{'cách chọn ngưỡng':34s} {'điểm TB':>8s} {'chênh vs cố định 0,45':>24s}"]
for k, name in [("fixed045", "cố định 0,45"), ("nested", "nested CV (t* chọn trong tập huấn luyện)"), ("oracle", "oracle (cận trên, lạc quan)"), ("no_gate", "không loại ai (chỉ xếp hạng)")]:
    d = ps[k] - ps["fixed045"]
    lines.append(f"{name:34s} {res[k].mean():8.4f} {d.mean():+.4f} ± {d.std()/np.sqrt(len(d)):.4f}" + ("" if k == "fixed045" else ("  *" if abs(d.mean()) > 2 * d.std() / np.sqrt(len(d)) else "")))
ch = pd.Series(chosen)
lines += ["", f"Ngưỡng t* được chọn: trung bình {ch.mean():.3f}, độ lệch chuẩn {ch.std():.3f}, khoảng [{ch.min():.3f}, {ch.max():.3f}]",
          "Phân bố: " + ", ".join(f"{k}:{v}" for k, v in ch.value_counts().sort_index().items())]
print("\n".join(lines)); open(f"{OUT}/h3_nested_results.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
