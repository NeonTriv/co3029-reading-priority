"""v4_curve.py - Kiểm tra ngưỡng của v4 trên 6 seed mới (300-305). Chạy: python experiments/v4_curve.py <thư_mục_csv> <thư_mục_ghi>"""
"""
make_submission_v4.py - Tạo file nộp v4: gộp 9 mô hình (Rb,Rs,Re,Rg,R2b,R2e,R2b5,Ob,Oe) (v2 + embedding BGE x0,08 / SPECTER x0,07 từ file emb_*.npy tạo bởi embed_titles.py).
Quy trình: (1) huấn luyện 3 thành viên trên TOÀN BỘ train; (2) dự đoán test; (3) thứ tự = trung bình hạng phần trăm, gate = trung bình p1;
(4) ngưỡng t* chọn bằng CV 5-fold x 2 lần lặp trên train (chỉ chấm paper không-iclp, làm mượt 3 ô); (5) p1 >= t* -> priority 0.
Chạy: python3 -I make_submission_v4.py <thư_mục_csv> <thư_mục_ghi>      (seed cố định, kết quả lặp lại được)
"""
import sys, os, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
import lego_lab as L

DATA, OUT = sys.argv[1], sys.argv[2]
tr, te = L.load_data(DATA); full = pd.concat([tr, te.assign(Label=1)], ignore_index=True)    # nhãn giả của test chỉ để ghép bảng; KHÔNG dùng khi huấn luyện
ctx = L.Context(full, full.iloc[:0]); ctx.y = np.concatenate([tr.Label.values, np.ones(len(te), int)])
ctx.te = te                                                                                   # (các mảnh dùng ở đây chỉ học từ dòng huấn luyện)
REF = ["title_tfidf", "venue", "numeric", "char35"]
EB = "emb:bge*0.08"; ES = "emb:specter*0.07"; EE = "emb:e5base*0.05"; EG = "emb:bgebase*0.035"
R2B = ["title_tfidf*0.5", "venue", "numeric", "char:char_wb:2-4:3", "authors_hot*0.3"]
MEMBERS = {"Rb": (REF + [EB], "ridge:3"), "Rs": (REF + [ES], "ridge:3"), "Re": (REF + [EE], "ridge:3"), "Rg": (REF + [EG], "ridge:3"),
           "R2b": (R2B + [EB], "ridge:3"), "R2e": (R2B + [EE], "ridge:3"), "R2b5": (R2B + [EB], "ridge:5"), "Ob": (REF + [EB], "ordinal:2"), "Oe": (REF + [EE], "ordinal:2")}
heads = {h: L.make_head(h) for h in {v[1] for v in MEMBERS.values()}}
pct = lambda v: rankdata(v) / len(v)
def members_pred(a, b):
    cache = {}
    def get(s):
        if s not in cache: cache[s] = L.make_block(s).build(ctx, a, b)
        return cache[s]
    out = {}
    for n, (bl, h) in MEMBERS.items():
        Xa = sp.hstack([get(s)[0] for s in bl]).tocsr(); Xb = sp.hstack([get(s)[1] for s in bl]).tocsr()
        g, p1 = heads[h](Xa, ctx.y[a], Xb); out[n] = (g, p1)
    return out
def blend(pred, idx=None):
    sel = (lambda v: v) if idx is None else (lambda v: v[idx])
    return np.mean([pct(sel(pred[m][0])) for m in pred], 0), np.mean([sel(pred[m][1]) for m in pred], 0)

n = len(tr); idx_tr = np.arange(n); idx_te = np.arange(n, len(full))
GRID = np.round(np.arange(0.25, 0.751, 0.025), 3); curves = []
strat = tr.venue + "_" + tr.Label.astype(str)
for rep in range(6):
    G = {m: np.zeros(n) for m in MEMBERS}; P = {m: np.zeros(n) for m in MEMBERS}
    for ia, ib in StratifiedKFold(5, shuffle=True, random_state=300 + rep).split(tr, strat):
        pr = members_pred(idx_tr[ia], idx_tr[ib])
        for m in MEMBERS: G[m][ib], P[m][ib] = pr[m]
    mo = np.where(tr.venue.values != "iclp")[0]; g, p1 = blend({m: (G[m], P[m]) for m in MEMBERS}, mo)
    curves.append([L.competition_score(tr.id.values[mo], np.where(p1 >= t, 0.0, g * 10 + 1e-3), tr.Label.values[mo])[2] for t in GRID])
cur = np.mean(curves, 0); sm = np.convolve(np.pad(cur, 1, mode="edge"), np.ones(3) / 3, mode="valid"); t_star = float(GRID[int(np.argmax(sm))])
print("đường điểm theo ngưỡng (OOF, không-iclp):", dict(zip(GRID, cur.round(4)))); print("t* =", t_star)


np.save(f"{OUT}/v4_curves.npy", np.array(curves))
print("per-seed best:", [float(GRID[int(np.argmax(c))]) for c in curves])
for t in (0.40,0.425,0.45,0.475,0.5,0.525,0.55): print(t, round(float(cur[list(GRID).index(t)]),4), [round(c[list(GRID).index(t)],4) for c in curves])
