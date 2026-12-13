"""
make_submission_v5.py - Tạo file nộp v5: gộp 6 công thức Ridge từ tìm kiếm ngẫu nhiên (K36,K19,K38,K46,K32,K59) (v2 + embedding BGE x0,08 / SPECTER x0,07 từ file emb_*.npy tạo bởi embed_titles.py).
Quy trình: (1) huấn luyện 3 thành viên trên TOÀN BỘ train; (2) dự đoán test; (3) thứ tự = trung bình hạng phần trăm, gate = trung bình p1;
(4) ngưỡng t* chọn bằng CV 5-fold x 2 lần lặp trên train (chỉ chấm paper không-iclp, làm mượt 3 ô); (5) p1 >= t* -> priority 0.
Chạy: python3 -I make_submission_v5.py <thư_mục_csv> <thư_mục_ghi>      (seed cố định, kết quả lặp lại được)
"""
import sys, os, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
import lego_lab as L

DATA, OUT = sys.argv[1], sys.argv[2]
tr, te = L.load_data(DATA); full = pd.concat([tr, te.assign(Label=1)], ignore_index=True)    # nhãn giả của test chỉ để ghép bảng; KHÔNG dùng khi huấn luyện
ctx = L.Context(full, full.iloc[:0]); ctx.y = np.concatenate([tr.Label.values, np.ones(len(te), int)])
ctx.te = te                                                                                   # (các mảnh dùng ở đây chỉ học từ dòng huấn luyện)
REF = ["title_tfidf", "venue", "numeric", "char35"]
BASE = ["venue", "numeric"]
MEMBERS = {   # 6 công thức Ridge chọn từ tìm kiếm ngẫu nhiên (random_search.py, chọn ở seed 0-4; xác nhận ở seed 100-107)
    "K36": (BASE + ["title_tfidf", "char35*0.5", "char:char_wb:2-4:3", "emb:bge*0.05", "emb:e5base*0.03", "knn:10", "lsa:30*0.5", "te_auth", "cite", "rules:12*0.5", "te_vy"], "ridge:5"),
    "K19": (BASE + ["title_tfidf", "char:char_wb:2-4:3*0.5", "authors_hot*0.3", "emb:bge*0.05", "emb:e5base*0.03", "emb:specter*0.05", "emb:minilm*0.05", "id_nb:8*0.5", "te_vy", "year_oh"], "ridge:5"),
    "K38": (BASE + ["title_tfidf*0.5", "char35", "char:char_wb:2-4:3", "authors_hot*0.3", "emb:bge*0.05", "emb:e5base*0.05", "emb:specter*0.05", "te_auth", "id_nb:8*0.5", "cite", "te_vy", "year_oh"], "ridge:3"),
    "K46": (BASE + ["title_tfidf*0.5", "char35*0.5", "char:char_wb:2-4:3*0.5", "authors_hot*0.3", "emb:bge*0.08", "emb:specter*0.05", "lsa:30*0.5", "id_nb:8*0.5", "cite", "te_vy"], "ridge:3"),
    "K32": (BASE + ["title_tfidf*0.5", "authors_hot*0.3", "emb:bge*0.08", "emb:e5base*0.05", "lsa:30*0.5", "id_nb:8*0.5", "cite", "te_vy"], "ridge:5"),
    "K59": (BASE + ["title_tfidf*0.5", "char:char_wb:2-4:3*0.5", "emb:bge*0.08", "id_nb:8*0.5", "cite", "rules:12*0.5"], "ridge:3")}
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
for rep in range(2):
    G = {m: np.zeros(n) for m in MEMBERS}; P = {m: np.zeros(n) for m in MEMBERS}
    for ia, ib in StratifiedKFold(5, shuffle=True, random_state=200 + rep).split(tr, strat):
        pr = members_pred(idx_tr[ia], idx_tr[ib])
        for m in MEMBERS: G[m][ib], P[m][ib] = pr[m]
    mo = np.where(tr.venue.values != "iclp")[0]; g, p1 = blend({m: (G[m], P[m]) for m in MEMBERS}, mo)
    curves.append([L.competition_score(tr.id.values[mo], np.where(p1 >= t, 0.0, g * 10 + 1e-3), tr.Label.values[mo])[2] for t in GRID])
cur = np.mean(curves, 0); sm = np.convolve(np.pad(cur, 1, mode="edge"), np.ones(3) / 3, mode="valid"); t_star = float(GRID[int(np.argmax(sm))])
print("Score by threshold (OOF, non-iclp):", {float(k): float(v) for k, v in zip(GRID, cur.round(4))}); print("t* =", t_star)

pred = members_pred(idx_tr, idx_te); g, p1 = blend(pred)
pri = np.where(p1 >= t_star, 0.0, g * 10 + 1e-3)
sub = pd.DataFrame({"id": te.id.values, "priority": pri})
assert len(sub) == 596 and sub.id.is_unique and np.isfinite(sub.priority).all()
sub.to_csv(f"{OUT}/submission_v5_random6.csv", index=False)
print(f"Wrote submission_v5_random6.csv: {len(sub)} rows, {(pri == 0).sum()} papers with priority 0 ({(pri == 0).mean():.1%}), {(pri > 0).sum()} papers recommended")
print("Exclusion rate by venue:", pd.Series(pri == 0).groupby(te.venue.values).mean().round(3).to_dict())
