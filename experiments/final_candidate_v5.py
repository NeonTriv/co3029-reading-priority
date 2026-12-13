"""
final_candidate_cv.py - Đánh giá CÔNG THỨC CUỐI ỨNG VIÊN: gộp mô hình (H10) + ngưỡng chọn bằng nested CV (H3).
Mọi quyết định (ngưỡng) chỉ dùng dữ liệu bên trong tập huấn luyện của fold ngoài. Các thành viên/blend được chọn từ kết quả H10 (có lạc quan chọn lọc nhẹ).
Chạy: python3 -I final_candidate_cv.py <thư_mục_csv> <thư_mục_ghi> [số_seed]
"""
import sys, os, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
import lego_lab as L

DATA, OUT = sys.argv[1], sys.argv[2]; NS = int(sys.argv[3]) if len(sys.argv) > 3 else 5
ctx = L.Context(*L.load_data(DATA)); tr = ctx.tr; y = ctx.y
REF = ["title_tfidf", "venue", "numeric", "char35"]
EB = "emb:bge*0.08"; ES = "emb:specter*0.07"; EE = "emb:e5base*0.05"; EG = "emb:bgebase*0.035"
R2B = ["title_tfidf*0.5", "venue", "numeric", "char:char_wb:2-4:3", "authors_hot*0.3"]
BASE = ["venue", "numeric"]
MEMBERS = {   # v4
    "Rb": (REF + [EB], "ridge:3"), "Rs": (REF + [ES], "ridge:3"), "Re": (REF + [EE], "ridge:3"), "Rg": (REF + [EG], "ridge:3"),
    "R2b": (R2B + [EB], "ridge:3"), "R2e": (R2B + [EE], "ridge:3"), "R2b5": (R2B + [EB], "ridge:5"), "Ob": (REF + [EB], "ordinal:2"), "Oe": (REF + [EE], "ordinal:2"),
    # top của tìm kiếm ngẫu nhiên (chọn ở seed 0-4)
    "K36": (BASE + ["title_tfidf", "char35*0.5", "char:char_wb:2-4:3", "emb:bge*0.05", "emb:e5base*0.03", "knn:10", "lsa:30*0.5", "te_auth", "cite", "rules:12*0.5", "te_vy"], "ridge:5"),
    "K19": (BASE + ["title_tfidf", "char:char_wb:2-4:3*0.5", "authors_hot*0.3", "emb:bge*0.05", "emb:e5base*0.03", "emb:specter*0.05", "emb:minilm*0.05", "id_nb:8*0.5", "te_vy", "year_oh"], "ridge:5"),
    "K38": (BASE + ["title_tfidf*0.5", "char35", "char:char_wb:2-4:3", "authors_hot*0.3", "emb:bge*0.05", "emb:e5base*0.05", "emb:specter*0.05", "te_auth", "id_nb:8*0.5", "cite", "te_vy", "year_oh"], "ridge:3"),
    "K46": (BASE + ["title_tfidf*0.5", "char35*0.5", "char:char_wb:2-4:3*0.5", "authors_hot*0.3", "emb:bge*0.08", "emb:specter*0.05", "lsa:30*0.5", "id_nb:8*0.5", "cite", "te_vy"], "ridge:3"),
    "K32": (BASE + ["title_tfidf*0.5", "authors_hot*0.3", "emb:bge*0.08", "emb:e5base*0.05", "lsa:30*0.5", "id_nb:8*0.5", "cite", "te_vy"], "ridge:5"),
    "K59": (BASE + ["title_tfidf*0.5", "char:char_wb:2-4:3*0.5", "emb:bge*0.08", "id_nb:8*0.5", "cite", "rules:12*0.5"], "ridge:3")}
V4 = ["Rb", "Rs", "Re", "Rg", "R2b", "R2e", "R2b5", "Ob", "Oe"]; K = ["K36", "K19", "K38", "K46", "K32", "K59"]
CANDS = {"v4 (9 mô hình)": V4, "K36 một mình": ["K36"], "6 công thức ngẫu nhiên": K, "6 ngẫu nhiên + Ob + Oe": K + ["Ob", "Oe"], "v4 + 6 ngẫu nhiên": V4 + K}
GRID = np.round(np.arange(0.25, 0.751, 0.025), 3)
heads = {h: L.make_head(h) for h in {v[1] for v in MEMBERS.values()}}
strat = tr.venue + "_" + tr.Label.astype(str); pct = lambda v: rankdata(v) / len(v)

def members_pred(a, b):
    cache = {}
    def get(s):
        if s not in cache: cache[s] = L.make_block(s).build(ctx, a, b)
        return cache[s]
    out = {}
    for n, (bl, h) in MEMBERS.items():
        Xa = sp.hstack([get(s)[0] for s in bl]).tocsr(); Xb = sp.hstack([get(s)[1] for s in bl]).tocsr()
        g, p1 = heads[h](Xa, y[a], Xb); out[n] = (pct(g), p1)     # hạng phần trăm trên chính tập b (nếu b là phần trộn thì thứ hạng vẫn nhất quán)
    return out
def combine(pred, names, idx):
    g = np.mean([pct(pred[m][0][idx]) for m in names], 0); p1 = np.mean([pred[m][1][idx] for m in names], 0); return g, p1
def curve(ids, yy, g, p1): return np.array([L.competition_score(ids, np.where(p1 >= t, 0.0, g * 10 + 1e-3), yy)[2] for t in GRID])

rows = []
for seed in range(100, 100 + NS):
    for fold, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, strat)):
        # vòng trong: dự đoán out-of-fold của từng thành viên
        inner = {m: [np.zeros(len(a)), np.zeros(len(a))] for m in MEMBERS}
        for ia, ib in StratifiedKFold(5, shuffle=True, random_state=500 + seed).split(a, strat.values[a]):
            pr = members_pred(a[ia], a[ib])
            for m in MEMBERS: inner[m][0][ib], inner[m][1][ib] = pr[m]
        m_in = np.where(tr.venue.values[a] != "iclp")[0]
        outer = members_pred(a, b); mo = np.where(tr.venue.values[b] != "iclp")[0]
        ids_in, y_in = tr.id.values[a][m_in], y[a][m_in]; ids_o, y_o = tr.id.values[b][mo], y[b][mo]
        for cname, names in CANDS.items():
            g_in, p_in = combine(inner, names, m_in); cin = curve(ids_in, y_in, g_in, p_in)
            sm = np.convolve(np.pad(cin, 1, mode="edge"), np.ones(3) / 3, mode="valid"); t_star = GRID[int(np.argmax(sm))]
            g_o, p_o = combine(outer, names, mo); c = curve(ids_o, y_o, g_o, p_o)
            rows.append(dict(cand=cname, seed=seed, fold=fold, t_star=t_star, nested=c[list(GRID).index(t_star)],
                             fixed050=c[list(GRID).index(0.5)], oracle=c.max()))
res = pd.DataFrame(rows); res.to_csv(f"{OUT}/final_candidate_v5_runs.csv", index=False)
ps = res.groupby(["cand", "seed"])[["nested", "fixed050", "oracle"]].mean()
lines = [f"=== CÔNG THỨC CUỐI ỨNG VIÊN: gộp + ngưỡng nested ({NS} seed x 5 fold) ===",
         "R = ridge:3 trên REF; O = ordinal logistic; R2 = ridge char 2-4 + word x0,5 + authors x0,3; thêm b = + embedding BGE x0,08; s = + embedding SPECTER x0,07",
         f"{'ứng viên':14s} {'nested (điểm chính)':>20s} {'d vs R':>16s} {'ngưỡng cố định 0,50':>20s} {'oracle':>8s} {'t* TB':>6s}"]
for c in CANDS:
    d = ps.loc[c]["nested"] - ps.loc["v4 (9 mô hình)"]["nested"]; se = d.std() / np.sqrt(len(d))
    lines.append(f"{c:14s} {res[res.cand==c].nested.mean():20.4f} {'—' if c=='R (nền)' else f'{d.mean():+.4f}±{se:.4f}'+('*' if abs(d.mean())>2*se else ''):>16s} "
                 f"{res[res.cand==c].fixed050.mean():20.4f} {res[res.cand==c].oracle.mean():8.4f} {res[res.cand==c].t_star.mean():6.3f}")
print("\n".join(lines)); open(f"{OUT}/final_candidate_v5_results.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
