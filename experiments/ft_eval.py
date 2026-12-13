"""ft_eval.py - So sánh fine-tune (các epoch 2/3/5/8) ghép vào 6 công thức Ridge của v5, ngưỡng cố định 0,5, trên fold của một seed. Cần ft_*_s<seed>_e<k>_oof.csv từ finetune/finetune_epochs.py (chạy với seed 3). Chạy: python experiments/ft_eval.py <thư_mục_csv_và_ft> 3"""
import sys, os, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
import lego_lab as L
DATA = sys.argv[1]; SEED = int(sys.argv[2])
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ctx = L.Context(*L.load_data(DATA)); tr = ctx.tr; y = ctx.y
src = open(os.path.join(REPO, "experiments", "final_candidate_v5.py")).read()
s = src.index("MEMBERS = {"); e = src.index("V4 = [")
ns = {}; exec("REF = ['title_tfidf','venue','numeric','char35']\nEB='emb:bge*0.08'; ES='emb:specter*0.07'; EE='emb:e5base*0.05'; EG='emb:bgebase*0.035'\nR2B=['title_tfidf*0.5','venue','numeric','char:char_wb:2-4:3','authors_hot*0.3']\nBASE=['venue','numeric']\n" + src[s:e], ns)
K = {k: v for k, v in ns["MEMBERS"].items() if k.startswith("K")}
FT = {e: pd.read_csv(f"{DATA}/ft_bge-small-en-v1.5_s{SEED}_e{e}_oof.csv", dtype={"id": str}) for e in (2,3,5,8)}
for e in FT: assert (FT[e].id.values == tr.id.values).all()
heads = {h: L.make_head(h) for h in {v[1] for v in K.values()}}
strat = tr.venue + "_" + tr.Label.astype(str); pct = lambda v: rankdata(v) / len(v)
GRID = np.round(np.arange(0.25, 0.751, 0.025), 3)
def sc(ids, yy, g, p1, t): return L.competition_score(ids, np.where(p1 >= t, 0.0, g * 10 + 1e-3), yy)[2]
res = []
for fold, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(tr, strat)):
    cache = {}
    def get(sp_):
        if sp_ not in cache: cache[sp_] = L.make_block(sp_).build(ctx, a, b)
        return cache[sp_]
    pr = {}
    for n, (bl, h) in K.items():
        Xa = sp.hstack([get(x)[0] for x in bl]).tocsr(); Xb = sp.hstack([get(x)[1] for x in bl]).tocsr()
        g, p1 = heads[h](Xa, y[a], Xb); pr[n] = (pct(g), p1)
    m = np.where(tr.venue.values[b] != "iclp")[0]; ids = tr.id.values[b][m]; yy = y[b][m]
    G = np.mean([pr[n][0] for n in K], 0); P = np.mean([pr[n][1] for n in K], 0)
    # ft: p1 = xác suất nhãn 1 (cao = nhãn 1); g cao = đáng đọc hơn
    variants = {"ridge6": (G, P)}
    for e in FT:
        fgb, fpb = pct(FT[e].g.values[b]), FT[e].p1.values[b]
        variants[f"e{e} alone"] = (fgb, fpb)
        for w in (0.25, 0.4):
            variants[f"e{e} +ridge6 w{w}"] = ((1-w)*G + w*fgb, (1-w)*P + w*fpb)
    for name, (g, p1) in variants.items():
        c = np.array([sc(ids, yy, g[m], p1[m], t) for t in GRID])
        res.append(dict(fold=fold, v=name, at50=c[list(GRID).index(0.5)], best=c.max(), tbest=GRID[c.argmax()]))
r = pd.DataFrame(res); print(r.groupby("v")[["at50","best","tbest"]].mean().round(4))
pv = r.pivot(index="fold", columns="v", values="at50"); print((pv.sub(pv["ridge6"], axis=0)).mean().round(4)); print((pv.sub(pv["ridge6"], axis=0)>0).sum().to_string())
