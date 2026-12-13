"""dirA.py - Hướng A: trọng số cổng loại và ngưỡng theo venue (nested trên 4 seed). Chạy: python experiments/dirA.py <thư_mục_csv_và_ft> <thư_mục_ghi>
Cần ft_*_s0..s2_oof.csv (finetune_cv.py) và ft_*_s3_e5_oof.csv (finetune_epochs.py). Ghi dirA_cache.npz (OOF của 6 công thức Ridge) để make_submission_v6c.py dùng."""
import sys, os, warnings, itertools; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
import lego_lab as L
DATA, OUT = sys.argv[1], sys.argv[2]   # <thư_mục_csv_và_ft> <thư_mục_ghi_cache>
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ctx = L.Context(*L.load_data(DATA)); tr = ctx.tr; y = ctx.y; n = len(tr)
src = open(os.path.join(REPO, "submissions", "make_submission_v5.py")).read(); s0 = src.index("MEMBERS = {"); e0 = src.index("heads = {h:")
ns = {"BASE": ["venue", "numeric"]}; exec(src[s0:e0], ns); MEMBERS = ns["MEMBERS"]
heads = {h: L.make_head(h) for h in {v[1] for v in MEMBERS.values()}}
strat = tr.venue + "_" + tr.Label.astype(str); pct = lambda v: rankdata(v) / len(v)
cache_f = os.path.join(OUT, "dirA_cache.npz")
if os.path.exists(cache_f): C = dict(np.load(cache_f))
else:
    C = {}
    for seed in range(4):
        G = np.zeros((len(MEMBERS), n)); P = np.zeros((len(MEMBERS), n)); fold_id = np.zeros(n, int)
        for fold, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, strat)):
            cache = {}
            def get(s_):
                if s_ not in cache: cache[s_] = L.make_block(s_).build(ctx, a, b)
                return cache[s_]
            for i, (nm, (bl, h)) in enumerate(MEMBERS.items()):
                Xa = sp.hstack([get(x)[0] for x in bl]).tocsr(); Xb = sp.hstack([get(x)[1] for x in bl]).tocsr()
                g, p1 = heads[h](Xa, y[a], Xb); G[i, b] = g; P[i, b] = p1
            fold_id[b] = fold
        C[f"G{seed}"] = G; C[f"P{seed}"] = P; C[f"F{seed}"] = fold_id; print("seed", seed, "done", flush=True)
    np.savez(cache_f, **C)
mo = np.where(tr.venue.values != "iclp")[0]; ids = tr.id.values[mo]; yy = y[mo]; ven = tr.venue.values[mo]
GRID = np.round(np.arange(0.25, 0.751, 0.025), 3); VEN = ["cav", "lics", "kr", "lpnmr"]
def sc(ix, g, p1, thr): 
    t = thr if np.isscalar(thr) else np.array([thr[v] for v in ven[ix]])
    return L.competition_score(ids[ix], np.where(p1[ix] >= t, 0.0, g[ix] * 10 + 1e-3), yy[ix])[2]
def best_global(ix, g, p1): 
    c = np.array([sc(ix, g, p1, t) for t in GRID]); sm = np.convolve(np.pad(c, 1, mode="edge"), np.ones(3) / 3, mode="valid"); return float(GRID[sm.argmax()])
def best_venue(ix, g, p1):
    thr = {v: best_global(ix, g, p1) for v in VEN}
    for _ in range(2):
        for v in VEN:
            cs = []
            for t in GRID:
                th = dict(thr); th[v] = t; cs.append(sc(ix, g, p1, th))
            cs = np.array(cs); sm = np.convolve(np.pad(cs, 1, mode="edge"), np.ones(3) / 3, mode="valid"); thr[v] = float(GRID[sm.argmax()])
    return thr
def ftoof(seed): return pd.read_csv(f"{DATA}/ft_bge-small-en-v1.5_s{seed}_oof.csv" if seed < 3 else f"{DATA}/ft_bge-small-en-v1.5_s3_e5_oof.csv", dtype={"id": str})
rows = []
for seed in range(4):
    G = C[f"G{seed}"][:, mo]; P = C[f"P{seed}"][:, mo]; Fd = C[f"F{seed}"][mo]; ft = ftoof(seed); fg = pct(ft.g.values[mo]); fp = ft.p1.values[mo]
    g0 = np.mean([pct(r) for r in G], 0); p0 = P.mean(0)
    cfgs = {"v5 (ridge6)": (0, 0, "g"), "v6 (wo.25,wg.25)": (0.25, 0.25, "g"), "wo.25,wg.5": (0.25, 0.5, "g"), "wo.25,wg.75": (0.25, 0.75, "g"), "wo.25,wg1": (0.25, 1.0, "g"),
            "wo.4,wg.4": (0.4, 0.4, "g"), "wo.15,wg.5": (0.15, 0.5, "g")}
    for name, (wo, wg, _) in cfgs.items():
        g = (1 - wo) * g0 + wo * fg; p1 = (1 - wg) * p0 + wg * fp
        for mode in ("global", "venue"):
            vals = []
            for f in range(5):
                te_ix = np.where(Fd == f)[0]; tr_ix = np.where(Fd != f)[0]
                thr = best_global(tr_ix, g, p1) if mode == "global" else best_venue(tr_ix, g, p1)
                vals.append(sc(te_ix, g, p1, thr))
            rows.append(dict(seed=seed, cfg=name, mode=mode, score=np.mean(vals)))
    print("seed", seed, "eval done", flush=True)
r = pd.DataFrame(rows); t = r.groupby(["cfg", "mode"]).score.mean().unstack().round(4)
base = r[(r.cfg == "v5 (ridge6)") & (r["mode"] == "global")].set_index("seed").score
r["d_vs_v5"] = r.apply(lambda x: x.score - base[x.seed], axis=1)
d = r.groupby(["cfg", "mode"]).d_vs_v5.agg(["mean", "std"]).round(4)
print(t); print(d)
print(r.pivot_table(index=["cfg", "mode"], columns="seed", values="d_vs_v5").round(4))
