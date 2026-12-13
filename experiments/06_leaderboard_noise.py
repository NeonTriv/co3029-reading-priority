"""
06_leaderboard_noise.py - Điểm trên một tập chỉ 298 paper nhiễu cỡ nào?

Ý tưởng: lấy dự đoán out-of-fold của baseline (Ridge alpha=3), rồi rút ngẫu nhiên nhiều tập con 298 paper
có cơ cấu venue giống một nửa test (cav 110, lics 93, kr 76, lpnmr 19) và chấm điểm từng tập theo công thức đề.
Đo: (1) điểm dao động bao nhiêu giữa các tập 298 paper; (2) hai cách làm khác nhau (có/không loại nhãn 1)
trên CÙNG tập 298 paper thì xếp đúng thứ tự bao nhiêu % số lần.
Chạy: python 06_leaderboard_noise.py <thư_mục_csv> <thư_mục_ghi>
"""
import os, sys, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold

DATA = sys.argv[1]; OUT = sys.argv[2]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "03_baseline_cv.py"), encoding="utf-8").read().split("# 4. CROSS-VALIDATION")[0].rsplit("# ----", 1)[0]
ns = {"__name__": "feat"}
sys.argv = ["x", DATA, OUT]
exec(compile(src, "03_features", "exec"), ns)
tr, make_pre, fit_predict, score = ns["tr"], ns["make_pre"], ns["fit_predict"], ns["competition_score"]

LOG = []
def p(s=""):
    print(s); LOG.append(str(s))

# --- dự đoán out-of-fold (mỗi paper được dự đoán bởi mô hình chưa từng thấy nó) ---
y_all = tr.Label.values
strat = tr.venue + "_" + tr.Label.astype(str)
gain = np.zeros(len(tr)); p1 = np.zeros(len(tr))
for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(tr, strat):
    pre = make_pre(); Xa = pre.fit_transform(tr.iloc[a]); Xb = pre.transform(tr.iloc[b])
    gain[b], p1[b] = fit_predict("ridge", 3.0, Xa, y_all[a], Xb)

pool = tr[tr.venue != "iclp"].copy()
pool["gain"] = gain[pool.index]; pool["p1"] = p1[pool.index]
MIX = {"cav": 110, "lics": 93, "kr": 76, "lpnmr": 19}                  # ~ một nửa test (298 paper)
by_venue = {v: pool.index[pool.venue == v].values for v in MIX}

rng = np.random.default_rng(0)
N = 3000
sA, sN, sR = [], [], []
for _ in range(N):
    idx = np.concatenate([rng.choice(by_venue[v], n, replace=False) for v, n in MIX.items()])
    d = pool.loc[idx]
    ids, y = d.id.values, d.Label.values
    pri = d.gain.values * 10 + 1e-3
    sN.append(score(ids, pri, y)[2])                                   # đề xuất tất cả, xếp theo mô hình
    sA.append(score(ids, np.where(d.p1.values < 0.45, pri, 0.0), y)[2])  # + loại nhãn 1 (baseline)
    sR.append(score(ids, rng.random(len(d)) + 1, y)[2])                # tất cả, thứ tự ngẫu nhiên

sA, sN, sR = map(np.array, (sA, sN, sR))
def line(name, s):
    return f"{name:46s} TB={s.mean():.4f}  std={s.std():.4f}  5%-95%=[{np.percentile(s,5):.3f}, {np.percentile(s,95):.3f}]"

p(f"=== ĐIỂM TRÊN CÁC TẬP 298 PAPER (rút {N} lần, cơ cấu venue giống test, không có iclp) ===")
p(line("Baseline Ridge + loại nhãn 1 (cấu hình A)", sA))
p(line("Ridge, đề xuất tất cả (không loại)", sN))
p(line("Đề xuất tất cả, thứ tự ngẫu nhiên", sR))
d = sA - sN
p("")
p("So sánh CÙNG một tập 298 paper: cấu hình A (có loại) so với không loại; chênh thật sự trung bình ~0,03")
p(f"  chênh trung bình={d.mean():.4f}  std của chênh={d.std():.4f}  A thắng ở {np.mean(d > 0):.1%} số lần")
d2 = sA - sR
p(f"So A với thứ tự ngẫu nhiên (chênh thật ~0,09): std của chênh={d2.std():.4f}  A thắng ở {np.mean(d2 > 0):.1%} số lần")
p("")
p("Một mô hình 'thật sự' có điểm kỳ vọng m sẽ thường cho điểm trong khoảng m ± 2*std trên một tập 298 paper.")
open(f"{OUT}/leaderboard_noise_results.txt", "w", encoding="utf-8").write("\n".join(LOG) + "\n")
