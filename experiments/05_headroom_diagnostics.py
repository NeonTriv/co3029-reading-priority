"""
05_headroom_diagnostics.py - Chẩn đoán "dư địa": lỗi đến từ CHỌN (loại nhãn 1) hay từ SẮP XẾP?

Cho mô hình baseline (Ridge alpha=3) ta thay từng nửa bằng "đáp án thật" (oracle) rồi xem điểm tăng bao nhiêu:
  A  chọn bằng mô hình  + xếp bằng mô hình   (baseline)
  B  chọn HOÀN HẢO      + xếp bằng mô hình
  C  chọn bằng mô hình  + xếp HOÀN HẢO
  D  chọn HOÀN HẢO      + xếp HOÀN HẢO       (trần)
Đo trên paper không thuộc iclp, 5 fold x 3 lần lặp, giống 03_baseline_cv.py.
Chạy: python 05_headroom_diagnostics.py <thư_mục_csv> <thư_mục_ghi>
"""
import os, sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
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

y_all = tr.Label.values
strat = tr.venue + "_" + tr.Label.astype(str)
T = 0.45
rows, auc_rows, rank_rows = [], [], []
for seed in (0, 1, 2):
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, strat):
        pre = make_pre(); Xa = pre.fit_transform(tr.iloc[a]); Xb = pre.transform(tr.iloc[b])
        gain, p1 = fit_predict("ridge", 3.0, Xa, y_all[a], Xb)
        vb = tr.iloc[b]; m = (vb.venue != "iclp").values
        ids, y = vb.id.values[m], vb.Label.values[m]; g, q = gain[m], p1[m]
        model_pri = g * 10 + 1e-3
        keep_model = q < T
        keep_true = y > 1
        perfect_pri = y.astype(float)                       # thứ tự hoàn hảo: nhãn cao đứng trước
        def sc(keep, pri):
            pr = np.where(keep, pri, 0.0)
            return score(ids, pr, y)
        A = sc(keep_model, model_pri); B = sc(keep_true, model_pri)
        C = sc(keep_model, perfect_pri); D = sc(keep_true, perfect_pri)
        rows.append(dict(A=A[2], B=B[2], C=C[2], D=D[2], A_Q=A[0], A_R=A[1], B_Q=B[0], C_R=C[1]))
        auc_rows.append(roc_auc_score((y == 1).astype(int), q))        # tách nhãn 1 khỏi nhãn >=2
        w = y > 1                                                      # trong nhóm đáng đọc: xếp có đúng không
        rank_rows.append(pd.Series(g[w]).rank().corr(pd.Series(y[w]).rank()))

d = pd.DataFrame(rows).mean()
p("=== DƯ ĐỊA: thay từng phần bằng đáp án thật (Ridge alpha=3, loại nếu p1>=0.45) ===")
p(f"A  chọn mô hình  + xếp mô hình   : {d.A:.4f}   (Q={d.A_Q:.3f}, R={d.A_R:.3f})")
p(f"B  chọn hoàn hảo + xếp mô hình   : {d.B:.4f}   (+{d.B-d.A:.4f} so với A)  <- nếu loại nhãn 1 hoàn hảo")
p(f"C  chọn mô hình  + xếp hoàn hảo  : {d.C:.4f}   (+{d.C-d.A:.4f} so với A)  <- nếu xếp thứ tự hoàn hảo")
p(f"D  chọn hoàn hảo + xếp hoàn hảo  : {d.D:.4f}   (trần)")
p("")
p(f"AUC tách nhãn 1 khỏi nhãn>=2 (0,5 = đoán mò, 1,0 = hoàn hảo): {np.mean(auc_rows):.3f} (std {np.std(auc_rows):.3f})")
p(f"Tương quan xếp hạng bên trong nhóm nhãn>=2 (Spearman): {np.nanmean(rank_rows):.3f}")
open(f"{OUT}/headroom_results.txt", "w", encoding="utf-8").write("\n".join(LOG) + "\n")
