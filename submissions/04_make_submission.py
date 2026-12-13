"""
04_make_submission.py - Huấn luyện trên TOÀN BỘ train rồi dự đoán test, xuất file nộp Kaggle.

Cấu hình (chọn từ 03_baseline_cv.py): Ridge(alpha=3) trên đặc trưng TF-IDF title + venue + tác giả + số;
  priority = 10 * gain dự đoán, paper bị loại (priority 0) nếu p1 >= 0.45.
Chạy: python 04_make_submission.py <thư_mục_csv> <thư_mục_ghi> [alpha] [ngưỡng] [tên_file]
"""
import sys, importlib.util, numpy as np, pandas as pd

DATA = sys.argv[1]; OUT = sys.argv[2]
ALPHA = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0
THRESH = float(sys.argv[4]) if len(sys.argv) > 4 else 0.45
NAME = sys.argv[5] if len(sys.argv) > 5 else "submission_ridge_v1.csv"

# dùng lại đúng phần dựng đặc trưng của 03_baseline_cv.py (không chạy lại CV)
src = open(f"{OUT}/03_baseline_cv.py", encoding="utf-8").read().split("# 4. CROSS-VALIDATION")[0]
src = src.rsplit("# ----", 1)[0]
ns = {"__name__": "feat", "sys": sys}
sys.argv = ["x", DATA, OUT]
exec(compile(src, "03_features", "exec"), ns)
tr, te, make_pre, fit_predict = ns["tr"], ns["te"], ns["make_pre"], ns["fit_predict"]

pre = make_pre()
Xtr = pre.fit_transform(tr)          # học TF-IDF/one-hot trên toàn bộ train
Xte = pre.transform(te)
gain, p1 = fit_predict("ridge", ALPHA, Xtr, tr.Label.values, Xte)

pri = gain * 10 + 1e-3               # > 0 với mọi paper, thang [0, 10]
pri[p1 >= THRESH] = 0                # priority 0 = không đề xuất

sub = pd.DataFrame({"id": te.id.values, "priority": np.round(pri, 5)})
assert len(sub) == 596 and sub.id.is_unique and np.isfinite(sub.priority).all() and (sub.priority >= 0).all()
ref = pd.read_csv(f"{DATA}/Submission.csv", dtype={"id": str}) if len(sys.argv) > 6 else None
sub.to_csv(f"{OUT}/{NAME}", index=False)

print(f"Đã ghi {NAME}: {len(sub)} dòng | bị loại (priority 0): {(sub.priority == 0).sum()} "
      f"({(sub.priority == 0).mean():.1%}) | được đề xuất: {(sub.priority > 0).sum()}")
print("loại theo venue:", te.assign(drop=(sub.priority.values == 0)).groupby("venue").drop.mean().round(2).to_dict())
print("priority đề xuất: min %.2f | median %.2f | max %.2f" % (
    sub.priority[sub.priority > 0].min(), sub.priority[sub.priority > 0].median(), sub.priority.max()))
