"""
02_eda.py - Phân tích khám phá dữ liệu (EDA) cho Assignment Data Mining 261.
Đầu vào : train_clean.csv, test_clean.csv   (từ 01_clean_data.py)
Đầu ra  : eda_report.txt (số liệu), eda_*.png (biểu đồ cho report)
Chạy    : python 02_eda.py
"""
import re, collections, math
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = []
def p(s=""):
    print(s); OUT.append(str(s))

tr = pd.read_csv("train_clean.csv", dtype={"id": str}).fillna({"authors": ""})
te = pd.read_csv("test_clean.csv",  dtype={"id": str}).fillna({"authors": ""})
tr["worth"] = (tr.Label >= 2).astype(int)          # "đáng đọc" theo đề: nhãn >= 2
tr["gain"]  = (tr.Label - 1) / 4                   # gain theo công thức đề

# ---- 1. Phân bố nhãn --------------------------------------------------------
p("=== 1. PHÂN BỐ NHÃN ===")
vc = tr.Label.value_counts().sort_index()
for k, v in vc.items(): p(f"nhãn {k}: {v:5d} ({v/len(tr):.1%})")
p(f"đáng đọc (nhãn>=2): {tr.worth.mean():.1%} | gain trung bình: {tr.gain.mean():.3f}")

# ---- 2. Theo venue ----------------------------------------------------------
p("\n=== 2. THEO VENUE ===")
g = tr.groupby("venue").agg(n=("Label", "size"), nhan_TB=("Label", "mean"),
                            pct_nhan1=("Label", lambda s: (s == 1).mean()),
                            pct_nhan45=("Label", lambda s: (s >= 4).mean()))
p(g.round(3).to_string())
p("phân bố nhãn (số lượng) theo venue:")
p(pd.crosstab(tr.venue, tr.Label).to_string())
p("\nvenue trong test:")
p(te.venue.value_counts().to_string())

# ---- 3. Theo năm ------------------------------------------------------------
p("\n=== 3. THEO NĂM ===")
gy = tr.groupby("year").agg(n=("Label", "size"), nhan_TB=("Label", "mean"),
                            pct_nhan1=("Label", lambda s: (s == 1).mean()))
p(gy.round(3).to_string())
p("năm trong test: " + str(te.year.value_counts().sort_index().to_dict()))

# ---- 4. Tác giả -------------------------------------------------------------
def n_auth(s): return 0 if not s else len(s.split(", "))
tr["n_auth"] = tr.authors.map(n_auth); te["n_auth"] = te.authors.map(n_auth)
p("\n=== 4. TÁC GIẢ ===")
tr["auth_grp"] = pd.cut(tr.n_auth, [-1, 0, 1, 3, 6, 999], labels=["0 (thiếu)", "1", "2-3", "4-6", ">=7"])
p(tr.groupby("auth_grp", observed=True).agg(n=("Label", "size"), nhan_TB=("Label", "mean"),
                                           pct_nhan1=("Label", lambda s: (s == 1).mean())).round(3).to_string())
# tác giả lặp lại
rows = [(a, l) for s, l in zip(tr.authors, tr.Label) if s for a in s.split(", ")]
ad = pd.DataFrame(rows, columns=["author", "Label"])
ag = ad.groupby("author").agg(n=("Label", "size"), nhan_TB=("Label", "mean"))
p(f"số tác giả khác nhau trong train: {len(ag)} | xuất hiện >=3 lần: {(ag.n>=3).sum()} | >=5 lần: {(ag.n>=5).sum()}")
p("tác giả (>=5 bài) có nhãn TB cao nhất:")
p(ag[ag.n >= 5].sort_values("nhan_TB", ascending=False).head(8).round(2).to_string())
p("tác giả (>=5 bài) có nhãn TB thấp nhất:")
p(ag[ag.n >= 5].sort_values("nhan_TB").head(8).round(2).to_string())
seen = set(ag.index)
te_auth = [a for s in te.authors if s for a in s.split(", ")]
p(f"tác giả test đã từng thấy ở train: {np.mean([a in seen for a in te_auth]):.1%} "
  f"({sum(a in seen for a in te_auth)}/{len(te_auth)} lượt)")
te["has_seen_auth"] = te.authors.map(lambda s: any(a in seen for a in s.split(", ")) if s else False)
p(f"số paper test có ít nhất 1 tác giả quen: {te.has_seen_auth.mean():.1%}")

# ---- 5. Độ dài title --------------------------------------------------------
p("\n=== 5. ĐỘ DÀI TITLE (số từ) ===")
tr["tlen"] = tr.title.str.split().str.len(); te["tlen"] = te.title.str.split().str.len()
tr["tlen_grp"] = pd.cut(tr.tlen, [0, 4, 7, 10, 14, 100])
p(tr.groupby("tlen_grp", observed=True).agg(n=("Label", "size"), nhan_TB=("Label", "mean"),
                                           pct_nhan1=("Label", lambda s: (s == 1).mean())).round(3).to_string())
p(f"tương quan Spearman(độ dài title, nhãn): {tr.tlen.rank().corr(tr.Label.rank()):.3f}")

# ---- 6. Dấu hiệu 'không phải bài báo thường' --------------------------------
p("\n=== 6. DẤU HIỆU TRONG TITLE (bài đặc biệt) ===")
pats = {"proceedings": r"proceedings", "invited": r"invited", "short paper": r"short paper",
        "tutorial": r"tutorial", "preface/editorial": r"preface|editorial|foreword",
        "erratum/correction": r"erratum|correction", "(demo/tool)": r"\bdemo\b|tool paper|system description",
        "workshop/competition": r"workshop|competition|challenge"}
for name, rx in pats.items():
    m = tr.title.str.contains(rx, case=False, regex=True)
    if m.sum():
        p(f"{name:22s} n={m.sum():4d} nhãn TB={tr.Label[m].mean():.2f} %nhãn1={(tr.Label[m]==1).mean():.0%}"
          f" | trong test: {te.title.str.contains(rx, case=False, regex=True).sum()}")

# ---- 7. Từ trong title ------------------------------------------------------
p("\n=== 7. TỪ TRONG TITLE LIÊN QUAN ĐẾN NHÃN ===")
STOP = set("a an the of for and in on with to by from via using as at is are be into over under towards toward "
           "their its it this that or not can how what we our about between through".split())
def toks(t): return [w for w in re.findall(r"[a-z][a-z0-9\-']+", t.lower()) if w not in STOP and len(w) > 2]
cnt, sumlab, sumhi = collections.Counter(), collections.Counter(), collections.Counter()
for t, l in zip(tr.title, tr.Label):
    for w in set(toks(t)):
        cnt[w] += 1; sumlab[w] += l; sumhi[w] += (l >= 4)
wd = pd.DataFrame({"n": cnt, "nhan_TB": {w: sumlab[w] / cnt[w] for w in cnt},
                   "pct_nhan45": {w: sumhi[w] / cnt[w] for w in cnt}})
wd = wd[wd.n >= 15]
p(f"số từ xuất hiện >=15 lần: {len(wd)}  (nhãn TB toàn tập = {tr.Label.mean():.2f})")
p("từ đi cùng nhãn CAO:");  p(wd.sort_values("nhan_TB", ascending=False).head(15).round(2).to_string())
p("từ đi cùng nhãn THẤP:"); p(wd.sort_values("nhan_TB").head(15).round(2).to_string())

# ---- 8. DOI --------------------------------------------------------------
p("\n=== 8. DẠNG DOI ===")
tr["doi_type"] = np.where(tr.doi.str.contains("semanticscholar"), "semanticscholar", "doi thật")
te["doi_type"] = np.where(te.doi.str.contains("semanticscholar"), "semanticscholar", "doi thật")
p(tr.groupby("doi_type").agg(n=("Label", "size"), nhan_TB=("Label", "mean")).round(3).to_string())
p(pd.crosstab(tr.venue, tr.doi_type).to_string())

# ---- 9. Mốc so sánh: cách làm ngây thơ ---------------------------------------
p("\n=== 9. MỐC SO SÁNH (đo bằng công thức của đề trên train) ===")
def score(y_sorted_labels, total_worth):
    y = np.asarray(y_sorted_labels); m = len(y)
    if m == 0: return 0, 0, 0
    w = 1 / np.log2(np.arange(1, m + 1) + 1); g = (y - 1) / 4
    Q = (w * g).sum() / w.sum(); R = (y > 1).sum() / total_worth
    return Q, R, (0 if Q * R == 0 else 2 * Q * R / (Q + R))
rng = np.random.default_rng(0); tw = (tr.Label > 1).sum()
res = [score(rng.permutation(tr.Label.values), tw)[2] for _ in range(200)]
Q, R, S = score(rng.permutation(tr.Label.values), tw)
p(f"Đề xuất TẤT CẢ theo thứ tự ngẫu nhiên: Q≈{Q:.3f} R=1.000 điểm≈{np.mean(res):.3f}")
Q, R, S = score(np.sort(tr.Label.values)[::-1], tw)
p(f"Đề xuất TẤT CẢ theo thứ tự hoàn hảo      : Q={Q:.3f} R={R:.3f} điểm={S:.3f}")
bl = tr.groupby("venue").Label.transform("mean").values
o = np.argsort(-bl, kind="stable"); Q, R, S = score(tr.Label.values[o], tw)
p(f"Xếp theo nhãn trung bình của venue      : Q={Q:.3f} R={R:.3f} điểm={S:.3f}")
p("(thứ tự hoàn hảo cho ta biết trần của việc 'đề xuất tất cả'; muốn vượt phải biết loại bớt nhãn 1)")
sub = tr.Label.values[np.argsort(-tr.Label.values, kind="stable")]
best = max(((score(sub[:m], tw)[2], m) for m in range(1, len(sub) + 1)))
p(f"Trần lý thuyết (chỉ đề xuất đúng nhãn>=2, thứ tự hoàn hảo): điểm={best[0]:.3f}")

# ---- Biểu đồ ------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
vc.plot.bar(ax=ax[0], color="#4c72b0"); ax[0].set_title("Phân bố nhãn (train)"); ax[0].set_xlabel("Nhãn"); ax[0].set_ylabel("Số paper")
pd.crosstab(tr.venue, tr.Label, normalize="index").plot.bar(stacked=True, ax=ax[1], colormap="viridis")
ax[1].set_title("Tỉ lệ nhãn theo venue"); ax[1].set_xlabel("Venue"); ax[1].legend(title="Nhãn", fontsize=7)
pd.crosstab(tr.year, tr.Label, normalize="index").plot.bar(stacked=True, ax=ax[2], colormap="viridis", legend=False)
ax[2].set_title("Tỉ lệ nhãn theo năm"); ax[2].set_xlabel("Năm")
plt.tight_layout(); plt.savefig("eda_labels.png", dpi=130); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].bar(tr.venue.value_counts().index, tr.venue.value_counts().values, label="train", alpha=.8)
v2 = te.venue.value_counts().reindex(tr.venue.value_counts().index).fillna(0)
ax[0].bar(v2.index, v2.values, label="test", alpha=.8, width=.5); ax[0].legend(); ax[0].set_title("Venue: train vs test")
ax[1].hist([tr.tlen, te.tlen], bins=15, label=["train", "test"]); ax[1].legend(); ax[1].set_title("Độ dài title (số từ)")
plt.tight_layout(); plt.savefig("eda_train_vs_test.png", dpi=130); plt.close()

open("eda_report.txt", "w", encoding="utf-8").write("\n".join(OUT) + "\n")
p("\nĐã ghi: eda_report.txt, eda_labels.png, eda_train_vs_test.png")
