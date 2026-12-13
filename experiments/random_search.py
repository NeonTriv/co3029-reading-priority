"""
random_search.py - Ghép NGẪU NHIÊN các mảnh lego (và trọng số), sàng lọc rồi xác nhận trên seed MỚI.
Giai đoạn 1 (sàng lọc): N công thức ngẫu nhiên, 5 seed (0-4) x 5 fold.
Giai đoạn 2 (xác nhận): top K của giai đoạn 1 + REF chạy lại trên 8 seed MỚI (100-107): chia fold khác hẳn, nên không dính lựa chọn ở giai đoạn 1.
Cảnh báo thống kê: sàng nhiều công thức => người thắng ở giai đoạn 1 thường lạc quan ("lời nguyền người thắng"); chỉ số ở giai đoạn 2 là chỉ số đáng tin (nhưng vẫn cùng 2.494 paper).
Chạy: python3 -I random_search.py <thư_mục_csv> <thư_mục_ghi> [N] [K] [seed_ngẫu_nhiên]
"""
import sys, os, warnings, random; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, lego_lab as L
DATA, OUT = sys.argv[1], sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 60; K = int(sys.argv[4]) if len(sys.argv) > 4 else 8
rng = random.Random(int(sys.argv[5]) if len(sys.argv) > 5 else 7)
REF = ["title_tfidf", "venue", "numeric", "char35", "emb:bge*0.08"]
OPTIONS = {   # mảnh -> các trọng số có thể (0 = không dùng)
    "title_tfidf": [0.5, 1.0], "char35": [0, 0.5, 1.0], "char:char_wb:2-4:3": [0, 0.5, 1.0],
    "authors_hot": [0, 0, 0.3], "emb:bge": [0, 0.05, 0.08, 0.12], "emb:e5base": [0, 0, 0.03, 0.05], "emb:specter": [0, 0, 0.05, 0.07],
    "emb:minilm": [0, 0, 0.05], "knn:10": [0, 0, 1.0], "lsa:30": [0, 0, 0.5], "te_auth": [0, 0, 1.0], "id_nb:8": [0, 0, 0.5],
    "cite": [0, 0, 1.0], "rules:12": [0, 0, 0.5], "te_vy": [0, 0, 1.0], "year_oh": [0, 0, 1.0]}
def spec(name, w): return name if w == 1.0 else f"{name}*{w}"
def random_recipe():
    blocks = ["venue", "numeric"]
    for name, ws in OPTIONS.items():
        w = rng.choice(ws)
        if w > 0: blocks.append(spec(name, w))
    if not any(b.startswith(("title_tfidf", "char")) for b in blocks): blocks.append("title_tfidf")
    return blocks + [f"@ridge:{rng.choice([3, 3, 5])}"]
ctx = L.Context(*L.load_data(DATA)); LOG = f"{OUT}/lab_log.csv"
recipes = {"REF": REF + ["@ridge:3"]}
for i in range(N): recipes[f"rnd{i:03d}"] = random_recipe()
res = L.run_recipes(ctx, recipes, n_seeds=5, log_path=LOG)
tab = L.compare(res, "REF"); tab["score"] = (tab.d_s045 + tab.d_band) / 2
top = tab[tab.recipe != "REF"].sort_values("score", ascending=False).head(K).recipe.tolist()
lines = [f"=== TÌM KIẾM NGẪU NHIÊN: {N} công thức, giai đoạn 1 = 5 seed x 5 fold (seed 0-4); so với REF = {', '.join(REF)} ===",
         "d_score = trung bình của d_score@.45 và d_band", ""]
for _, r in tab[tab.recipe != "REF"].sort_values("score", ascending=False).head(15).iterrows():
    lines.append(f"{r.recipe}  d_score={r.score:+.4f}  d_s045={r.d_s045:+.4f}±{r.se_s045:.4f}  | " + ", ".join(recipes[r.recipe]))
lines += ["", f"phân bố d_score của {N} công thức: TB {tab[tab.recipe!='REF'].score.mean():+.4f}, trung vị {tab[tab.recipe!='REF'].score.median():+.4f}, tốt nhất {tab[tab.recipe!='REF'].score.max():+.4f}, kém nhất {tab[tab.recipe!='REF'].score.min():+.4f}", ""]
conf = {"REF": recipes["REF"], **{t: recipes[t] for t in top}}
res2 = L.run_recipes(ctx, conf, n_seeds=8, log_path=LOG, seed_start=100)
t2 = L.compare(res2, "REF")
lines.append(f"=== XÁC NHẬN trên seed MỚI (100-107, 8 seed x 5 fold) cho top {K} của giai đoạn 1 ===")
lines.append(L.format_compare(t2, "REF"))
lines.append("")
for t in top: lines.append(f"{t}: " + ", ".join(recipes[t]))
print("\n".join(lines)); open(f"{OUT}/random_search_results.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
