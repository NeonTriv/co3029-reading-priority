"""h9_rules_report.py - Liệt kê các luật kết hợp (tập 1-2 từ -> nhãn 1 / nhãn>=4) trên TOÀN BỘ train để dùng giải thích trong báo cáo.
Chỉ để mô tả (không đo hiệu năng). Chạy: python3 -I h9_rules_report.py <thư_mục_csv> <thư_mục_ghi>"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, lego_lab as L
tr, te = L.load_data(sys.argv[1]); y = tr.Label.values; MS = 20
cv, sup, c1, ch, g1, gh = L.mine_rules(tr.title.values, y, MS, K=0.0001)       # gần như không làm trơn: confidence thô
voc = np.array(cv.get_feature_names_out()); T = len(voc)
iu = np.triu_indices(T, 0); rows = []
for i, j in zip(*iu):
    if sup[i, j] >= MS: rows.append((" + ".join(sorted({voc[i], voc[j]})), int(sup[i, j]), c1[i, j], ch[i, j]))
out = [f"Tỉ lệ nền: nhãn 1 = {g1:.3f}, nhãn>=4 = {gh:.3f}; chỉ xét tập từ xuất hiện >= {MS} lần ({len(rows)} tập)", ""]
for title, key, base, rev in [("LUẬT -> NHÃN 1 (không đáng đọc), lift cao nhất", 2, g1, True), ("LUẬT -> NHÃN >= 4 (rất đáng đọc), lift cao nhất", 3, gh, True)]:
    out.append(title + f"   [lift = confidence / tỉ lệ nền]")
    for r in sorted(rows, key=lambda r: -r[key])[:15]:
        out.append(f"  {{{r[0]}}}  số bài={r[1]}  confidence={r[key]:.2f}  lift={r[key]/base:.2f}")
    out.append("")
print("\n".join(out)); open(f"{sys.argv[2]}/h9_rules_top.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
