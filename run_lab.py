"""
run_lab.py - Chạy thí nghiệm ghép lego.

Ví dụ:
  # đổi một thứ so với nền (nền bỏ tác giả), thử từng mảnh và từng cặp
  python run_lab.py <thư_mục_csv> <thư_mục_ghi> --drop authors_hot --add char35,lsa:30,knn:10,te_auth --mode pairs

  # so các công thức tự đặt tên với một công thức tham chiếu tự chọn
  python run_lab.py <csv> <out> --ref "title_tfidf,venue,numeric,char35" \
      --recipe "char_2-4=title_tfidf,venue,numeric,char:char_wb:2-4:3" \
      --recipe "auth_nho=title_tfidf,venue,numeric,char35,authors_hot*0.2" \
      --recipe "alpha10=title_tfidf,venue,numeric,char35,@ridge:10"

Cú pháp mảnh:  tên | tên:tham_số | tên*trọng_số (ví dụ authors_hot*0.2) | @head (ví dụ @ridge:10, đặt mô hình riêng cho công thức)
Công thức tham chiếu REF mặc định = nền đầy đủ (title_tfidf, venue, authors_hot, numeric); đổi bằng --ref.
Kết quả mỗi lần chạy được nhớ trong lab_log.csv nên không phải chạy lại những công thức đã có.
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import warnings; warnings.filterwarnings("ignore")
import lego_lab as L

ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("out")
ap.add_argument("--ref", default="", help="công thức tham chiếu (danh sách mảnh, cách nhau bằng dấu phẩy)")
ap.add_argument("--drop", default="", help="bỏ các mảnh này khỏi nền, cách nhau bằng dấu phẩy")
ap.add_argument("--add", default="", help="các mảnh cần thử, cách nhau bằng dấu phẩy")
ap.add_argument("--mode", default="pairs", choices=["single", "pairs"])
ap.add_argument("--recipe", action="append", default=[], help="công thức tự chọn, dạng 'nhãn=mảnh1,mảnh2,...' hoặc chỉ 'mảnh1,mảnh2,...'")
ap.add_argument("--head", default="ridge:3"); ap.add_argument("--seeds", type=int, default=10)
ap.add_argument("--name", default="lab", help="tên dùng cho file kết quả")
a = ap.parse_args()

DEFAULT_REF = ["title_tfidf", "venue", "authors_hot", "numeric"]
REF = [x for x in a.ref.split(",") if x] or DEFAULT_REF
drop = [x for x in a.drop.split(",") if x]; adds = [x for x in a.add.split(",") if x]
base = [x for x in REF if x not in drop]

recipes = {"REF": REF}
base_label = "REF"
if adds or drop:
    base_label = "REF" if base == REF else "base_" + "_".join(f"no_{d}" for d in drop)
    if adds: recipes.update(L.build_recipes(base, adds, a.mode, base_label))
    else: recipes[base_label] = base
for i, r in enumerate(a.recipe):
    label, _, specs = r.partition("=") if "=" in r else (f"custom{i+1}", "", r)
    recipes[label] = [x for x in specs.split(",") if x]

ctx = L.Context(*L.load_data(a.data))
res = L.run_recipes(ctx, recipes, head=a.head, n_seeds=a.seeds, log_path=f"{a.out}/lab_log.csv")

text = [f"=== {a.name}: head={a.head}, {a.seeds} seed x 5 fold, chấm trên paper không thuộc iclp; so với REF ===",
        "REF = " + ", ".join(REF), ""]
text.append(L.format_compare(L.compare(res, "REF"), "REF"))
if adds and a.mode == "pairs" and len(adds) > 1:
    inter = L.interactions(res, base_label, adds)
    text += ["", f"=== TƯƠNG TÁC (nền = {base_label}; điểm = score@0,45) ===",
             "synergy = dXY - dX - dY : >0 cộng hưởng, <0 chồng lấn, ~0 cộng dồn độc lập", inter.round(4).to_string(index=False)]
print("\n".join(text))
open(f"{a.out}/{a.name}_results.txt", "w", encoding="utf-8").write("\n".join(text) + "\n")
