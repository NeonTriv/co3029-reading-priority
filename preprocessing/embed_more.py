"""
embed_more.py - Tạo thêm embedding (mô hình lớn hơn / khác họ) và embedding "tiêu đề + tóm tắt".
CHẠY SAU khi fetch_doi_meta.py đã chạy xong (cần doi_meta.csv cho phần tóm tắt).
Cần Internet một lần để tải mô hình từ HuggingFace; dữ liệu được xử lý cục bộ, không gửi đi đâu.
Chạy:  py embed_more.py <thư_mục_dữ_liệu>
Kết quả (thư mục dữ liệu):
  emb_bgebase.npy, emb_mpnet.npy, emb_e5base.npy, emb_gtebase.npy   : embedding TIÊU ĐỀ của 4 mô hình khác
  emb_abs_bge.npy, emb_abs_specter.npy                              : embedding "tiêu đề + tóm tắt" (bài không có tóm tắt thì chỉ dùng tiêu đề)
Hàng = train rồi test (cùng thứ tự với embed_titles.py). Mô hình nào lỗi thì bỏ qua và in cảnh báo.
Trích dẫn báo cáo: SBERT (Reimers & Gurevych 2019), BGE (Xiao et al. 2023), E5 (Wang et al. 2022), GTE (Li et al. 2023), MPNet (Song et al. 2020), SPECTER (Cohan et al. 2020).
"""
import sys, os, numpy as np, pandas as pd
from sentence_transformers import SentenceTransformer
d = sys.argv[1]
tr = pd.read_csv(os.path.join(d, "train_clean.csv"), dtype={"id": str}); te = pd.read_csv(os.path.join(d, "test_clean.csv"), dtype={"id": str})
df = pd.concat([tr, te], ignore_index=True); titles = list(df.title.fillna(""))
TITLE_MODELS = {"bgebase": ("BAAI/bge-base-en-v1.5", ""), "mpnet": ("sentence-transformers/all-mpnet-base-v2", ""),
                "e5base": ("intfloat/e5-base-v2", "query: "), "gtebase": ("thenlper/gte-base", "")}
def run(name, hf, texts, out):
    if os.path.exists(out): print("bỏ qua (đã có)", out); return
    try:
        E = SentenceTransformer(hf).encode(texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True)
        np.save(out, E.astype(np.float32)); print(name, E.shape, "->", out)
    except Exception as e:
        print("CẢNH BÁO: bỏ qua", name, "-", repr(e)[:200])
for name, (hf, prefix) in TITLE_MODELS.items():
    run(name, hf, [prefix + t for t in titles], os.path.join(d, f"emb_{name}.npy"))
# tiêu đề + tóm tắt
meta_path = os.path.join(d, "doi_meta.csv")
if os.path.exists(meta_path):
    m = pd.read_csv(meta_path, dtype={"id": str}).drop_duplicates("id").set_index("id").reindex(df.id.values)
    ab = m.abstract.fillna("").values
    print(f"có tóm tắt: {(pd.Series(ab).str.len() > 50).sum()}/{len(ab)} dòng")
    run("abs_bge", "BAAI/bge-small-en-v1.5", [t + ". " + a if len(a) > 50 else t for t, a in zip(titles, ab)], os.path.join(d, "emb_abs_bge.npy"))
    run("abs_specter", "sentence-transformers/allenai-specter", [t + " [SEP] " + a if len(a) > 50 else t for t, a in zip(titles, ab)], os.path.join(d, "emb_abs_specter.npy"))
else:
    print("chưa có doi_meta.csv: bỏ qua phần tóm tắt")
