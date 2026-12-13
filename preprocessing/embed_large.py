"""
embed_large.py - Embedding tiêu đề bằng các mô hình LỚN hơn (mạnh hơn bge-small nhưng cần nhiều bộ nhớ GPU/RAM hơn).
Cần Internet một lần để tải mô hình từ HuggingFace; dữ liệu được xử lý cục bộ, không gửi đi đâu.
Chạy:  py embed_large.py <thư_mục_dữ_liệu>
Kết quả: emb_bgelarge.npy, emb_e5large.npy, emb_gtelarge.npy, emb_qwen3.npy  (hàng = train rồi test). Mô hình nào lỗi (thiếu bộ nhớ, thiếu thư viện) thì bỏ qua và in cảnh báo.
Qwen3-Embedding cần transformers >= 4.51:  py -m pip install -U transformers sentence-transformers
Trích dẫn báo cáo: BGE (Xiao et al. 2023), E5 (Wang et al. 2022), GTE (Li et al. 2023), Qwen3 Embedding (Zhang et al. 2025).
"""
import sys, os, numpy as np, pandas as pd
from sentence_transformers import SentenceTransformer
d = sys.argv[1]
tr = pd.read_csv(os.path.join(d, "train_clean.csv"), dtype={"id": str}); te = pd.read_csv(os.path.join(d, "test_clean.csv"), dtype={"id": str})
titles = list(pd.concat([tr.title, te.title]).fillna(""))
MODELS = {"bgelarge": ("BAAI/bge-large-en-v1.5", ""), "e5large": ("intfloat/e5-large-v2", "query: "),
          "gtelarge": ("thenlper/gte-large", ""), "qwen3": ("Qwen/Qwen3-Embedding-0.6B", "")}
for name, (hf, prefix) in MODELS.items():
    out = os.path.join(d, f"emb_{name}.npy")
    if os.path.exists(out): print("bỏ qua (đã có)", out); continue
    try:
        E = SentenceTransformer(hf).encode([prefix + t for t in titles], batch_size=16, show_progress_bar=True, normalize_embeddings=True)
        np.save(out, E.astype(np.float32)); print(name, E.shape, "->", out)
    except Exception as e:
        print("CẢNH BÁO: bỏ qua", name, "-", repr(e)[:200])
