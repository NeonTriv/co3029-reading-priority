"""
embed_titles.py - Tạo embedding cho title (train rồi test) để dùng làm mảnh lego `emb:<tên>`.

Cần Internet một lần để tải mô hình từ HuggingFace; dữ liệu được xử lý cục bộ, không gửi đi đâu.
Cài:     pip install sentence-transformers
Chạy:    python embed_titles.py <thư_mục_dữ_liệu>
Kết quả: emb_specter.npy, emb_minilm.npy, emb_bge.npy trong cùng thư mục (mỗi file: số_dòng x số_chiều, hàng = train rồi test).
Lưu ý: dùng mô hình dựng sẵn (bên ngoài) – đã khai báo trong README.
"""
import sys, os, numpy as np, pandas as pd
from sentence_transformers import SentenceTransformer
d = sys.argv[1]
tr = pd.read_csv(os.path.join(d, "train_clean.csv"), dtype={"id": str}); te = pd.read_csv(os.path.join(d, "test_clean.csv"), dtype={"id": str})
titles = list(tr.title.fillna("")) + list(te.title.fillna(""))
MODELS = {"specter": "sentence-transformers/allenai-specter",      # huấn luyện trên liên kết trích dẫn giữa bài báo khoa học
          "minilm": "sentence-transformers/all-MiniLM-L6-v2",        # nhỏ, nhanh, đa dụng
          "bge": "BAAI/bge-small-en-v1.5"}                           # đa dụng, mạnh hơn minilm một chút
for name, hf in MODELS.items():
    out = os.path.join(d, f"emb_{name}.npy")
    if os.path.exists(out): print("bỏ qua (đã có)", out); continue
    m = SentenceTransformer(hf)
    E = m.encode(titles, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    np.save(out, E.astype(np.float32)); print(name, E.shape, "->", out)
