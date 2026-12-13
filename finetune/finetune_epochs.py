"""
finetune_epochs.py - Như finetune_cv.py nhưng huấn luyện 8 epoch và lưu dự đoán sau các epoch 2/3/5/8. Tinh chỉnh (fine-tune) một bộ mã hóa câu trên chính nhãn của bài, theo 5 fold, để lấy dự đoán out-of-fold (OOF) trung thực.

Với mỗi fold: huấn luyện trên 4/5 train, dự đoán 1/5 còn lại (OOF) và toàn bộ test. Dự đoán test = trung bình 5 mô hình.
Mô hình = bộ mã hóa + 2 đầu: hồi quy (nhãn-1)/4 (MSE) và xác suất nhãn 1 (BCE). Chia fold GIỐNG khung lego (seed 0: StratifiedKFold(5, shuffle, random_state=seed) theo venue+nhãn)
để sau này ghép với Ridge trên đúng các fold đó.
Nên có GPU (CPU vẫn chạy nhưng chậm). Mô hình tải từ HuggingFace; dữ liệu xử lý cục bộ.
Chạy:  py finetune_epochs.py <thư_mục_dữ_liệu> [mô_hình] [seed]
        mô hình mặc định BAAI/bge-small-en-v1.5 (nhanh). Thử thêm: BAAI/bge-base-en-v1.5 hoặc sentence-transformers/allenai-specter
Kết quả: ft_<tên>_s<seed>_oof.csv (id, g, p1 cho train) và ft_<tên>_s<seed>_test.csv (id, g, p1 cho test)
"""
import sys, os, time, numpy as np, pandas as pd, torch
from torch import nn
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from sklearn.model_selection import StratifiedKFold

d = sys.argv[1]; HF = sys.argv[2] if len(sys.argv) > 2 else "BAAI/bge-small-en-v1.5"; SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 0
EPOCHS, LR, BS, MAXLEN = 8, 3e-5, 16, 48
SAVE = (2, 3, 5, 8)   # lưu dự đoán sau các epoch này: 2 = non, 5 = cơ sở (v6), 8 = học vẹt
tr = pd.read_csv(os.path.join(d, "train_clean.csv"), dtype={"id": str}); te = pd.read_csv(os.path.join(d, "test_clean.csv"), dtype={"id": str})
y = tr.Label.values; strat = tr.venue + "_" + tr.Label.astype(str)
dev = "cuda" if torch.cuda.is_available() else "cpu"
try:
    torch.zeros(1, device=dev) @ torch.zeros(1, device=dev)
except Exception as e:
    print("GPU lỗi, dùng CPU:", repr(e)[:120]); dev = "cpu"
print("thiết bị:", dev, "| mô hình:", HF, "| seed:", SEED)
tok = AutoTokenizer.from_pretrained(HF)

class Net(nn.Module):
    def __init__(self):
        super().__init__(); self.enc = AutoModel.from_pretrained(HF); h = self.enc.config.hidden_size
        self.drop = nn.Dropout(0.1); self.reg = nn.Linear(h, 1); self.cls = nn.Linear(h, 1)
    def forward(self, ids, mask):
        o = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state; m = mask.unsqueeze(-1).float()
        z = self.drop((o * m).sum(1) / m.sum(1).clamp(min=1))
        return self.reg(z).squeeze(-1), self.cls(z).squeeze(-1)

def encode(texts):
    t = tok(list(texts), padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt"); return t["input_ids"], t["attention_mask"]

def predict(model, texts):
    model.eval(); g, p = [], []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            ids, mask = encode(texts[i:i + 64]); r, c = model(ids.to(dev), mask.to(dev)); g.append(r.cpu().numpy()); p.append(torch.sigmoid(c).cpu().numpy())
    return np.concatenate(g), np.concatenate(p)

O = {k: [np.zeros(len(tr)), np.zeros(len(tr)), np.zeros(len(te)), np.zeros(len(te))] for k in SAVE}
for fold, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(tr, strat)):
    torch.manual_seed(1000 * SEED + fold); np.random.seed(1000 * SEED + fold)
    model = Net().to(dev); opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * int(np.ceil(len(a) / BS)); sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    texts = tr.title.values; t0 = time.time()
    for ep in range(EPOCHS):
        model.train(); perm = np.random.permutation(a); tot = 0.0
        for i in range(0, len(perm), BS):
            ix = perm[i:i + BS]; ids, mask = encode(texts[ix]); r, c = model(ids.to(dev), mask.to(dev))
            yt = torch.tensor((y[ix] - 1) / 4.0, dtype=torch.float32, device=dev); y1 = torch.tensor((y[ix] == 1).astype(np.float32), device=dev)
            loss = nn.functional.mse_loss(r, yt) + 0.5 * nn.functional.binary_cross_entropy_with_logits(c, y1)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step(); tot += loss.item() * len(ix)
        print(f"fold {fold} epoch {ep + 1}/{EPOCHS} loss {tot / len(a):.4f} ({time.time() - t0:.0f}s)")
        if ep + 1 in SAVE:
            k = ep + 1; O[k][0][b], O[k][1][b] = predict(model, texts[b]); g, p = predict(model, te.title.values); O[k][2] += g / 5; O[k][3] += p / 5
    del model, opt; torch.cuda.empty_cache() if dev == "cuda" else None
name = HF.split("/")[-1]
for k, (og, op, tg, tp) in O.items():
    pd.DataFrame({"id": tr.id, "g": og, "p1": op}).to_csv(os.path.join(d, f"ft_{name}_s{SEED}_e{k}_oof.csv"), index=False)
    pd.DataFrame({"id": te.id, "g": tg, "p1": tp}).to_csv(os.path.join(d, f"ft_{name}_s{SEED}_e{k}_test.csv"), index=False)
print("xong")
