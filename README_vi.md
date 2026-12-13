# CO3029 – Xếp hạng ưu tiên đọc bài báo (Kaggle "Assignment Data Mining - 261")

Đặng Trí Vương. MSSV: 2353344. Môn CO3029 – Khai phá dữ liệu, HK261.
Kaggle team name: TheCommanderCat· 

> Bản tiếng Anh, có hướng dẫn tái lập một lệnh (`python reproduce.py`): xem [`README.md`](README.md). Các file đầu vào đóng băng (embedding, dữ liệu DOI, dự đoán fine-tune) nằm trong `artifacts/`.

Bài toán: xếp hạng 596 bài báo (`Test.csv`) theo mức ưu tiên đọc, học từ 2.494 bài có nhãn 1–5 (`train.csv`).
Điểm = trung bình điều hòa của Q (chất lượng thứ tự, trọng số vị trí 1/log2(r+1), gain (y−1)/4) và R (recall của y ≥ 2); priority 0 = loại.

## Kết quả

| Bài nộp | Nội dung | CV nested | Public | md5 file |
|---|---|---|---|---|
| v1 | Ridge + TF-IDF tiêu đề (baseline) | 0,5827 | 0,60602 | – | 
| v2 | gộp 3 mô hình | 0,6037 | 0,61913 | – | 
| v3 | v2 + embedding (BGE, SPECTER) | 0,6199 | 0,64313 | – |
| v4 | gộp 9 mô hình có embedding | 0,6235 | 0,64107 | `9f1a4407a13031856a2067c1b9af1fde` | 
| v5 | gộp 6 công thức Ridge tìm kiếm ngẫu nhiên | 0,6278 | 0,66056 | `9f38dc23d772ffa15180dfbc3f72c577` | 
| v6 | v5 + fine-tune BGE-small (4 seed, trọng số 0,25) | 0,6326* | **0,66759** | `4f7460cb40620bc32c37da771b74889c` | 

CV nested của v1–v5 đo trên các seed khác nhau (xem báo cáo); `*` = đo cùng 4 seed 0–3 với v5 là 0,6275. Điểm Public nhiễu khoảng ±0,02, nên không dùng để chọn giữa các bài gần nhau.
Ba bài chọn cho Private: **v6, v5, v4**. Mọi bài đã nộp nằm trong `submitted/`.

## Cấu trúc

```
lego_lab.py            thư viện: mảnh đặc trưng (@register), mô hình (head), chấm điểm, CV
run_lab.py             chạy nhanh một công thức/so sánh: python run_lab.py <thư_mục_csv> <thư_mục_ghi> --recipe "tên=mảnh1,mảnh2" ...
preprocessing/         làm sạch + embedding + dữ liệu ngoài (xem "Bước 1–3")
finetune/              fine-tune mô hình mã hóa câu (xem "Bước 4")
experiments/           mỗi script là bằng chứng cho một bảng/kết luận trong báo cáo
submissions/           sinh từng file nộp (make_submission_v2 … v6c)
results/               đầu ra đã lưu (txt/csv) của các thí nghiệm, để đối chiếu
submitted/             các CSV đã nộp lên Kaggle
data/                  đặt train.csv, Test.csv, Submission.csv ở đây (KHÔNG commit)
report/                báo cáo
```

## Đầu vào cần có

- `train.csv`, `Test.csv`, `Submission.csv` từ cuộc thi Kaggle, đặt trong `data/`. (Không đăng lại dữ liệu cuộc thi trong repo.)
- Mọi script nhận `<thư_mục_dữ_liệu>` là thư mục chứa các CSV và các file `emb_*.npy`, `doi_meta.csv` sinh ở các bước dưới. Có thể dùng chung một thư mục cho vào/ra.

## Môi trường

- Phần Ridge/CV/blend (trừ embedding và fine-tune): Python 3.13.18, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, scikit-learn 1.9.1, lightgbm 4.7.0 (xem `requirements.txt`). Chạy bằng `python3 -I script.py ...`.
- Embedding và fine-tune : torch, transformers, sentence-transformers. Phiên bản trên máy chạy embedding/fine-tune: torch 2.8.0, transformers 5.5.0, sentence-transformers 6.2.0, tokenizers 0.22.2, huggingface_hub 1.33.0, numpy 2.4.2, pandas 2.3.3, scipy 1.17.1, scikit-learn 1.8.0.
- Phần cứng và thời gian: Intel Core i5-12400F (6 nhân / 12 luồng), RAM 32 GB DDR4-3200, GPU NVIDIA RTX 5050, Windows. Tham khảo: fine-tune BGE-small trên CPU khoảng 35 phút mỗi seed (5 fold × 5 epoch).
- Seed: sàng 0–4; xác nhận 100–107; đánh giá cuối v5 = 100–104 (vòng trong `random_state = 500 + seed`); khoảng tìm ngưỡng v4 = 300–305; fine-tune seed 0–3. Mọi thứ khác cố định trong mã, nên kết quả lặp lại.

## Tái lập

Dùng `py` thay `python3` trên Windows. `D` = thư mục dữ liệu, `OUT` = thư mục ghi.

**Bước 1 – làm sạch**: `python3 preprocessing/01_clean_data.py D` → `train_clean.csv`, `test_clean.csv`, `cleaning_log.txt`.
(`Test.csv` gốc bị bọc RTF nên cần bước này; file gốc không bị sửa.)

**Bước 2 – embedding tiêu đề (đã dựng sẵn, đóng băng)**: `python3 preprocessing/embed_titles.py D` (SPECTER, MiniLM, BGE-small) rồi `python3 preprocessing/embed_more.py D` (E5-base, BGE-base, MPNet, GTE-base…). Ghi `emb_*.npy` (hàng = train rồi test).
`preprocessing/embed_large.py` (BGE/E5/GTE-large, Qwen3-Embedding) là hướng chưa dùng cho bài nộp nào.

**Bước 3 – dữ liệu ngoài theo DOI**: `python3 preprocessing/fetch_doi_meta.py D` → `doi_meta.csv` (OpenAlex + Semantic Scholar; số trích dẫn, tóm tắt). Cần mạng; chạy lại được nhờ `doi_meta_raw.jsonl`.

**Bước 4 – fine-tune (chỉ cho v6)**: `py finetune/finetune_cv.py D BAAI/bge-small-en-v1.5 <seed>` cho seed 0, 1, 2; `py finetune/finetune_epochs.py D BAAI/bge-small-en-v1.5 3` cho seed 3 (lưu dự đoán sau epoch 2/3/5/8).

**Bước 5 – tạo file nộp**:

```
python3 -I submissions/make_submission_v4.py D OUT     # submission_v4_embed9.csv
python3 -I submissions/make_submission_v5.py D OUT     # submission_v5_random6.csv
python3 -I submissions/make_submission_v6.py D OUT     # submission_v6_ft.csv (cần Bước 4)
```

v6 đối chứng/thử nghiệm: `make_submission_v6b.py D OUT <epoch>` (epoch 5 hoặc 8; seed 3) và `make_submission_v6c.py D OUT <w_thứ_tự> <w_cổng> <global|venue> <tên>` (cần chạy `experiments/dirA.py D OUT` trước với cùng `OUT`).

**Bước 6 – kiểm tra kết quả**: so `md5sum` với bảng trên. Các file v4, v5, v6 và `submission_v6_venue.csv` đã được sinh lại từ repo này và khớp md5 từng byte trên máy Windows gốc. Trên Linux, tập bài bị loại giống hệt, chỉ vài bài kề nhau đổi chỗ do sai số dấu phẩy động (xem bảng trong `README.md`).

## Quy trình đánh giá (validation)

- CV 5 fold × nhiều seed, phân tầng theo (venue, nhãn); chỉ chấm trên bài **không thuộc `iclp`** (test không có `iclp`).
- So sánh theo cặp trên cùng fold; coi là khác khi |chênh| > 2 sai số chuẩn theo seed.
- Mọi bước học từ dữ liệu chỉ dùng dòng train của fold. Ngưỡng loại bài chọn bằng nested CV (CV 5 fold bên trong train, làm mượt 3 ô, lưới 0,25–0,75).
- Điểm: `lego_lab.competition_score(ids, priority, y)` trả (Q, R, score). Tự chấm lại bất kỳ dự đoán out-of-fold nào:

```python
import lego_lab as L
q, r, score = L.competition_score(ids, priority, y)   # priority 0 = loại; ngoài 0 thì số nhỏ hơn = đọc trước; hòa → theo id dạng chuỗi
```

- Chạy lại một thí nghiệm bất kỳ trong `experiments/`: `python3 -I experiments/<script>.py D OUT` (xem docstring đầu mỗi file). Kết quả đã lưu của mọi thí nghiệm (kể cả H11–H20 chạy qua `run_lab.py`) nằm trong `results/` và `results/lab_log.csv`.

### Tái lập đến đâu

| Mức | Gồm |
|---|---|
| Tái lập đầy đủ (khớp md5) | v4, v5, v6, v6 theo venue |
| Chạy lại từng bước bằng script | EDA, baseline, dư địa, nhiễu bảng, H1–H5, H8, H3, H9, H10, tìm kiếm ngẫu nhiên, ứng viên v3–v5, hướng A, ngưỡng v4, so sánh epoch |
| Chỉ có kết quả đã lưu (chạy qua `run_lab.py`, lệnh chưa lưu thành script) | H7 (LightGBM), H11, H12–H15, H16–H20 |

## Công khai dữ liệu và mô hình ngoài

- Mô hình dựng sẵn: SPECTER (`allenai-specter`), `sentence-transformers/all-MiniLM-L6-v2`, `BAAI/bge-small-en-v1.5` (cũng dùng để fine-tune), `intfloat/e5-base`, v.v. (xem báo cáo, phần phụ lục, để có trích dẫn).
- Dữ liệu ngoài công khai: OpenAlex và Semantic Scholar theo DOI (số trích dẫn, số tham khảo) dùng trong đặc trưng `cite`.
- Dùng tiêu đề test không có nhãn (không giám sát): LSA, kNN, KMeans và mã hóa embedding; `StandardScaler` của embedding chỉ fit trên train.
- Đặc trưng `id_nb` dùng thứ tự `id` trong cùng venue-năm (nhãn của bài kề nhau, chỉ lấy từ train).
- Không dùng nhãn test, không gán nhãn tay, không suy ra nhãn ẩn từ điểm Public.
