"""
01_clean_data.py  -  Làm sạch dữ liệu (data cleaning) cho Assignment Data Mining 261.

Đầu vào : train.csv, Test.csv, Submission.csv (file mẫu nộp bài)
Đầu ra  : train_clean.csv, test_clean.csv, cleaning_log.txt

Chạy    : python 01_clean_data.py [thư_mục_dữ_liệu]   (mặc định: thư mục hiện tại)
"""
import csv, html, io, os, re, sys, collections
if len(sys.argv) > 1:
    os.chdir(sys.argv[1])     # thư mục chứa train.csv, Test.csv, Submission.csv; file sạch ghi vào cùng thư mục

LOG = []
def log(msg=""):
    print(msg); LOG.append(msg)

# ---------------------------------------------------------------------------
# BƯỚC 1. Gỡ lớp vỏ RTF khỏi Test.csv
# Lý do: Test.csv bị lưu qua trình soạn thảo văn bản (RTF), nên chứa ~7 dòng mã
# điều khiển ở đầu, dấu '\' cuối mỗi dòng, dấu '}' cuối file và tên có dấu bị
# mã hóa kiểu \'e9 hoặc \uc0\u322. Nếu đọc thẳng bằng pandas sẽ lỗi hoặc sai cột.
# ---------------------------------------------------------------------------
def strip_rtf(raw: str) -> str:
    if not raw.lstrip().startswith('{\\rtf'):
        return raw                                   # file đã là CSV thuần
    lines = raw.split('\n')
    # tìm dòng header thật: "\f0\fs24 \cf0 id,title,venue,..."
    hi = next(i for i, l in enumerate(lines) if 'id,title,venue' in l)
    lines[hi] = lines[hi][lines[hi].index('id,title,venue'):]
    body = []
    for l in lines[hi:]:
        l = l.rstrip('\r')
        if l.endswith('\\'):                         # dấu xuống dòng của RTF
            l = l[:-1]
        body.append(l)
    text = '\n'.join(body).rstrip()
    if text.endswith('}'):                           # ngoặc đóng của khối RTF
        text = text[:-1]
    # ký tự có dấu: \'e9 (mã cp1252, vì file khai báo ansicpg1252)
    text = re.sub(r"\\'([0-9a-fA-F]{2})",
                  lambda m: bytes.fromhex(m.group(1)).decode('cp1252', 'replace'), text)
    # ký tự unicode: \uc0\u322  ->  ł  (dấu cách sau mã là dấu kết thúc lệnh)
    text = re.sub(r'\\uc\d+ ?', '', text)
    text = re.sub(r'\\u(-?\d+) ?',
                  lambda m: chr(int(m.group(1)) % 65536), text)
    text = re.sub(r'\\([\\{}])', r'\1', text)        # \\ \{ \} -> \ { }
    return text + '\n'

# ---------------------------------------------------------------------------
# BƯỚC 2. Chuẩn hóa chữ (áp dụng GIỐNG HỆT cho train và test)
# Lý do: nếu train và test được làm sạch khác nhau thì từ "Parikh's" ở train và
# "Parikh&apos;s" ở test bị coi là hai từ khác nhau, mô hình học được ở train
# không dùng được ở test.
# ---------------------------------------------------------------------------
def norm_text(s: str) -> str:
    s = html.unescape(s)                             # &apos; &quot; &amp; &uuml;
    s = re.sub(r'\s+', ' ', s).strip()               # gộp khoảng trắng thừa
    return s

def read_rows(text):
    return list(csv.DictReader(io.StringIO(text)))

def clean_rows(rows, name):
    out, changed = [], collections.Counter()
    for r in rows:
        n = {}
        for k, v in r.items():
            v = '' if v is None else v
            nv = norm_text(v) if k in ('title', 'authors', 'venue') else v.strip()
            if nv != v: changed[k] += 1
            n[k] = nv
        n['venue'] = n['venue'].lower()
        out.append(n)
    log(f"[{name}] text cells modified per column: {dict(changed)}")
    return out

def write_csv(path, rows, fields):
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)

# ---------------------------------------------------------------------------
# Chạy
# ---------------------------------------------------------------------------
train_raw = open('train.csv', encoding='utf-8').read()
test_raw  = open('Test.csv',  encoding='utf-8').read()
was_rtf = test_raw.lstrip().startswith('{\\rtf')
log(f"Test.csv wrapped in RTF? {was_rtf}")

train = clean_rows(read_rows(train_raw), 'train')
test  = clean_rows(read_rows(strip_rtf(test_raw)), 'test')

# ---------------------------------------------------------------------------
# BƯỚC 3. Kiểm tra chất lượng (sanity check)
# Lý do: chứng minh trong report rằng dữ liệu sau làm sạch đủ và khớp đề bài.
# ---------------------------------------------------------------------------
sub_ids = [r['id'] for r in csv.DictReader(open('Submission.csv', encoding='utf-8'))]
tr_ids, te_ids = [r['id'] for r in train], [r['id'] for r in test]
log("")
log(f"Rows train: {len(train)} (expected 2494) | test: {len(test)} (expected 596) | sample submission: {len(sub_ids)}")
log(f"Duplicated ids in train: {len(tr_ids)-len(set(tr_ids))} | in test: {len(te_ids)-len(set(te_ids))}")
log(f"Test ids == sample submission ids? {set(te_ids) == set(sub_ids)}")
log(f"Ids present in both train and test: {len(set(tr_ids) & set(te_ids))}")
bad_cols = [r['id'] for r in test if None in r or len(r) != 6]
log(f"Test rows with misaligned columns: {len(bad_cols)}")
for name, rows in (('train', train), ('test', test)):
    log(f"[{name}] missing authors: {sum(1 for r in rows if not r['authors'])} "
        f"| missing doi: {sum(1 for r in rows if not r['doi'])} "
        f"| missing year: {sum(1 for r in rows if not r['year'])}")
    log(f"[{name}] venue: {dict(collections.Counter(r['venue'] for r in rows))}")
    yrs = [int(r['year']) for r in rows if r['year'].isdigit()]
    log(f"[{name}] year min/max: {min(yrs)}/{max(yrs)}")
log(f"[train] labels: {dict(sorted(collections.Counter(r['Label'] for r in train).items()))}")
tt = {r['title'].lower() for r in train}
log(f"Test titles identical to a train title: {sum(1 for r in test if r['title'].lower() in tt)}")
BS = chr(92)
ent = re.compile(r'&[a-z#0-9]+;')
leftover = sum(1 for r in test for k in ('title', 'authors') if BS in r[k] or ent.search(r[k]))
log("Remaining RTF codes or HTML entities in test: " + str(leftover))

write_csv('train_clean.csv', train, ['id','title','venue','year','authors','doi','Label'])
write_csv('test_clean.csv',  test,  ['id','title','venue','year','authors','doi'])
open('cleaning_log.txt', 'w', encoding='utf-8').write('\n'.join(LOG) + '\n')
log("\nWrote: train_clean.csv, test_clean.csv, cleaning_log.txt")
