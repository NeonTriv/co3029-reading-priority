"""
fetch_doi_meta.py - Tra thông tin công khai của các bài từ hai nguồn mở:
  (1) bài có DOI thật (bắt đầu bằng "10.")                          -> OpenAlex  (api.openalex.org, dữ liệu CC0)
  (2) bài có đường dẫn semanticscholar.org/paper/<mã 40 ký tự>      -> Semantic Scholar Graph API (api.semanticscholar.org)

Dữ liệu gửi ra ngoài: chỉ các mã công khai (DOI hoặc mã Semantic Scholar); không gửi nhãn, tiêu đề hay tác giả.
Lấy về: tóm tắt (abstract), số trích dẫn, số tài liệu tham khảo, chủ đề, năm xuất bản.
Chạy:    py fetch_doi_meta.py <thư_mục_dữ_liệu>
Kết quả: doi_meta_raw.jsonl (nhớ tạm, chạy lại sẽ tiếp tục) và doi_meta.csv (cột: id, split, source, found, abstract, cited_by_count, n_refs, topics, pub_year)
Trích dẫn trong báo cáo: Priem, Piwowar, Orr (2022) "OpenAlex: A fully-open index of scholarly works, authors, venues, institutions, and concepts", arXiv:2205.01833;
                        Kinney et al. (2023) "The Semantic Scholar Open Data Platform", arXiv:2301.10140.
"""
import sys, os, json, time, urllib.request, urllib.parse
import pandas as pd

d = sys.argv[1]
tr = pd.read_csv(os.path.join(d, "train_clean.csv"), dtype=str).assign(split="train")
te = pd.read_csv(os.path.join(d, "test_clean.csv"), dtype=str).assign(split="test")
df = pd.concat([tr, te], ignore_index=True)
import re
raw_doi = df.doi.fillna("").str.strip()
def make_key(x):
    if x.lower().startswith("10."): return "doi:" + x.lower()
    m = re.search(r"semanticscholar\.org/paper/(?:[^/]+/)?([0-9a-f]{40})", x)
    return ("s2:" + m.group(1)) if m else ""
df["key"] = raw_doi.map(make_key)
dois = sorted({k[4:] for k in df.key if k.startswith("doi:")}); s2ids = sorted({k[3:] for k in df.key if k.startswith("s2:")})
print(f"{len(df)} dòng; DOI thật: {len(dois)} mã khác nhau; Semantic Scholar: {len(s2ids)} mã; không tra được: {(df.key == '').sum()} dòng")

RAW = os.path.join(d, "doi_meta_raw.jsonl")
done = {}
if os.path.exists(RAW):
    for line in open(RAW, encoding="utf-8"):
        r = json.loads(line); done[r.get("key") or "doi:" + r["doi"]] = r
todo = [x for x in dois if "doi:" + x not in done]
todo_s2 = [x for x in s2ids if "s2:" + x not in done]
print(f"đã có {len(done)}, cần tra {len(todo)} DOI và {len(todo_s2)} mã Semantic Scholar")

SELECT = "doi,abstract_inverted_index,cited_by_count,referenced_works_count,topics,publication_year"
def get(url, tries=4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "course-assignment-metadata-fetch"}), timeout=60) as r:
                return json.load(r)
        except Exception as e:
            print("  lỗi:", repr(e)[:120], "- thử lại"); time.sleep(3 * (i + 1))
    return None

def abstract_from_inverted(inv):
    if not inv: return ""
    pos = sorted((p, w) for w, ps in inv.items() for p in ps)
    return " ".join(w for _, w in pos)

def parse(work):
    d_ = (work.get("doi") or "").replace("https://doi.org/", "").lower()
    return dict(key="doi:" + d_, doi=d_, found=True,
                abstract=abstract_from_inverted(work.get("abstract_inverted_index")),
                cited_by_count=work.get("cited_by_count"), n_refs=work.get("referenced_works_count"),
                topics="; ".join(t.get("display_name", "") for t in (work.get("topics") or [])[:5]), pub_year=work.get("publication_year"))

def save(rows):
    with open(RAW, "a", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")

odd = [x for x in todo if any(c in x for c in ",|&#%?+ ")]       # ký tự làm hỏng cú pháp filter -> tra từng cái
clean = [x for x in todo if x not in set(odd)]
for i in range(0, len(clean), 40):
    chunk = clean[i:i + 40]
    url = "https://api.openalex.org/works?per_page=50&select=" + SELECT + "&filter=doi:" + "|".join(urllib.parse.quote(x, safe="/:()-._;<>") for x in chunk)
    js = get(url); got = {}
    if js:
        for w in js.get("results", []):
            p = parse(w); got[p["doi"]] = p
    rows = [got.get(x, dict(found=False, abstract="", cited_by_count=None, n_refs=None, topics="", pub_year=None)) for x in chunk]
    for r, x in zip(rows, chunk): r["doi"] = x; r["key"] = "doi:" + x
    if js: save(rows)                                              # chỉ nhớ khi gọi thành công (lỗi mạng thì lần sau thử lại)
    print(f"  {min(i + 40, len(clean))}/{len(clean)} tìm thấy {sum(r['found'] for r in rows)}/{len(chunk)}"); time.sleep(0.3)
for x in odd:
    js = get("https://api.openalex.org/works/doi:" + urllib.parse.quote(x, safe="/:()-._;<>") + "?select=" + SELECT)
    r = parse(js) if js and js.get("doi") else dict(found=False, abstract="", cited_by_count=None, n_refs=None, topics="", pub_year=None)
    r["doi"] = x; r["key"] = "doi:" + x; save([r]); time.sleep(0.3)

# ---- Semantic Scholar: tra theo lô (tối đa 500 mã/lần) ----
def post_json(url, body, tries=6):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "User-Agent": "course-assignment-metadata-fetch"})
            with urllib.request.urlopen(req, timeout=90) as r: return json.load(r)
        except Exception as e:
            print("  lỗi:", repr(e)[:120], "- chờ rồi thử lại"); time.sleep(5 * (i + 1))
    return None
S2F = "abstract,citationCount,referenceCount,fieldsOfStudy,year"
for i in range(0, len(todo_s2), 100):
    chunk = todo_s2[i:i + 100]
    js = post_json("https://api.semanticscholar.org/graph/v1/paper/batch?fields=" + S2F, {"ids": chunk})
    if js is None or len(js) != len(chunk): print("  bỏ qua lô này (sẽ tra lại ở lần chạy sau)"); continue
    rows = []
    for x, w in zip(chunk, js):
        if w: rows.append(dict(key="s2:" + x, doi=x, found=True, abstract=w.get("abstract") or "", cited_by_count=w.get("citationCount"),
                               n_refs=w.get("referenceCount"), topics="; ".join(w.get("fieldsOfStudy") or []), pub_year=w.get("year")))
        else: rows.append(dict(key="s2:" + x, doi=x, found=False, abstract="", cited_by_count=None, n_refs=None, topics="", pub_year=None))
    save(rows); print(f"  S2 {min(i + 100, len(todo_s2))}/{len(todo_s2)} tìm thấy {sum(r['found'] for r in rows)}/{len(chunk)}"); time.sleep(2)

done = {}
for line in open(RAW, encoding="utf-8"):
    r = json.loads(line); done[r.get("key") or "doi:" + r["doi"]] = r
meta = pd.DataFrame([{**r, "key": k} for k, r in done.items()]).drop(columns=["doi"], errors="ignore").rename(columns={"key": "key_m"})   # key lấy từ khóa của từ điển (bản cũ không ghi trường key)
out = df[["id", "split", "key"]].merge(meta, left_on="key", right_on="key_m", how="left")
out["source"] = out.key.str.split(":").str[0].replace("", "none")
out["found"] = out.found.fillna(False).astype(bool)
out = out.drop(columns=["key", "key_m"])
out.to_csv(os.path.join(d, "doi_meta.csv"), index=False, encoding="utf-8")
out["has_abs"] = out.abstract.fillna("").str.len() > 50
print(f"xong: {out.found.sum()}/{len(out)} dòng có thông tin; có tóm tắt: {out.has_abs.sum()} dòng")
print(out.groupby(["split", "source"]).agg(dong=("id", "size"), tim_thay=("found", "sum"), co_tom_tat=("has_abs", "sum")))
