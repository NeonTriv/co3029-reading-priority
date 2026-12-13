"""
1. BLOCK (đặc trưng): biến dữ liệu thô thành các cột số. Đăng ký bằng @register("tên").
   Gọi bằng chuỗi "tên" hoặc "tên:tham_số" (ví dụ "lsa:30", "knn:10").
2. HEAD (mô hình): nhận ma trận đặc trưng, trả về (gain dự đoán, xác suất nhãn 1).   Ví dụ "ridge:3", "ordinal:2".
3. RECIPE (công thức): một danh sách block, ví dụ ["title_tfidf", "venue", "numeric", "char35"].

Một giả thuyết mới = 1 lớp
"""
import os, itertools
from collections import defaultdict
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# =====================================================================
# 1. DỮ LIỆU + ĐIỂM (đúng công thức của đề)
# =====================================================================
FLAGS = {"f_proceedings": r"proceedings", "f_workshop": r"workshop|competition|challenge",
         "f_invited": r"invited|short paper|tutorial", "f_preface": r"preface|editorial|foreword"}
NUM = ["year", "n_auth", "no_auth", "tlen", "long_title"] + list(FLAGS)

def split_authors(s):
    return [a for a in s.split(", ") if a]

def _add_cols(d):
    d = d.copy()
    d["n_auth"] = d.authors.map(lambda s: len(split_authors(s)))
    d["no_auth"] = (d.n_auth == 0).astype(int)
    d["tlen"] = d.title.str.split().str.len()
    d["long_title"] = (d.tlen >= 15).astype(int)
    for k, rx in FLAGS.items():
        d[k] = d.title.str.contains(rx, case=False, regex=True).astype(int)
    d["year"] = d.year.astype(float)
    d["venue_year"] = d.venue + "_" + d.year.astype(int).astype(str)
    return d

DATA_DIR = "."
def load_data(data_dir):
    global DATA_DIR; DATA_DIR = data_dir
    tr = pd.read_csv(f"{data_dir}/train_clean.csv", dtype={"id": str}).fillna({"authors": ""})
    te = pd.read_csv(f"{data_dir}/test_clean.csv", dtype={"id": str}).fillna({"authors": ""})
    return _add_cols(tr), _add_cols(te)

def competition_score(ids, priority, labels):
    """Q, R, điểm: priority 0 = loại; sắp giảm dần, bằng nhau thì id (chuỗi) tăng dần."""
    ids = np.asarray(ids).astype(str); pr = np.asarray(priority, float); y = np.asarray(labels, float)
    total_worth = (y > 1).sum(); keep = pr > 0
    if keep.sum() == 0 or total_worth == 0:
        return 0.0, 0.0, 0.0
    order = np.lexsort((ids[keep], -pr[keep])); ys = y[keep][order]
    w = 1.0 / np.log2(np.arange(1, len(ys) + 1) + 1)
    Q = (w * (ys - 1) / 4).sum() / w.sum(); R = (ys > 1).sum() / total_worth
    return Q, R, (0.0 if Q * R == 0 else 2 * Q * R / (Q + R))

class Context:
    """Dữ liệu + bộ nhớ đệm cho các thành phần không dùng nhãn."""
    def __init__(self, tr, te):
        self.tr, self.te, self.y = tr, te, tr.Label.values
        self._shared = {}
    def shared(self, key, fn):
        if key not in self._shared:
            self._shared[key] = fn(self)
        return self._shared[key]

# =====================================================================
# 2. BLOCKS - các mảnh đặc trưng.  build(ctx, a, b) -> (Xa, Xb)
#    a: vị trí các dòng huấn luyện, b: vị trí các dòng đánh giá (trong ctx.tr)
# =====================================================================
REGISTRY = {}
def register(name):
    def deco(cls):
        REGISTRY[name] = cls; return cls
    return deco

class Block:
    def __init__(self, param=None):
        self.param = param
    def build(self, ctx, a, b):
        raise NotImplementedError

class Weighted(Block):
    """Nhân cả khối đặc trưng với một hệ số (tương đương mức điều chuẩn riêng cho khối đó)."""
    def __init__(self, inner, w):
        self.inner, self.w = inner, w
    def build(self, ctx, a, b):
        Xa, Xb = self.inner.build(ctx, a, b)
        return Xa * self.w, Xb * self.w

def make_block(spec):
    """'tên', 'tên:tham_số', và hậu tố '*w' để đặt trọng số, ví dụ 'authors_hot*0.2', 'lsa:30*0.5'."""
    w = 1.0
    if "*" in spec:
        spec, w = spec.rsplit("*", 1); w = float(w)
    name, _, param = spec.partition(":")
    blk = REGISTRY[name](param or None)
    return blk if w == 1.0 else Weighted(blk, w)

def _dense(Fa, Fb):
    sc = StandardScaler().fit(Fa)
    return sp.csr_matrix(sc.transform(Fa)), sp.csr_matrix(sc.transform(Fb))

def _tf_all(ctx):          # TF-IDF title của train+test, không dùng nhãn
    titles = pd.concat([ctx.tr.title, ctx.te.title]).values
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode").fit_transform(titles)

# ---------- mảnh nền (baseline) ----------
@register("title_tfidf")
class TitleTfidf(Block):
    def build(self, ctx, a, b):
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode")
        return v.fit_transform(ctx.tr.title.iloc[a]), v.transform(ctx.tr.title.iloc[b])

@register("venue")
class Venue(Block):
    def build(self, ctx, a, b):
        v = OneHotEncoder(handle_unknown="ignore").fit(ctx.tr[["venue"]].iloc[a])
        return v.transform(ctx.tr[["venue"]].iloc[a]), v.transform(ctx.tr[["venue"]].iloc[b])

@register("authors_hot")
class AuthorsHot(Block):
    def build(self, ctx, a, b):
        v = CountVectorizer(tokenizer=split_authors, lowercase=False, binary=True, min_df=2, token_pattern=None)
        return v.fit_transform(ctx.tr.authors.iloc[a]), v.transform(ctx.tr.authors.iloc[b])

@register("numeric")
class Numeric(Block):
    def build(self, ctx, a, b):
        return _dense(ctx.tr[NUM].iloc[a].values, ctx.tr[NUM].iloc[b].values)

# ---------- các giả thuyết ----------
@register("char35")             # TF-IDF ký tự 3-5 trên title
class Char35(Block):
    def build(self, ctx, a, b):
        v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True).fit(ctx.tr.title.iloc[a])
        return v.transform(ctx.tr.title.iloc[a]), v.transform(ctx.tr.title.iloc[b])

@register("char")               # H12: n-gram ký tự có tham số "analyzer:lo-hi:min_df", ví dụ "char_wb:2-4:3" (mặc định "char_wb:3-5:3")
class CharNgram(Block):
    def build(self, ctx, a, b):
        an, rng, mdf = (self.param or "char_wb:3-5:3").split(":")
        lo, hi = map(int, rng.split("-"))
        v = TfidfVectorizer(analyzer=an, ngram_range=(lo, hi), min_df=int(mdf), sublinear_tf=True).fit(ctx.tr.title.iloc[a])
        return v.transform(ctx.tr.title.iloc[a]), v.transform(ctx.tr.title.iloc[b])

@register("lsa")                # H5: chủ đề tiềm ẩn, tham số = số chiều
class Lsa(Block):
    def build(self, ctx, a, b):
        d = int(self.param or 30)
        Z = ctx.shared(f"lsa{d}", lambda c: TruncatedSVD(d, random_state=0).fit_transform(c.shared("tf_all", _tf_all))[:len(c.tr)])
        return _dense(Z[a], Z[b])

@register("knn")                # H6: nhãn của k paper giống nhất (leave-one-out cho dòng huấn luyện)
class Knn(Block):
    def build(self, ctx, a, b):
        k = int(self.param or 10)
        S = ctx.shared("S", lambda c: (lambda T: (T @ T.T).toarray())(c.shared("tf_all", _tf_all)[:len(c.tr)]))
        y = ctx.y
        def feats(rows, self_in_pool):
            sub = S[np.ix_(rows, a)].copy()
            if self_in_pool: sub[np.arange(len(rows)), np.arange(len(rows))] = -1.0
            top = np.argpartition(-sub, k, axis=1)[:, :k]
            sims = np.take_along_axis(sub, top, 1); labs = y[a][top]; w = np.clip(sims, 0, None) + 1e-6
            return np.column_stack([(w * labs).sum(1) / w.sum(1), (w * (labs == 1)).sum(1) / w.sum(1), sims.mean(1), sims.max(1)])
        return _dense(feats(a, True), feats(b, False))

@register("te_auth")            # H4: đặc trưng tác giả làm trơn (target encoding, out-of-fold trong tập huấn luyện)
class TEAuthors(Block):
    K = 5.0
    def build(self, ctx, a, b):
        auth, ya = ctx.tr.authors.values, ctx.y[a]
        def stats(al, ls):
            st = defaultdict(lambda: [0.0, 0.0, 0])
            for s, l in zip(al, ls):
                for x in split_authors(s):
                    e = st[x]; e[0] += l; e[1] += (l == 1); e[2] += 1
            return st
        def feats(al, st, gm, g1):
            F = np.zeros((len(al), 5))
            for i, s in enumerate(al):
                lab, p1 = [], []
                for x in split_authors(s):
                    if x in st:
                        sm, s1, n = st[x]; lab.append((sm + self.K * gm) / (n + self.K)); p1.append((s1 + self.K * g1) / (n + self.K))
                F[i] = [np.mean(lab), np.max(lab), np.min(lab), np.mean(p1), len(lab)] if lab else [gm, gm, gm, g1, 0]
            return F
        Fa = np.zeros((len(a), 5))
        for ia, ib in KFold(5, shuffle=True, random_state=0).split(a):
            Fa[ib] = feats(auth[a][ib], stats(auth[a][ia], ya[ia]), ya[ia].mean(), (ya[ia] == 1).mean())
        Fb = feats(auth[b], stats(auth[a], ya), ya.mean(), (ya == 1).mean())
        return _dense(Fa, Fb)

@register("venue_year")         #  one-hot venue x năm
class VenueYear(Block):
    def build(self, ctx, a, b):
        v = OneHotEncoder(handle_unknown="ignore").fit(ctx.tr[["venue_year"]].iloc[a])
        return v.transform(ctx.tr[["venue_year"]].iloc[a]), v.transform(ctx.tr[["venue_year"]].iloc[b])


# ---------- H11 (xu hướng) + H9 (luật kết hợp) ----------
def _te_dense(keys, ctx, a, b, K=5.0):
    """Target-encoding làm trơn cho một khóa (mảng khóa của mọi dòng train). Dòng huấn luyện dùng out-of-fold nội bộ.
    Đặc trưng: nhãn trung bình làm trơn, xác suất nhãn 1 làm trơn, log(1+số bài cùng khóa)."""
    keys = np.asarray(keys); ya = ctx.y[a]
    def stats(ka, la):
        st = defaultdict(lambda: [0.0, 0.0, 0])
        for k, l in zip(ka, la):
            e = st[k]; e[0] += l; e[1] += (l == 1); e[2] += 1
        return st
    def feats(kb, st, gm, g1):
        F = np.zeros((len(kb), 3))
        for i, k in enumerate(kb):
            sm, s1, n = st[k] if k in st else (0.0, 0.0, 0)
            F[i] = [(sm + K * gm) / (n + K), (s1 + K * g1) / (n + K), np.log1p(n)]
        return F
    Fa = np.zeros((len(a), 3))
    for ia, ib in KFold(5, shuffle=True, random_state=0).split(a):
        Fa[ib] = feats(keys[a][ib], stats(keys[a][ia], ya[ia]), ya[ia].mean(), (ya[ia] == 1).mean())
    Fb = feats(keys[b], stats(keys[a], ya), ya.mean(), (ya == 1).mean())
    return _dense(Fa, Fb)

@register("year_oh")            # H11a: one-hot năm (xu hướng phi tuyến theo năm)
class YearOH(Block):
    def build(self, ctx, a, b):
        col = ctx.tr[["year"]].astype(int).astype(str)
        v = OneHotEncoder(handle_unknown="ignore").fit(col.iloc[a]); return v.transform(col.iloc[a]), v.transform(col.iloc[b])

@register("te_vy")              # H11b: nhãn trung bình của (venue, năm) làm trơn
class TEVenueYear(Block):
    def build(self, ctx, a, b): return _te_dense(ctx.tr.venue_year.values, ctx, a, b)

def _clusters(ctx, k):
    """Gom nhóm KMeans trên 50 chiều LSA của title (train+test, không dùng nhãn) -> nhãn cụm của các dòng train."""
    def fn(c):
        Z = TruncatedSVD(50, random_state=0).fit_transform(c.shared("tf_all", _tf_all))
        Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
        lab = KMeans(k, n_init=10, random_state=0).fit_predict(Z)
        return lab[:len(c.tr)], lab[len(c.tr):]
    return ctx.shared(f"clus{k}", fn)[0]

@register("clus")               # H11c: one-hot cụm chủ đề (k cụm)
class Clus(Block):
    def build(self, ctx, a, b):
        lab = _clusters(ctx, int(self.param or 20)).reshape(-1, 1)
        v = OneHotEncoder(handle_unknown="ignore").fit(lab[a]); return v.transform(lab[a]), v.transform(lab[b])

@register("te_clus")            # H11d: nhãn trung bình của cụm chủ đề (làm trơn)
class TEClus(Block):
    def build(self, ctx, a, b): return _te_dense(_clusters(ctx, int(self.param or 20)), ctx, a, b)

@register("te_clus_year")       # H11e: nhãn trung bình của (cụm chủ đề, năm) = xu hướng chủ đề theo năm
class TEClusYear(Block):
    def build(self, ctx, a, b):
        lab = _clusters(ctx, int(self.param or 20)); yr = ctx.tr.year.astype(int).values
        return _te_dense(np.array([f"{l}_{y}" for l, y in zip(lab, yr)]), ctx, a, b)

def mine_rules(titles, labels, min_sup=15, K=5.0):
    """H9: khai thác tập từ (1 từ và cặp 2 từ) xuất hiện >= min_sup lần trong title, rồi tính độ tin cậy
    của luật 'tập từ -> nhãn 1' và 'tập từ -> nhãn >= 4' (có làm trơn K). Trả về (vocab, support, conf1, confhi, lift1)."""
    cv = CountVectorizer(binary=True, min_df=min_sup, stop_words="english", strip_accents="unicode", token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\-]+\b")
    X = cv.fit_transform(titles).astype(np.float32).tocsc()
    y1 = (labels == 1).astype(np.float32); yh = (labels >= 4).astype(np.float32)
    g1, gh = y1.mean(), yh.mean()
    sup = (X.T @ X).toarray(); s1 = (X.multiply(y1[:, None]).T @ X).toarray(); sh = (X.multiply(yh[:, None]).T @ X).toarray()
    conf1 = (s1 + K * g1) / (sup + K); confh = (sh + K * gh) / (sup + K)
    return cv, sup, conf1, confh, g1, gh

def rule_feats(cv, sup, conf1, confh, g1, gh, titles, min_sup):
    X = cv.transform(titles).tocsr(); F = np.zeros((X.shape[0], 5))
    for i in range(X.shape[0]):
        idx = X.indices[X.indptr[i]:X.indptr[i + 1]]
        if len(idx) == 0:
            F[i] = [g1, g1, gh, g1, 0]; continue
        c1 = list(conf1[idx, idx]); ch = list(confh[idx, idx])
        npair = 0
        if len(idx) > 1:
            sub_sup = sup[np.ix_(idx, idx)]; iu = np.triu_indices(len(idx), 1); ok = sub_sup[iu] >= min_sup
            if ok.any():
                c1 += list(conf1[np.ix_(idx, idx)][iu][ok]); ch += list(confh[np.ix_(idx, idx)][iu][ok]); npair = int(ok.sum())
        F[i] = [max(c1), min(c1), max(ch), float(np.mean(c1)), npair]
    return F

@register("rules")              # H9: đặc trưng từ luật kết hợp (tham số = min_sup, mặc định 12); out-of-fold trong tập huấn luyện
class Rules(Block):
    def build(self, ctx, a, b):
        ms = int(self.param or 12); T = ctx.tr.title.values; ya = ctx.y
        Fa = np.zeros((len(a), 5))
        for ia, ib in KFold(5, shuffle=True, random_state=0).split(a):
            R = mine_rules(T[a][ia], ya[a][ia], max(2, ms * 4 // 5)); Fa[ib] = rule_feats(*R, T[a][ib], max(2, ms * 4 // 5))
        R = mine_rules(T[a], ya[a], ms); Fb = rule_feats(*R, T[b], ms)
        return _dense(Fa, Fb)


@register("emb")                # H16: embedding câu của title (file emb_<tên>.npy do embed_titles.py tạo; hàng = train rồi test)
class Emb(Block):
    def build(self, ctx, a, b):
        E = np.load(f"{DATA_DIR}/emb_{self.param}.npy")[:len(ctx.tr)]
        return _dense(E[a], E[b])

@register("emb_knn")            # H16b: nhãn của k paper gần nhất theo cosine embedding (leave-one-out cho dòng huấn luyện); tham số "tên:k"
class EmbKnn(Block):
    def build(self, ctx, a, b):
        name, _, k = (self.param or "specter:10").partition(":"); k = int(k or 10)
        E = np.load(f"{DATA_DIR}/emb_{name}.npy")[:len(ctx.tr)]; E = E / np.linalg.norm(E, axis=1, keepdims=True)
        y = ctx.y
        def feats(rows, self_in_pool):
            sub = E[rows] @ E[a].T
            if self_in_pool: sub[np.arange(len(rows)), np.arange(len(rows))] = -1.0
            top = np.argpartition(-sub, k, axis=1)[:, :k]
            sims = np.take_along_axis(sub, top, 1); labs = y[a][top]; w = np.clip(sims, 0, None) + 1e-6
            return np.column_stack([(w * labs).sum(1) / w.sum(1), (w * (labs == 1)).sum(1) / w.sum(1), sims.mean(1), sims.max(1)])
        return _dense(feats(a, True), feats(b, False))


# ---------- H17: thông tin tra từ DOI / Semantic Scholar (file doi_meta.csv do fetch_doi_meta.py tạo) ----------
def _meta(ctx):
    """Bảng meta căn theo thứ tự dòng của ctx.tr: abstract, cited_by_count, n_refs, pub_year, found (thiếu -> rỗng/NaN)."""
    def fn(c):
        m = pd.read_csv(f"{DATA_DIR}/doi_meta.csv", dtype={"id": str}).drop_duplicates("id").set_index("id")
        m = m.reindex(c.tr.id.values)
        m["abstract"] = m.abstract.fillna(""); m["has_abs"] = (m.abstract.str.len() > 50).astype(int)
        return m
    return ctx.shared("meta", fn)

@register("abs_tfidf")          # TF-IDF từ + cặp từ trên tóm tắt (bài không có tóm tắt -> vector 0)
class AbsTfidf(Block):
    def build(self, ctx, a, b):
        t = _meta(ctx).abstract.values
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, strip_accents="unicode", stop_words="english", max_features=50000).fit(t[a][t[a] != ""])
        return v.transform(t[a]), v.transform(t[b])

@register("has_abs")            # cờ 'có tóm tắt' (để kiểm tra mô hình có chỉ học dấu hiệu venue/nguồn không)
class HasAbs(Block):
    def build(self, ctx, a, b):
        m = _meta(ctx); return _dense(m[["has_abs"]].values[a].astype(float), m[["has_abs"]].values[b].astype(float))

@register("cite")               # số trích dẫn (log), số tham khảo (log), trích dẫn mỗi năm tuổi, cờ thiếu; thiếu -> trung vị của tập huấn luyện
class Cite(Block):
    def build(self, ctx, a, b):
        m = _meta(ctx); age = (2026 - ctx.tr.year.values + 1).clip(min=1)
        F = np.column_stack([np.log1p(m.cited_by_count.values.astype(float)), np.log1p(m.n_refs.values.astype(float)),
                             np.log1p(m.cited_by_count.values.astype(float) / age), m.cited_by_count.isna().values.astype(float)])
        med = np.nanmedian(F[a][:, :3], axis=0)
        F[:, :3] = np.where(np.isnan(F[:, :3]), med, F[:, :3])
        return _dense(F[a], F[b])

@register("emb_abs")            # embedding của tóm tắt (file emb_abs_<tên>.npy, cùng thứ tự train rồi test); thiếu tóm tắt -> hàng 0
class EmbAbs(Block):
    def build(self, ctx, a, b):
        E = np.load(f"{DATA_DIR}/emb_abs_{self.param}.npy")[:len(ctx.tr)]
        return _dense(E[a], E[b])


# ---------- H19: cấu trúc id (thứ tự nguồn) và tiêu đề x venue ----------
@register("id_nb")              # nhãn của k bài train gần nhất theo id (cùng venue-năm); dòng huấn luyện bỏ chính nó (leave-one-out)
class IdNeighbors(Block):
    def build(self, ctx, a, b):
        k = int(self.param or 4); idn = ctx.tr.id.astype(int).values; vy = ctx.tr.venue_year.values; y = ctx.y
        pool = {}
        for v in np.unique(vy[a]):
            ii = a[vy[a] == v]; o = np.argsort(idn[ii]); pool[v] = (idn[ii][o], y[ii][o])
        gm = y[a].mean(); g1 = (y[a] == 1).mean()
        def feats(rows, loo):
            F = np.zeros((len(rows), 5))
            for r, i in enumerate(rows):
                if vy[i] not in pool: F[r] = [gm, g1, 99, 99, 0]; continue
                ids_, ys_ = pool[vy[i]]; dist = np.abs(ids_ - idn[i]).astype(float)
                if loo: dist[ids_ == idn[i]] = np.inf
                top = np.argsort(dist)[:k]; top = top[np.isfinite(dist[top])]
                if len(top) == 0: F[r] = [gm, g1, 99, 99, 0]; continue
                w = 1.0 / (1.0 + dist[top]); F[r] = [(w * ys_[top]).sum() / w.sum(), (w * (ys_[top] == 1)).sum() / w.sum(), dist[top].mean(), dist[top].min(), len(top)]
            return F
        return _dense(feats(a, True), feats(b, False))

@register("title_venue")        # bản sao TF-IDF tiêu đề riêng cho từng venue (mô hình có thể học từ khóa nào đáng đọc ở venue nào)
class TitleVenue(Block):
    def build(self, ctx, a, b):
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode").fit(ctx.tr.title.iloc[a])
        Xa, Xb = v.transform(ctx.tr.title.iloc[a]), v.transform(ctx.tr.title.iloc[b]); ven = ctx.tr.venue.values
        outa, outb = [], []
        for name in np.unique(ven[a]):
            outa.append(sp.diags((ven[a] == name).astype(float)) @ Xa); outb.append(sp.diags((ven[b] == name).astype(float)) @ Xb)
        return sp.hstack(outa).tocsr(), sp.hstack(outb).tocsr()

# =====================================================================
# 3. HEADS - mô hình.  fn(Xa, ya, Xb) -> (gain dự đoán, xác suất nhãn 1)
# =====================================================================
def _ridge(alpha):
    def f(Xa, ya, Xb):
        pred = np.clip(Ridge(alpha=alpha).fit(Xa, ya).predict(Xb), 1, 5)
        return (pred - 1) / 4, np.clip(1 - (pred - 1) / 2.0, 0, 1)      # xác suất nhãn 1 suy từ nhãn dự đoán (như baseline)
    return f

def _ordinal(C):
    def f(Xa, ya, Xb):
        P = np.column_stack([LogisticRegression(C=C, max_iter=2000).fit(Xa, (ya > k).astype(int)).predict_proba(Xb)[:, 1] for k in (1, 2, 3, 4)])
        return P.mean(axis=1), 1 - P[:, 0]
    return f


import lightgbm as lgb
def _lgb_params(n):
    return dict(n_estimators=int(n), learning_rate=0.03, num_leaves=7, min_child_samples=20, colsample_bytree=0.3,
                subsample=0.8, subsample_freq=1, reg_lambda=5.0, n_jobs=2, verbose=-1, random_state=0)

def _lgbm(n):
    """H7a: LightGBM hồi quy nhãn 1..5; gate dùng cùng mẹo ánh xạ như Ridge."""
    def f(Xa, ya, Xb):
        pred = np.clip(lgb.LGBMRegressor(**_lgb_params(n)).fit(Xa.astype(np.float32), ya).predict(Xb.astype(np.float32)), 1, 5)
        return (pred - 1) / 4, np.clip(1 - (pred - 1) / 2.0, 0, 1)
    return f

def _lgbm_cls(n):
    """H7b: LightGBM hồi quy cho thứ tự + LightGBM phân loại nhị phân (nhãn 1 hay >=2) cho gate."""
    def f(Xa, ya, Xb):
        Xa, Xb = Xa.astype(np.float32), Xb.astype(np.float32)
        pred = np.clip(lgb.LGBMRegressor(**_lgb_params(n)).fit(Xa, ya).predict(Xb), 1, 5)
        p1 = lgb.LGBMClassifier(**_lgb_params(n)).fit(Xa, (ya == 1).astype(int)).predict_proba(Xb)[:, 1]
        return (pred - 1) / 4, p1
    return f

def _lgbm_rank(n):
    """H7c: LambdaRank (tối ưu thứ tự trực tiếp, gain tuyến tính 0..4) cho thứ tự; gate lấy từ Ridge trên cùng đặc trưng."""
    def f(Xa, ya, Xb):
        m = lgb.LGBMRanker(**{**_lgb_params(n), "objective": "lambdarank", "label_gain": [0, 1, 2, 3, 4]})
        m.fit(Xa.astype(np.float32), (ya - 1).astype(int), group=[len(ya)])
        sc = m.predict(Xb.astype(np.float32)); g = rankdata(sc) / len(sc)
        return g, _ridge(3.0)(Xa, ya, Xb)[1]
    return f

HEADS = {"ridge": lambda p: _ridge(float(p or 3)), "ordinal": lambda p: _ordinal(float(p or 2)),
         "lgbm": lambda p: _lgbm(p or 300), "lgbmcls": lambda p: _lgbm_cls(p or 300), "lgbmrank": lambda p: _lgbm_rank(p or 300)}
def make_head(spec):
    name, _, param = spec.partition(":")
    return HEADS[name](param or None)

# =====================================================================
# 4. CHẠY THÍ NGHIỆM
# =====================================================================
BAND = [0.4, 0.45, 0.5, 0.55, 0.6]
METRICS = ("s045", "band", "auc", "rho", "order_only")

def fold_metrics(ids, y, g, p1):
    w = y > 1
    sc = {t: competition_score(ids, np.where(p1 >= t, 0.0, g * 10 + 1e-3), y)[2] for t in BAND}
    return dict(s045=sc[0.45], band=float(np.mean(list(sc.values()))),
                order_only=competition_score(ids, g * 10 + 1e-3, y)[2],
                auc=roc_auc_score((y == 1).astype(int), p1),
                rho=pd.Series(g[w]).rank().corr(pd.Series(y[w]).rank()))

def run_recipes(ctx, recipes, head="ridge:3", n_seeds=10, log_path=None, seed_start=0):
    """recipes: {tên: [block, ...]}. Mỗi block của một fold chỉ tính MỘT lần dù xuất hiện trong nhiều công thức.
    Kết quả đã chạy được lưu vào log_path và tái sử dụng (khóa = danh sách block + head)."""
    def split(specs):      # "@ridge:10" trong công thức = dùng head riêng cho công thức đó
        hs = [s[1:] for s in specs if s.startswith("@")]
        return [s for s in specs if not s.startswith("@")], (hs[0] if hs else head)
    key = lambda specs: "|".join(split(specs)[0]) + "@" + split(specs)[1]
    old = pd.read_csv(log_path) if log_path and os.path.exists(log_path) else pd.DataFrame()
    reuse, todo = [], {}
    for name, specs in recipes.items():
        got = old[(old.key == key(specs)) & (old.seed >= seed_start) & (old.seed < seed_start + n_seeds)] if len(old) else old
        if len(got) == n_seeds * 5:
            reuse.append(got.assign(recipe=name))
        else:
            todo[name] = specs
    new_rows = []
    if todo:
        heads = {}; tr = ctx.tr
        strat = tr.venue + "_" + tr.Label.astype(str)
        for seed in range(seed_start, seed_start + n_seeds):
            for fold, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, strat)):
                cache = {}
                def get(spec):
                    if spec not in cache: cache[spec] = make_block(spec).build(ctx, a, b)
                    return cache[spec]
                vb = tr.iloc[b]; m = (vb.venue != "iclp").values          # test không có iclp
                ids, y = vb.id.values[m], vb.Label.values[m]
                for name, specs in todo.items():
                    blocks, hspec = split(specs)
                    if hspec not in heads: heads[hspec] = make_head(hspec)
                    Xa = sp.hstack([get(s)[0] for s in blocks]).tocsr(); Xb = sp.hstack([get(s)[1] for s in blocks]).tocsr()
                    g, p1 = heads[hspec](Xa, ctx.y[a], Xb)
                    new_rows.append(dict(recipe=name, key=key(specs), seed=seed, fold=fold, **fold_metrics(ids, y, g[m], p1[m])))
    new = pd.DataFrame(new_rows)
    if log_path and len(new):
        pd.concat([old, new.drop(columns="recipe")] if len(old) else [new.drop(columns="recipe")]).to_csv(log_path, index=False)
    return pd.concat(reuse + ([new] if len(new) else []), ignore_index=True)

def build_recipes(base, adds, mode="pairs", base_label="base"):
    """base: danh sách block nền; adds: các mảnh cần thử. mode: 'single' (nền + từng mảnh) hoặc 'pairs' (thêm mọi cặp)."""
    rc = {base_label: list(base)}
    for x in adds: rc[f"{base_label}+{x}"] = list(base) + [x]
    if mode == "pairs":
        for x, y in itertools.combinations(adds, 2): rc[f"{base_label}+{x}+{y}"] = list(base) + [x, y]
    return rc

# =====================================================================
# 5. SO SÁNH THEO CẶP + PHÂN TÍCH TƯƠNG TÁC (cộng hưởng / chồng lấn)
# =====================================================================
def compare(res, ref):
    """Chênh so với công thức `ref`; SE tính theo seed (mỗi seed = trung bình 5 fold). * nếu |chênh| > 2 SE."""
    ps = res.groupby(["recipe", "seed"])[list(METRICS)].mean()
    out = []
    for r in res.recipe.unique():
        row = dict(recipe=r, score_045=res[res.recipe == r].s045.mean())
        for k in METRICS:
            d = ps.loc[r][k] - ps.loc[ref][k]; se = d.std() / np.sqrt(len(d))
            row[f"d_{k}"] = d.mean(); row[f"se_{k}"] = se; row[f"sig_{k}"] = "*" if r != ref and abs(d.mean()) > 2 * se else ""
        out.append(row)
    return pd.DataFrame(out)

def format_compare(tab, ref):
    lines = [f"{'công thức':38s} {'score@.45':>9s} {'d_score@.45':>15s} {'d_band':>15s} {'d_AUC':>15s} {'d_rho':>15s} {'d_order':>15s}"]
    for _, r in tab.iterrows():
        f = lambda k: ("—" if r.recipe == ref else f"{r['d_'+k]:+.4f}±{r['se_'+k]:.4f}{r['sig_'+k] or ' '}")
        lines.append(f"{r.recipe:38s} {r.score_045:9.4f} {f('s045'):>15s} {f('band'):>15s} {f('auc'):>15s} {f('rho'):>15s} {f('order_only'):>15s}")
    return "\n".join(lines)

def interactions(res, base_label, adds, metric="s045"):
    """Với mỗi cặp (X, Y): hiệu ứng riêng dX, dY, hiệu ứng khi ghép dXY, và synergy = dXY - dX - dY.
    synergy > 0: hai mảnh cộng hưởng; synergy < 0: chồng lấn (cùng bắt một tín hiệu); ~ 0: cộng dồn độc lập."""
    ps = res.groupby(["recipe", "seed"])[metric].mean().unstack(0)
    rows = []
    for x, y in itertools.combinations(adds, 2):
        b, bx, by, bxy = ps[base_label], ps[f"{base_label}+{x}"], ps[f"{base_label}+{y}"], ps[f"{base_label}+{x}+{y}"]
        syn = bxy - bx - by + b
        rows.append(dict(cap=f"{x} + {y}", dX=(bx - b).mean(), dY=(by - b).mean(), dXY=(bxy - b).mean(),
                         synergy=syn.mean(), se=syn.std() / np.sqrt(len(syn))))
    return pd.DataFrame(rows)
