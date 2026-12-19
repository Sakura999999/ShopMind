import re
import unicodedata


_ID, _EMAIL, _URL = "\ue000", "\ue001", "\ue002"
_PH = _ID + _EMAIL + _URL
_NEG_ZH = set("不未没无勿非否别莫")
_NEG_WORDS = {"not", "no", "never", "without", "none", "cannot", "nobody",
           "nothing", "neither", "nor", "inte", "ingen", "inget", "aldrig", "sin", "nunca", "tampoco"}
_URL_RE = re.compile(r"(?:https?://|www\.)[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%]+", re.I)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_REDACTED_RE = re.compile(
    r"\[(?:empty|name|contact|phone|address|place|order|store|ref|num|email|url|redacted|"
    r"tracking|handle|account|card|date|postcode|signature)\]|\bredacted\b"
)
_CODE_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{1,4}[-_]\d[A-Za-z0-9_-]*")
_SHORT_CODE_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{1,3}\d{2,}[A-Za-z0-9_-]*")
_NUM_RE = re.compile(r"\d+")
_TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|[\u4e00-\u9fff]+")
_SUBS = ((_URL_RE, _URL), (_EMAIL_RE, _EMAIL), (_REDACTED_RE, _ID),
         (_CODE_RE, _ID), (_SHORT_CODE_RE, _ID), (_NUM_RE, _ID))


def _ident(value):
    return unicodedata.normalize("NFKC", value).strip() if isinstance(value, str) else ""


def _negation(text):
    found = set()
    for token in _TOKEN_RE.findall(text):
        if token[0].isascii():
            if token in _NEG_WORDS or token.endswith("n't"):
                found.add(token)
        else:
            found.update(ch for ch in token if ch in _NEG_ZH)
    return frozenset(found)


def _template(body):
    if not isinstance(body, str):
        return None
    text = unicodedata.normalize("NFKC", body).casefold().replace("’", "'")
    for pattern, repl in _SUBS:
        text = pattern.sub(f" {repl} ", text)
    neg = _negation(text)
    tpl = "".join(ch for ch in text if ch.isalnum() or ch in _PH)
    if not tpl or all(ch in _PH for ch in tpl):
        return None
    return tpl, neg


def _ngrams(text, n):
    return {text[i:i + n] for i in range(len(text) - n + 1)} if len(text) >= n else set()


def _bucket(length):
    return 2 if length < 20 else 3 if length < 40 else 4


def _lcs_length(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0] * (len(b) + 1)
        for j, cb in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if ca == cb else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def _similar(a, b, neg_a, neg_b):
    if neg_a != neg_b:
        return False
    la, lb = len(a), len(b)
    if not la or not lb or min(la, lb) * 5 < max(la, lb) * 3:
        return False
    if la < 20 and lb < 20:
        ga, gb = _ngrams(a, 2), _ngrams(b, 2)
        if ga and gb and 2 * len(ga & gb) < 0.55 * (len(ga) + len(gb)):
            return False
        return 2 * _lcs_length(a, b) >= 0.82 * (la + lb)
    n = _bucket(max(la, lb))
    ga, gb = _ngrams(a, n), _ngrams(b, n)
    return bool(ga and gb) and 2 * len(ga & gb) >= 0.80 * (len(ga) + len(gb))


def _collect(rows, seen):
    out = []
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError("row must be a dict")
        if "id" not in row:
            raise ValueError("row is missing id")
        rid = row["id"]
        if not isinstance(rid, str) or not rid.strip():
            raise ValueError("id must be a non-empty string")
        if rid in seen:
            raise ValueError("duplicate id")
        seen.add(rid)
        raw = row.get("orders", ())
        if isinstance(raw, str):
            raw = (raw,)
        orders = []
        if isinstance(raw, (list, tuple, set, frozenset)):
            orders = [o for o in map(_ident, raw) if o]
        out.append((rid, _ident(row.get("thread", "")), orders, row.get("body", "")))
    return out


def partition(history: list[dict], fresh: list[dict]) -> tuple[dict[str, str], set[str]]:
    seen = set()
    history_rows = _collect(history, seen)
    fresh_rows = _collect(fresh, seen)
    rows = history_rows + fresh_rows
    count = len(rows)
    parent = list(range(count))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if ra < rb:
            parent[rb] = ra
        else:
            parent[ra] = rb

    thread_owner, order_owner = {}, {}
    for i, (_, thread, orders, _) in enumerate(rows):
        if thread:
            if thread in thread_owner:
                union(i, thread_owner[thread])
            else:
                thread_owner[thread] = i
        for order in orders:
            if order in order_owner:
                union(i, order_owner[order])
            else:
                order_owner[order] = i

    # Only compare text sharing n-grams. Bound expensive subsequence scoring to very short mail.
    templates = [_template(row[3]) for row in rows]
    exact = {}
    indexes = {2: {}, 3: {}, 4: {}}
    for i, item in enumerate(templates):
        if item is None:
            continue
        tpl, neg = item
        key = (tpl, neg)
        if key in exact:
            union(i, exact[key])
            continue
        exact[key] = i
        candidates = set()
        for n, index in indexes.items():
            for gram in _ngrams(tpl, n):
                owners = index.get(gram)
                if owners:
                    candidates.update(owners)
        for j in candidates:
            other_tpl, other_neg = templates[j]
            if neg == other_neg and find(i) != find(j) and _similar(tpl, other_tpl, neg, other_neg):
                union(i, j)
        index = indexes[_bucket(len(tpl))]
        for gram in _ngrams(tpl, _bucket(len(tpl))):
            index.setdefault(gram, []).append(i)

    tainted = {find(i) for i in range(len(history_rows))}
    accepted, excluded, names = {}, set(), {}
    for offset, (rid, _, _, _) in enumerate(fresh_rows):
        root = find(len(history_rows) + offset)
        if root in tainted:
            excluded.add(rid)
            continue
        name = names.get(root)
        if name is None:
            name = f"G{len(names) + 1:03d}"
            names[root] = name
        accepted[rid] = name
    return accepted, excluded
