"""More languages, hybrid search and an answer layer, added beside the v0.1 study (which is left unchanged).

- Turkmen, Tatar, Uyghur and Bashkir, plus a rough reading of Ottoman Turkish in Arabic script, all mapped to the
  same common Latin spelling the study uses
- transliteration between scripts
- hybrid search (character n-grams and, if you give one, a dense encoder) fused by reciprocal rank, a reranker,
  and the query also tried in the corpus language's script
- answers that are sentences from your files, each with its source, labelled in the question's language, or a
  refusal when the evidence is weak
- an index of your own text files, threshold calibration for abstaining (risk-coverage), a chart in the four
  project colours, and a small JSON API for other agents

Everything runs on this computer. The transliteration tables are simple and lossy by design: a baseline for search,
not a standard.
"""
import json
import re
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

from .normalise import fold, to_common_latin

BLUE, YELLOW, GREEN, RED = "#1F5AA6", "#F2B705", "#5BAE5B", "#D62828"

EXTRA_LANGUAGES = {
    "tuk": ("tuk_Latn", "Turkmen"),
    "tat": ("tat_Cyrl", "Tatar"),
    "bak": ("bak_Cyrl", "Bashkir"),
    "uig": ("uig_Arab", "Uyghur"),
    "ota": ("ota_Arab", "Ottoman Turkish"),
}
BASE = {"tur", "azj", "kaz", "kir", "uzn"}
ALL = BASE | set(EXTRA_LANGUAGES)

_CYR_EXTRA = {"җ": "c", "ҙ": "z", "ҫ": "s", "ҡ": "q", "ғ": "ğ", "ң": "ñ", "һ": "h", "ә": "ä", "ө": "ö", "ү": "ü",
              "в": "v", "ы": "ı"}
_TURKMEN = [("ž", "j"), ("ň", "ñ"), ("ý", "y"), ("ä", "ä")]
# Uyghur Ereb Yéziqi -> Uyghur Latin (ULY), simplified
_UYGHUR = {"ا": "a", "ە": "e", "ب": "b", "پ": "p", "ت": "t", "ج": "j", "چ": "ç", "خ": "x", "د": "d", "ر": "r",
           "ز": "z", "ژ": "j", "س": "s", "ش": "ş", "غ": "ğ", "ف": "f", "ق": "q", "ك": "k", "گ": "g", "ڭ": "ñ",
           "ل": "l", "م": "m", "ن": "n", "ھ": "h", "و": "o", "ۇ": "u", "ۆ": "ö", "ۈ": "ü", "ۋ": "v", "ې": "é",
           "ى": "i", "ي": "y", "ئ": ""}
# Ottoman Turkish: a consonant-led rough reading (vowels are mostly not written, so matching is fuzzy)
_OTTOMAN = {"ا": "a", "آ": "a", "ب": "b", "پ": "p", "ت": "t", "ث": "s", "ج": "c", "چ": "ç", "ح": "h", "خ": "h",
            "د": "d", "ذ": "z", "ر": "r", "ز": "z", "ژ": "j", "س": "s", "ش": "ş", "ص": "s", "ض": "z", "ط": "t",
            "ظ": "z", "ع": "", "غ": "ğ", "ف": "f", "ق": "k", "ك": "k", "گ": "g", "ڭ": "n", "ل": "l", "م": "m",
            "ن": "n", "و": "v", "ه": "e", "ة": "e", "ی": "i", "ي": "i", "ى": "i", "ء": "", "ئ": "", "ؤ": "v",
            "أ": "a", "إ": "i"}
_CYR_BASE = {"а": "a", "б": "b", "г": "g", "д": "d", "е": "e", "ё": "yo", "ж": "j", "з": "z", "и": "i", "й": "y",
             "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
             "ф": "f", "х": "x", "ц": "ts", "ч": "ç", "ш": "ş", "щ": "şç", "ъ": "", "ь": "", "э": "e", "ю": "yu",
             "я": "ya", "і": "i", "қ": "q", "ұ": "u"}


def translit(text, lang):
    """Text in any supported language to the common Latin spelling."""
    if lang in BASE:
        return to_common_latin(text, lang)
    t = text.replace("İ", "i").replace("I", "ı").lower()
    if lang in ("tat", "bak"):
        return "".join(_CYR_EXTRA.get(c, _CYR_BASE.get(c, c)) for c in t)
    if lang == "tuk":
        for a, b in _TURKMEN:
            t = t.replace(a, b)
        return t
    if lang == "uig":
        return "".join(_UYGHUR.get(c, c) for c in t)
    if lang == "ota":
        t = re.sub(r"[\u064B-\u0652]", "", t)  # harakat
        return "".join(_OTTOMAN.get(c, c) for c in t)
    raise ValueError(f"Unsupported language {lang!r}; choose from {', '.join(sorted(ALL))}")


def key(text, lang):
    """Search key: common Latin without diacritics; Ottoman keys also drop vowels so both sides compare skeletons."""
    k = fold(translit(text, lang))
    return re.sub(r"[aeiıouöü]", "", k) if lang == "ota" else k


def to_cyrillic(text):
    """Common Latin back to Kazakh-style Cyrillic (rough), for showing a query in the corpus script."""
    rev = {v: k for k, v in _CYR_BASE.items() if v and len(v) == 1}
    rev.update({"ä": "ә", "ğ": "ғ", "ñ": "ң", "ö": "ө", "ü": "ү", "ı": "ы", "q": "қ", "ş": "ш", "ç": "ч", "h": "һ"})
    return "".join(rev.get(c, c) for c in text.lower())


# ---- hybrid search ----
def _char_scores(qk, keys, n=(2, 4)):
    from sklearn.feature_extraction.text import TfidfVectorizer

    v = TfidfVectorizer(analyzer="char_wb", ngram_range=n, sublinear_tf=True).fit(keys + [qk])
    M = v.transform(keys)
    q = v.transform([qk])
    return (M @ q.T).toarray().ravel()


def rrf(rankings, k=60):
    """Reciprocal rank fusion of several rankings (lists of indices, best first)."""
    score = {}
    for r in rankings:
        for pos, i in enumerate(r):
            score[i] = score.get(i, 0.0) + 1.0 / (k + pos + 1)
    return sorted(score, key=lambda i: -score[i])


class Index:
    """Sentences with sources, searchable across Turkic languages and scripts."""

    def __init__(self, items, dense=None):
        # items: list of dicts {text, lang, source}
        self.items = list(items)
        self.keys = [key(it["text"], it["lang"]) for it in self.items]
        self.dense = dense
        self._vecs = np.asarray(dense([it["text"] for it in self.items])) if dense else None

    @classmethod
    def from_folder(cls, folder, lang, dense=None):
        """Your own .txt and .md files: one entry per sentence, source = file:line."""
        items = []
        for f in sorted(Path(folder).rglob("*")):
            if f.suffix.lower() not in (".txt", ".md") or not f.is_file():
                continue
            for n, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                for s in re.split(r"(?<=[.!?؟])\s+", line.strip()):
                    if len(s) > 15:
                        items.append({"text": s, "lang": lang, "source": f"{f.name}:{n}"})
        return cls(items, dense)

    def save(self, path):
        Path(path).write_text(json.dumps(self.items, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path, dense=None):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")), dense)

    def search(self, query, lang, top=10):
        qk = key(query, lang)
        lex = _char_scores(qk, self.keys)
        rankings = [list(np.argsort(-lex))]
        if self._vecs is not None:
            qv = np.asarray(self.dense([query]))[0]
            sims = self._vecs @ qv / (np.linalg.norm(self._vecs, axis=1) * np.linalg.norm(qv) + 1e-12)
            rankings.append(list(np.argsort(-sims)))
        order = rrf(rankings)[:top]
        return [{"i": int(i), "score": float(lex[i]), **self.items[i]} for i in order]


def rerank(query, lang, hits, cross=None):
    """Second look at the top hits: word overlap after folding (or a cross-encoder `cross(query, text)`)."""
    q = set(key(query, lang).split())
    for h in hits:
        if cross:
            h["rerank"] = float(cross(query, h["text"]))
        else:
            w = set(key(h["text"], h["lang"]).split())
            pref = sum(1 for a in q for b in w if len(a) >= 4 and (a[:5] == b[:5]))
            h["rerank"] = round(0.5 * h["score"] + 0.5 * pref / max(len(q), 1), 4)
    return sorted(hits, key=lambda h: -h["rerank"])


LABELS = {
    "tur": ("Kaynak", "Yeterli kanıt bulunamadı."), "azj": ("Mənbə", "Kifayət qədər sübut tapılmadı."),
    "kaz": ("Дереккөз", "Жеткілікті дәлел табылмады."), "kir": ("Булак", "Жетиштүү далил табылган жок."),
    "uzn": ("Manba", "Yetarli dalil topilmadi."), "tuk": ("Çeşme", "Ýeterlik subutnama tapylmady."),
    "tat": ("Чыганак", "Җитәрлек дәлил табылмады."), "bak": ("Сығанаҡ", "Етерлек дәлил табылманы."),
    "uig": ("مەنبە", "يېتەرلىك ئىسپات تېپىلمىدى."), "ota": ("Kaynak", "Kâfi delil bulunamadı."),
    "en": ("Source", "Not enough evidence found."), "ur": ("Zariya", "Kaafi saboot nahi mila."),
}


def answer(index, query, lang, threshold=0.25, k=3, cross=None):
    """Up to k sentences from the index, each with its source; refuses below the threshold. Labels follow the
    question's language. Nothing is generated: every sentence is quoted from a source."""
    hits = rerank(query, lang, index.search(query, lang, top=max(10, k)), cross)
    src, none = LABELS.get(lang, LABELS["en"])
    good = [h for h in hits if h["rerank"] >= threshold][:k]
    if not good:
        return {"status": "abstain", "text": none, "best": hits[0]["rerank"] if hits else 0.0, "evidence": []}
    lines = [f"{h['text']} ({src}: {h['source']})" for h in good]
    return {"status": "answered", "text": "\n".join(lines), "confidence": good[0]["rerank"],
            "evidence": [{"text": h["text"], "source": h["source"], "lang": h["lang"]} for h in good]}


# ---- abstention calibration ----
def risk_coverage(confidences, correct):
    """For every threshold: share of questions answered (coverage) and share of those answered wrongly (risk)."""
    order = np.argsort(-np.asarray(confidences))
    c = np.asarray(correct, dtype=float)[order]
    n = len(c)
    out = []
    for i in range(1, n + 1):
        out.append({"threshold": float(np.asarray(confidences)[order][i - 1]), "coverage": i / n,
                    "risk": float(1 - c[:i].mean())})
    return out


def calibrate(confidences, correct, max_risk=0.1):
    """Lowest threshold whose answered set stays within the allowed error rate (most coverage at that risk)."""
    best = None
    for r in risk_coverage(confidences, correct):
        if r["risk"] <= max_risk:
            best = r
    return best or {"threshold": float("inf"), "coverage": 0.0, "risk": 0.0}


def risk_coverage_svg(curves):
    """curves: {name: risk_coverage rows}. Up to four methods in the project colours."""
    cols = [BLUE, YELLOW, GREEN, RED]
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="460" height="320" font-family="sans-serif" '
             'font-size="11"><line x1="50" y1="270" x2="430" y2="270" stroke="#333"/><line x1="50" y1="20" x2="50" '
             'y2="270" stroke="#333"/><text x="200" y="300">coverage</text><text x="5" y="140">risk</text>']
    for j, (name, rows) in enumerate(curves.items()):
        pts = " ".join(f"{50 + 380 * r['coverage']:.1f},{270 - 250 * r['risk']:.1f}" for r in rows)
        col = cols[j % 4]
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2"/>'
                     f'<text x="330" y="{35 + 16 * j}" fill="{col}">{name}</text>')
    return "\n".join(parts + ["</svg>"])


# ---- API for other agents ----
def handle(index, request):
    """{"query": "...", "lang": "tur", "k": 3, "threshold": 0.25} -> answer JSON."""
    q, lang = request.get("query", ""), request.get("lang", "tur")
    if not q or lang not in ALL | {"en", "ur"}:
        return {"error": "query and a supported lang are required", "languages": sorted(ALL)}
    return answer(index, q, lang if lang in ALL else "tur", request.get("threshold", 0.25), request.get("k", 3))


def serve(index, host="127.0.0.1", port=8795):
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            out = json.dumps(handle(index, body), ensure_ascii=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    HTTPServer((host, port), H).serve_forever()
