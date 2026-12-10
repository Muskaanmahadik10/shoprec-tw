"""Text handling for bilingual (zh-TW / English) search.

* ``normalize``: the matching key that both the BM25 index and every query go through. It folds full-width to
  half-width (NFKC), case, and Traditional to Simplified characters (OpenCC t2s). Folding toward Simplified is the
  safe direction: t2s is (almost) many-to-one, so 臺/檯/台 all become 台 and 燭臺/燭台/烛台 one key. The first version
  folded the other way (s2t) and a unit test caught it rewriting correct Traditional text (托盤 -> 託盤, 後背包 ->
  後揹包), so simplified queries for those products could not match (see docs/ERROR_ANALYSIS.md).
* ``normalize_dense``: what the embedding model sees: NFKC + case, then t2s followed by s2twp (Simplified -> Taiwan
  Traditional, including vocabulary). The Simplified pivot makes every script variant of a query identical, and the
  result is in the same script as the zh-TW titles.
* ``tokenize``: BM25 tokens. Chinese runs become character unigrams + bigrams (no dictionary to drift), Latin runs
  become words (and the joined form of hyphenated words, so "t-light" also matches "tlight").
* ``translate_title``: the rule-based glossary translation that produces the zh-TW catalog titles (see
  docs/DATASET_CARD.md: these are generated, not real Taiwanese listings).
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import opencc

from shoprec import config as C

_T2S = opencc.OpenCC("t2s")
_S2TWP = opencc.OpenCC("s2twp")

CJK = r"㐀-䶿一-鿿豈-﫿"
_RUN = re.compile(rf"[{CJK}]+|[a-z0-9]+(?:['\-][a-z0-9]+)*")


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text or "").lower()
    t = _T2S.convert(t)
    return re.sub(r"\s+", " ", t).strip()


def normalize_dense(text: str) -> str:
    # Pivot through Simplified so every script variant of a query (台燈 / 檯燈 / 台灯) gives the model the same text.
    t = unicodedata.normalize("NFKC", text or "").lower()
    t = _S2TWP.convert(_T2S.convert(t))
    return re.sub(r"\s+", " ", t).strip()


def normalize_lite(text: str) -> str:
    """Lower-case and whitespace only: what a naive index does (used for the normalisation ablation)."""
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def to_simplified(text: str) -> str:
    return _T2S.convert(text)


def tokenize(text: str, normalized: bool = False) -> list[str]:
    t = text if normalized else normalize(text)
    out: list[str] = []
    for run in _RUN.findall(t):
        if "㐀" <= run[0] <= "﫿":
            out.extend(run)
            out.extend(run[i : i + 2] for i in range(len(run) - 1))
        else:
            parts = re.split(r"['\-]", run)
            out.extend(p for p in parts if p)
            if len(parts) > 1:
                out.append("".join(parts))
    return out


def is_cjk(ch: str) -> bool:
    return bool(re.match(rf"[{CJK}]", ch))


def query_language(text: str) -> str:
    """'zh', 'en' or 'mixed', from the scripts present (used for slicing results, not for routing)."""
    t = normalize(text)
    has_zh = any(is_cjk(c) for c in t)
    has_en = bool(re.search(r"[a-z]{2,}", t))
    return "mixed" if has_zh and has_en else ("zh" if has_zh else "en")


# ------------------------------------------------------------------------------------------------------------------
# Glossary translation of the English catalog titles
# ------------------------------------------------------------------------------------------------------------------
GLOSSARY_PATH = C.DATA / "translation" / "glossary_zh_tw.tsv"
STOP = {"OF", "IN", "WITH", "AND", "&", "THE", "A", "FOR", "ON", "TO", "+", "IS", "IT", "OR", "OVER", "AT", "W/", "W"}
_QTY = [
    (re.compile(r"\b(\d+) PIECE\b"), "{}件組"),
    (re.compile(r"\bSET OF (\d+)\b"), "{}入組"),
    (re.compile(r"\bSET/(\d+)\b"), "{}入組"),
    (re.compile(r"\bS/(\d+)\b"), "{}入組"),
    (re.compile(r"\bSET (\d+)\b"), "{}入組"),
    (re.compile(r"\bPACK OF (\d+)\b"), "{}入"),
    (re.compile(r"\bPACK (\d+)\b"), "{}入"),
    (re.compile(r"\bBOX OF (\d+)\b"), "{}入盒裝"),
]
_WORD = re.compile(r"[A-Z0-9][A-Z0-9'\-./]*|&|\+")


@lru_cache(maxsize=1)
def glossary(path: Path = GLOSSARY_PATH) -> dict[tuple[str, ...], str]:
    g: dict[tuple[str, ...], str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#") or line.startswith("en\t"):
            continue
        en, zh = line.split("\t")
        key = tuple(en.strip().upper().split())
        if key in g and g[key] != zh.strip():
            raise ValueError(f"conflicting glossary entries for {en!r}: {g[key]!r} vs {zh!r}")
        g[key] = zh.strip()
    return g


def translate_title(title_en: str) -> tuple[str, float]:
    """Return (zh-TW title, share of content words the glossary covered)."""
    g = glossary()
    maxlen = max(len(k) for k in g)
    t = title_en.upper().replace(",", " ").strip()
    suffix = ""
    for pat, fmt in _QTY:
        m = pat.search(t)
        if m:
            suffix = fmt.format(m.group(1))
            t = (t[: m.start()] + " " + t[m.end() :]).strip()
            break
    words = [w.strip(".") for w in _WORD.findall(t)]
    words = [w for w in words if w]
    pieces: list[str] = []
    covered = content = 0
    i = 0
    while i < len(words):
        for n in range(min(maxlen, len(words) - i), 0, -1):
            key = tuple(words[i : i + n])
            zh = g.get(key)
            if zh is None and n == 1 and key[0].endswith("S"):
                zh = g.get((key[0][:-1],))
            if zh is not None:
                pieces.append(zh)
                covered += n
                content += n
                i += n
                break
        else:
            w = words[i]
            if w not in STOP:
                pieces.append(w)
                content += 1
                if w.isdigit():
                    covered += 1
            i += 1
    if suffix:
        pieces.append(suffix)
    out = ""
    for p in pieces:
        if out and not (is_cjk(out[-1]) and is_cjk(p[0])):
            out += " "
        out += p
    return out, (covered / content if content else 1.0)
