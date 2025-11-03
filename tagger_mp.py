# -*- coding: utf-8 -*-
from __future__ import annotations
import os, json, re, unicodedata
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed

try:
    from tqdm import tqdm
except Exception:
    tqdm = None

# -------- настройки путей --------
BASE_DIR   = Path(r"C:\Experiments\project\corpus\AA")
OUTPUT_DIR = BASE_DIR.parent / "AA_tagged"
MERGED_PATH = Path(__file__).parent / "merged.json"
MASK = "wiki_*.txt"

# -------- приоритеты --------
PRIORITY: Dict[str, int] = {
    "<|emotion|>": 0, "<|intellect|>": 0,
    "<|movement|>": 1, "<|instinct|>": 1,
    "<|emotionclose|>": 2, "<|intellectclose|>": 2,
    "<|instinctclose|>": 3, "<|movementclose|>": 3,
    "<|num|>": 4, "<|math|>": 4,
}
DEFAULT_PRIORITY = 9

# -------- служебные регексы/утилиты --------
SKIP_LINE_BOL = re.compile(r"^\s*(?:<\|doc\|>|<\|title\|>|<\|section\|>|<\|subsection\|>|<\|endofdoc\|>)\b")
TOKEN_RE = re.compile(r"<\|[^|]+?\|>")
WORD_CHARS = re.compile(r"[0-9A-Za-zА-Яа-яЁё\-]")

def normalize_for_match(s: str) -> str:
    x = unicodedata.normalize("NFC", s)
    x = x.replace("ё", "е").replace("Ё", "Е")
    return x.lower()

def is_word_char(ch: str) -> bool:
    return bool(ch and WORD_CHARS.match(ch))

def at_word_boundaries(s: str, start: int, end: int) -> bool:
    left_ok  = (start == 0) or (not is_word_char(s[start - 1]))
    right_ok = (end   == len(s)) or (not is_word_char(s[end]))
    return left_ok and right_ok

def strip_tokens_build_map(raw: str) -> Tuple[str, List[int]]:
    shadow, s2r, i = [], [], 0
    while i < len(raw):
        m = TOKEN_RE.match(raw, i)
        if m:
            i = m.end(); continue
        shadow.append(raw[i]); s2r.append(i); i += 1
    return "".join(shadow), s2r

def map_span_to_raw(s_start: int, s_end: int, s2r: List[int]) -> Tuple[int, int]:
    return s2r[s_start], s2r[s_end - 1] + 1

# -------- числа <|num|> --------
THIN_SPACES = "\u00A0\u2009\u202F"
NUM_CORE = rf"(?:\d{{1,3}}(?:[ {THIN_SPACES}]?\d{{3}})+|\d+)(?:[.,]\d+)?"
NUM_PCT  = r"(?:\s?[%‰])?"
ORD_SFX  = r"(?:-?(?:й|я|е|го|ого|ему|му|ми|х))?"
NUM_RE = re.compile(rf"{NUM_CORE}{NUM_PCT}{ORD_SFX}")

def find_numbers_in_shadow(shadow: str) -> List[Tuple[int, int]]:
    spans = []
    for m in NUM_RE.finditer(shadow):
        s, e = m.span()
        if at_word_boundaries(shadow, s, e):
            spans.append((s, e))
    return spans

# -------- математика <|math|> --------
ROMAN_RE = re.compile(r"(?<!\w)(M{0,4}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{1,3}))(?!\w)", re.IGNORECASE)
UNICODE_FRAC_RE = re.compile(r"[\u00BC-\u00BE\u2150-\u215E]")
SLASH_FRAC_RE   = re.compile(r"(?<!\w)\d+\s*/\s*\d+(?!\w)")
MIXED_FRAC_RE   = re.compile(r"(?<!\w)\d+\s+\d+\s*/\s*\d+(?!\w)")
OPS_RE = re.compile(r"(?<!\w)(?:[+\-±∓×xX*⋅·÷/=<>≤≥≠≈^~]+)(?!\w)")
GREEK_SYM_RE = re.compile(r"(?<!\w)[αβγδΔθλμπΠφΦΩωΣσΤτ](?!\w)")
SUPSUB_RE = re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎]")

def _add_span(spans: List[Tuple[int, int]], s: int, e: int):
    if s < e: spans.append((s, e))

def find_math_in_shadow(shadow: str) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    for m in MIXED_FRAC_RE.finditer(shadow):
        _add_span(spans, *m.span())
    for m in SLASH_FRAC_RE.finditer(shadow):
        _add_span(spans, *m.span())
    for m in UNICODE_FRAC_RE.finditer(shadow):
        _add_span(spans, *m.span())
    for m in ROMAN_RE.finditer(shadow):
        s, e = m.span()
        if e - s >= 2: _add_span(spans, s, e)
    for m in GREEK_SYM_RE.finditer(shadow):
        _add_span(spans, *m.span())
    for m in OPS_RE.finditer(shadow):
        _add_span(spans, *m.span())
    for m in SUPSUB_RE.finditer(shadow):
        _add_span(spans, *m.span())
    return spans

# -------- merged.json → индекс --------
def load_merged(path: Path) -> Dict[str, Dict[str, List[str]]]:
    data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    return {k: v for k, v in data.items() if k.startswith("<|") and k.endswith("|>") and isinstance(v, dict)}

def build_index(merged_path: Path, min_len: int = 3) -> Tuple[List[str], List[List[Tuple[str,int]]]]:
    merged = load_merged(merged_path)
    form2tags: Dict[str, set] = {}
    for tag, bucket in merged.items():
        for term, forms in (bucket.items() if isinstance(bucket, dict) else []):
            if not isinstance(forms, list): continue
            for f in forms:
                if not isinstance(f, str): continue
                fx = f.strip()
                if not fx: continue
                nf = normalize_for_match(fx)
                if len(nf) < min_len:  # отсечь короткие формы
                    continue
                form2tags.setdefault(nf, set()).add(tag)
    forms = list(form2tags.keys())
    tags_per_form: List[List[Tuple[str,int]]] = []
    for f in forms:
        lst = sorted(((t, PRIORITY.get(t, DEFAULT_PRIORITY)) for t in form2tags[f]),
                     key=lambda x: (x[1], x[0]))
        tags_per_form.append(lst)
    return forms, tags_per_form

def insert_nested_tags(s: str, spans: List[Tuple[int,int,str,int]]) -> str:
    opens, closes = {}, {}
    for st, en, tg, pr in spans:
        opens.setdefault(st, []).append((pr, tg))
        closes.setdefault(en, []).append((pr, tg))
    out = []
    for i, ch in enumerate(s):
        if i in opens:
            for pr, tg in sorted(opens[i], key=lambda x: x[0]):
                out.append(tg)
        out.append(ch)
        if i + 1 in closes:
            for pr, tg in sorted(closes[i + 1], key=lambda x: -x[0]):
                out.append(tg)
    if len(s) in closes:
        for pr, tg in sorted(closes[len(s)], key=lambda x: -x[0]):
            out.append(tg)
    return "".join(out)

# -------- NER (Natasha) — инициализация в воркере --------
def init_ner():
    try:
        from natasha import Doc, NewsNER, NewsEmbedding, Segmenter
        return {
            "Doc": Doc,
            "Segmenter": Segmenter(),
            "NER": NewsNER(NewsEmbedding())
        }
    except Exception:
        return None  # если нет наташи — просто не защищаем PER/LOC

def ner_protect_spans(shadow: str, ner) -> List[Tuple[int,int]]:
    if ner is None:
        return []
    doc = ner["Doc"](shadow)
    doc.segment(ner["Segmenter"])
    ner["NER"](doc)
    out = []
    for span in doc.spans:
        if span.type in ("PER", "LOC"):  # имена и страны/локации не размечаем
            s, e = span.start, span.stop
            if 0 <= s < e <= len(shadow):
                out.append((s, e))
    return out

def overlaps(s1:int,e1:int,s2:int,e2:int)->bool:
    return not (e1 <= s2 or e2 <= s1)

def tag_line(line: str, forms: List[str], tags_per_form: List[List[Tuple[str,int]]], ner) -> str:
    if SKIP_LINE_BOL.match(line):
        return line
    src_raw = line
    shadow, s2r = strip_tokens_build_map(line)
    shadow_norm = normalize_for_match(shadow)
    ner_spans = ner_protect_spans(shadow, ner)

    spans: List[Tuple[int,int,str,int]] = []

    # 1) словарные формы
    for wid, w in enumerate(forms):
        pattern = re.compile(rf"\b{re.escape(w)}\b")
        for m in pattern.finditer(shadow_norm):
            s, e = m.start(), m.end()
            if any(overlaps(s, e, ps, pe) for ps, pe in ner_spans):
                continue
            rs, re_ = map_span_to_raw(s, e, s2r)
            for tag, pr in tags_per_form[wid]:
                spans.append((rs, re_, tag, pr))

    # 2) числа
    for s, e in find_numbers_in_shadow(shadow):
        if any(overlaps(s, e, ps, pe) for ps, pe in ner_spans):
            continue
        rs, re_ = map_span_to_raw(s, e, s2r)
        spans.append((rs, re_, "<|num|>", PRIORITY.get("<|num|>", DEFAULT_PRIORITY)))

    # 3) математика
    for s, e in find_math_in_shadow(shadow):
        if any(overlaps(s, e, ps, pe) for ps, pe in ner_spans):
            continue
        rs, re_ = map_span_to_raw(s, e, s2r)
        spans.append((rs, re_, "<|math|>", PRIORITY.get("<|math|>", DEFAULT_PRIORITY)))

    if not spans:
        return src_raw
    return insert_nested_tags(src_raw, spans)

def process_one_file(src: Path, dst: Path, forms: List[str], tags_per_form: List[List[Tuple[str,int]]], position:int=0) -> Tuple[str,int]:
    ner = init_ner()  # инициализируем в процессе
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open("r", encoding="utf-8", errors="replace") as fin:
        total = sum(1 for _ in fin); fin.seek(0)
        iterator = fin if tqdm is None else tqdm(fin, total=total, unit="lines", desc=src.name, dynamic_ncols=True, position=position, leave=False)
        with dst.open("w", encoding="utf-8") as fout:
            for line in iterator:
                fout.write(tag_line(line.rstrip("\n"), forms, tags_per_form, ner) + "\n")
        if tqdm is not None and hasattr(iterator, "close"):
            iterator.close()
    return (src.name, total)

def main(workers: Optional[int] = None):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    forms, tags_per_form = build_index(MERGED_PATH, min_len=3)
    files = sorted(BASE_DIR.glob(MASK))
    if not files:
        raise SystemExit("Нет файлов wiki_*.txt в папке дампа.")
    if workers is None:
        cpu = os.cpu_count() or 2
        workers = min(cpu, 4)
    print(f"Файлов: {len(files)} | Воркеров: {workers}")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        fut2name = {}
        for idx, src in enumerate(files):
            dst = OUTPUT_DIR / src.name
            fut = ex.submit(process_one_file, src, dst, forms, tags_per_form, idx % 10)
            fut2name[fut] = src.name
        for fut in as_completed(fut2name):
            try:
                name, lines = fut.result()
                print(f"✓ {name} ({lines} строк)")
            except Exception as e:
                print(f"✗ Ошибка в {fut2name[fut]}: {e}")
    print("Готово.")

if __name__ == "__main__":
    # Жёстко на 4 ядра (можно менять переменной окружения)
    w = os.getenv("TAGGER_WORKERS")
    main(int(w) if w and w.isdigit() else 4)
