# -*- coding: utf-8 -*-
"""
merge_lexicons_simple.py — объединяет несколько JSON-лексиконов в один merged.json.
Требования к входу:
  • корректный JSON без комментариев/«хвостовых» запятых;
  • верхний уровень — словарь; нас интересуют ТОЛЬКО ключи вида <|...|>;
  • внутри каждого такого ключа: { "термин": ["форма1", "форма2", ...], ... }.
Результат:
  {
    "__sources__": [ ... ],
    "__stats__": { ... },
    "<|emotion|>": { "термин": ["формы", ...], ... },
    ...
  }
"""

from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path
from typing import Dict, List

TAG_RE = re.compile(r"^<\|[^|]+?\|>$")

def looks_like_tag(s: str) -> bool:
    return isinstance(s, str) and bool(TAG_RE.match(s))

def dedup_preserve_order(items: List[str]) -> List[str]:
    seen = set(); out = []
    for x in items:
        if isinstance(x, str):
            x2 = x.strip()
            if x2 and x2 not in seen:
                seen.add(x2); out.append(x2)
    return out

def merge_files(inputs: List[Path]) -> Dict[str, Dict[str, List[str]]]:
    merged: Dict[str, Dict[str, List[str]]] = {}
    for p in inputs:
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            continue
        for tag, bucket in data.items():
            if not (looks_like_tag(tag) and isinstance(bucket, dict)):
                continue
            dst_bucket = merged.setdefault(tag, {})
            for term, forms in bucket.items():
                if not (isinstance(term, str) and isinstance(forms, list)):
                    continue
                acc = dst_bucket.setdefault(term, [])
                # просто добавляем, потом дедуп
                acc.extend([f for f in forms if isinstance(f, str)])
    # дедуп форм
    for tag, bucket in merged.items():
        for term, forms in list(bucket.items()):
            bucket[term] = dedup_preserve_order(forms)
    return merged

def main():
    ap = argparse.ArgumentParser(
        description="Объединить несколько JSON-лексиконов (только ключи <|...|>) в один merged.json."
    )
    ap.add_argument("output", type=Path, help="Путь к merged.json")
    ap.add_argument("inputs", nargs="+", type=Path, help="Список входных JSON-файлов")
    ap.add_argument("--pretty", action="store_true", help="Форматировать JSON (indent=2)")
    args = ap.parse_args()

    merged = merge_files(args.inputs)

    stats = {
        "tags": {tag: len(bucket) for tag, bucket in merged.items()},
        "total_tags": len(merged),
        "total_terms": sum(len(bucket) for bucket in merged.values()),
    }
    out_obj = {"__sources__": [str(p) for p in args.inputs], "__stats__": stats}
    out_obj.update(merged)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        json.dump(out_obj, fh, ensure_ascii=False, indent=2 if args.pretty else None)

    print(f"✓ merged → {args.output}")
    for tag, n in sorted(stats["tags"].items()):
        print(f"  {tag}: {n} терминов")
    print(f"  итого тегов: {stats['total_tags']}, итого терминов: {stats['total_terms']}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
