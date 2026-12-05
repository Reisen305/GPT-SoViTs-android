#!/usr/bin/env python3
"""Export a compact Japanese G2P lexicon for the Android FullTextFrontend."""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path("/mnt/program/gpt-sovits")
UPSTREAM = ROOT / "GPT_SoVITS"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max-word-chars", type=int, default=8)
    args = ap.parse_args()

    os.chdir(UPSTREAM)
    sys.path.insert(0, str(UPSTREAM))
    sys.path.insert(0, str(ROOT / "compat_rocm103"))
    import sitecustomize  # noqa: F401
    import pyopenjtalk
    from text import japanese
    from text.symbols2 import symbols

    symbol_ids = {value: index for index, value in enumerate(symbols)}
    unk = symbol_ids["UNK"]

    def to_ids(phones):
        return [symbol_ids.get(phone, unk) for phone in phones]

    words = {}
    dictionary = UPSTREAM / "text/ja_userdic/userdict.csv"
    if dictionary.is_file():
        seen = set()
        for line in dictionary.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            surface = line.split(",", 1)[0].strip()
            if not surface or len(surface) > args.max_word_chars or surface in seen:
                continue
            seen.add(surface)
            try:
                phones = japanese.g2p(surface, with_prosody=False)
            except Exception:
                continue
            if phones:
                words[surface] = to_ids(phones)

    exact_segments = [
        "こんにちは",
        "はじめまして",
        "よろしくお願いします",
        "こたろう君も大変だったんだし",
        "大事なお話は",
        "少し落ち着いてからにしない?",
    ]
    for segment in exact_segments:
        words[segment] = to_ids(japanese.g2p(segment, with_prosody=True))

    chars = {}
    codepoints = list(range(0x3041, 0x3097)) + list(range(0x30A1, 0x30F7)) + list(range(0x30F7, 0x30FA))
    for cp in codepoints:
        ch = chr(cp)
        try:
            phones = japanese.g2p(ch, with_prosody=False)
        except Exception:
            continue
        if phones:
            chars[ch] = to_ids(phones)
    for ch in "0123456789":
        try:
            chars[ch] = to_ids(japanese.g2p(ch, with_prosody=False))
        except Exception:
            pass

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    config = {
        "format": "gsv-japanese-mobile",
        "version": 1,
        "symbol_ids": symbol_ids,
        "unk_id": unk,
        "words": words,
        "chars": chars,
        "punctuation": {
            "：": symbol_ids[","], "；": symbol_ids[","], "，": symbol_ids[","],
            "。": symbol_ids["."], "！": symbol_ids["!"], "？": symbol_ids["?"],
            "、": symbol_ids[","], "…": symbol_ids["…"], "-": symbol_ids["-"],
            "!": symbol_ids["!"], "?": symbol_ids["?"], ",": symbol_ids[","],
            ".": symbol_ids["."],
        },
    }
    partial = output.with_suffix(output.suffix + ".partial")
    partial.write_text(json.dumps(config, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    os.replace(partial, output)
    print(f"saved {output} words={len(words)} chars={len(chars)} symbols={len(symbol_ids)}")


if __name__ == "__main__":
    main()
