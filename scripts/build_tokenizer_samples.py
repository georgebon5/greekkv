#!/usr/bin/env python
"""Pre-compute tokenizations for the Tokenizer tab (T42).

The planner is a static site — it cannot load multi-hundred-megabyte
HuggingFace tokenizers in the browser. This script runs once on the
author's laptop and writes a tiny JSON snapshot that the static app
loads at page init. Running the real tokenizers per keystroke stays
out of scope for v0.1.x.

Each committed sample carries:
  - id, language ('el' or 'en'), human-readable title, the raw text
  - token counts per tokenizer
  - word count (whitespace-split) so the UI can compute fertility

Usage
-----
::

    python scripts/build_tokenizer_samples.py

The script needs the HF tokenizer repos cached locally (see
``~/.cache/huggingface/hub/models--ilsp--*``). If one is missing it
is skipped with a warning — the committed JSON still ships with
whatever did resolve.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = REPO_ROOT / "planner/public/tokenizer_samples.json"

# Tokenizers to compare. Keep the list short — each entry adds a
# column to the UI table, and the value is the diversity of fertility
# behaviour, not the sheer number of columns.
TOKENIZERS = [
    ("ilsp/Llama-Krikri-8B-Instruct", "Krikri"),
    ("ilsp/Meltemi-7B-Instruct-v1.5", "Meltemi"),
    ("Qwen/Qwen2.5-7B-Instruct", "Qwen2.5"),
    ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "SmolLM2"),
]

# Curated samples. The Greek picks are chosen to span news-style prose,
# everyday speech, idiom, technical jargon, and a short literary
# passage so the fertility story has multiple load-bearing shapes.
# The English picks are intentionally comparable in content so a
# reader can see the Greek-vs-English ratio hold across registers.
SAMPLES: list[dict] = [
    {
        "id": "el-news",
        "language": "el",
        "title": "Greek news lede",
        "text": (
            "Η κυβέρνηση ανακοίνωσε χθες νέα μέτρα για τη στήριξη των μικρών "
            "επιχειρήσεων, εν μέσω έντονων αντιδράσεων από την αντιπολίτευση."
        ),
    },
    {
        "id": "el-everyday",
        "language": "el",
        "title": "Greek everyday speech",
        "text": (
            "Σήμερα το πρωί πήγα για καφέ στην πλατεία και συνάντησα τον "
            "Γιάννη. Μιλήσαμε για τα παιδιά και για τα σχέδια μας το καλοκαίρι."
        ),
    },
    {
        "id": "el-idiom",
        "language": "el",
        "title": "Greek idiomatic phrases",
        "text": (
            "Έχει χάσει τα αυγά και τα καλάθια, αλλά δεν το βάζει κάτω. "
            "Όπως λέει κι ο λαός, ή τα βράκωσε ή την ψώρα σίγουρα."
        ),
    },
    {
        "id": "el-technical",
        "language": "el",
        "title": "Greek technical / ML",
        "text": (
            "Η κβαντοποίηση του KV cache σε 8 bits μειώνει τη χρήση μνήμης "
            "κατά περίπου 50% χωρίς αισθητή απώλεια ποιότητας στα μοντέλα "
            "γλώσσας μεσαίας κλίμακας."
        ),
    },
    {
        "id": "el-literary",
        "language": "el",
        "title": "Greek literary",
        "text": (
            "Το φως έπεφτε πλάγιο στις αυλές της γειτονιάς. Από μακριά "
            "ακουγόταν το κουδούνι της εκκλησίας και τα γαβγίσματα ενός σκύλου."
        ),
    },
    {
        "id": "el-wikipedia",
        "language": "el",
        "title": "Greek Wikipedia-style",
        "text": (
            "Η Αθήνα είναι η πρωτεύουσα και μεγαλύτερη πόλη της Ελλάδας. "
            "Αποτελεί πολιτικό, οικονομικό και πολιτιστικό κέντρο της χώρας "
            "και έχει ιστορία που ξεκινά από την αρχαιότητα."
        ),
    },
    {
        "id": "el-numbers",
        "language": "el",
        "title": "Greek numbers + names",
        "text": (
            "Το 2023, ο Μαρίνος Ουζουνίδης ανέλαβε τεχνικός διευθυντής του "
            "Παναθηναϊκού με συμβόλαιο τριών ετών και ετήσιο κόστος 850.000 ευρώ."
        ),
    },
    # English counterparts.
    {
        "id": "en-news",
        "language": "en",
        "title": "English news lede",
        "text": (
            "The government announced yesterday new measures to support "
            "small businesses, amid heated opposition from the minority party."
        ),
    },
    {
        "id": "en-everyday",
        "language": "en",
        "title": "English everyday speech",
        "text": (
            "This morning I went for coffee at the square and ran into "
            "John. We talked about the kids and our plans for the summer."
        ),
    },
    {
        "id": "en-technical",
        "language": "en",
        "title": "English technical / ML",
        "text": (
            "Quantising the KV cache to 8 bits reduces memory usage by "
            "roughly 50 percent without appreciable quality loss on "
            "mid-scale language models."
        ),
    },
    {
        "id": "en-wikipedia",
        "language": "en",
        "title": "English Wikipedia-style",
        "text": (
            "Athens is the capital and largest city of Greece. It is the "
            "political, economic, and cultural centre of the country and "
            "has a history reaching back to antiquity."
        ),
    },
    {
        "id": "en-numbers",
        "language": "en",
        "title": "English numbers + names",
        "text": (
            "In 2023, Marinos Ouzounidis took over as technical director "
            "of Panathinaikos on a three-year contract worth 850,000 euros per year."
        ),
    },
]


def main() -> int:
    try:
        from transformers import AutoTokenizer  # noqa: PLC0415
    except ImportError as e:
        raise SystemExit(
            "transformers is not installed. Run `pip install transformers`."
        ) from e

    tokenizer_meta: list[dict] = []
    loaded: list[tuple[str, str, object]] = []
    for repo_id, label in TOKENIZERS:
        try:
            tok = AutoTokenizer.from_pretrained(repo_id)
        except Exception as e:  # noqa: BLE001
            print(f"warn: could not load {repo_id} — skipping. {e}", file=sys.stderr)
            continue
        loaded.append((repo_id, label, tok))
        tokenizer_meta.append({"id": repo_id, "label": label})

    if not loaded:
        raise SystemExit("no tokenizers loaded; nothing to write.")

    out_samples: list[dict] = []
    for sample in SAMPLES:
        row = {
            "id": sample["id"],
            "language": sample["language"],
            "title": sample["title"],
            "text": sample["text"],
            "words": len(sample["text"].split()),
            "characters": len(sample["text"]),
            "tokens": {},
        }
        for repo_id, _label, tok in loaded:
            # add_special_tokens=False so BOS/EOS do not inflate the count.
            # Every tokenizer we compare is a BPE/SP byte-level model so
            # the offset-free call is representative of "cache cost".
            ids = tok.encode(sample["text"], add_special_tokens=False)
            row["tokens"][repo_id] = len(ids)
        out_samples.append(row)

    payload = {
        "schema_version": 1,
        "tokenizers": tokenizer_meta,
        "samples": out_samples,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT.relative_to(REPO_ROOT)}  ({len(out_samples)} samples × {len(loaded)} tokenizers)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
