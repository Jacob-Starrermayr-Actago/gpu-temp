# /// script
# requires-python = ">=3.10"
# dependencies = ["pyarrow"]
# ///
"""Lädt die deutschen Testdaten nach data/. Lokal ausführen: uv run prepare_data.py

Eigene Daten: Ordner data/<name>/ mit zwei Dateien anlegen, sie werden automatisch mitgetestet:
  corpus.jsonl   {"id": "d1", "text": "..."}
  queries.jsonl  {"id": "q1", "text": "...", "relevant": ["d1"]}
"""
import io
import json
import pathlib
import urllib.request

import pyarrow as pa
import pyarrow.parquet as pq

HF = "https://huggingface.co/datasets/"
DPR = "mteb/GermanDPR/resolve/64a4860e55ba6d8fcb923d5306d08e08b1c72794/"
QUAD = "mteb/germanquad-retrieval/resolve/9af36714ebd9bba5235c4b9862779adaddbfae52/"
QUAD_QRELS = "mteb/germanquad-retrieval-qrels/resolve/ed232776ce5d736028c1da18e81ab7048969f369/"


def fetch(path):
    with urllib.request.urlopen(HF + path) as r:
        buf = io.BytesIO(r.read())
    table = pq.read_table(buf) if path.endswith(".parquet") else pa.ipc.open_stream(buf).read_all()
    return table.to_pylist()


def rid(row):
    return row.get("_id") or row["id"]


def write(name, corpus, queries, qrels):
    relevant = {}
    for r in qrels:
        if float(r["score"]) > 0:
            relevant.setdefault(r["query-id"], []).append(r["corpus-id"])
    out = pathlib.Path(__file__).parent / "data" / name
    out.mkdir(parents=True, exist_ok=True)
    docs = [{"id": rid(r), "text": "\n".join(filter(None, [r.get("title"), r["text"]]))} for r in corpus]
    ids = {d["id"] for d in docs}
    qs = [{"id": rid(r), "text": r["text"], "relevant": relevant[rid(r)]} for r in queries if rid(r) in relevant]
    missing = [q["id"] for q in qs if not set(q["relevant"]) <= ids]
    assert not missing, f"{name}: {len(missing)} Fragen verweisen auf fehlende Dokumente"
    for fname, rows in (("corpus.jsonl", docs), ("queries.jsonl", qs)):
        with open(out / fname, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"{name}: {len(docs)} Dokumente, {len(qs)} Fragen")


write("germandpr", *(fetch(f"{DPR}{p}/test-00000-of-00001.parquet") for p in ("corpus", "queries", "qrels")))
write(
    "germanquad",
    fetch(QUAD + "corpus/data-00000-of-00001.arrow"),
    fetch(QUAD + "queries/data-00000-of-00001.arrow"),
    fetch(QUAD_QRELS + "test/data-00000-of-00001.arrow"),
)
