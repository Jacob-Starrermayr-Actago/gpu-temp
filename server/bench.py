"""Vergleicht Embedding-Varianten: Suchqualitaet, Aehnlichkeit zu BF16 und Tempo.

  python bench.py run <variante>   Vektoren und Tempo gegen den laufenden Server messen
  python bench.py report           alle fertigen Varianten auswerten, gegen bf16, falls das auch gemessen ist
"""
import base64
import http.client
import json
import os
import pathlib
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = pathlib.Path(__file__).parent
DATA = pathlib.Path(os.environ.get("DATA_DIR", HERE.parent / "data"))
OUT = pathlib.Path(os.environ.get("OUT_DIR", HERE / "out"))
HOST, PORT = "127.0.0.1", int(os.environ.get("PORT", 8000))
PREFIX = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
BATCH, WORKERS = 16, 16
DIMS = (1024, 4096)  # 1024 ist das Grundrezept
_local = threading.local()


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def datasets():
    return sorted(p.parent for p in DATA.glob("*/queries.jsonl"))


def request(texts):
    if not hasattr(_local, "conn"):
        _local.conn = http.client.HTTPConnection(HOST, PORT, timeout=600)
    body = json.dumps({"model": "emb", "input": texts, "encoding_format": "base64"})
    _local.conn.request("POST", "/v1/embeddings", body, {"Content-Type": "application/json"})
    resp = _local.conn.getresponse()
    raw = resp.read()
    if resp.status != 200:
        raise RuntimeError(f"HTTP {resp.status}: {raw[:500]!r}")
    j = json.loads(raw)
    rows = sorted(j["data"], key=lambda r: r["index"])
    vecs = np.stack([np.frombuffer(base64.b64decode(r["embedding"]), dtype="<f4") for r in rows])
    return vecs, j["usage"]["prompt_tokens"]


def embed(texts, batch=BATCH, workers=WORKERS):
    """Vektoren in Eingabereihenfolge, Tokenzahl und Dauer."""
    chunks = [texts[i : i + batch] for i in range(0, len(texts), batch)]
    start = time.perf_counter()
    with ThreadPoolExecutor(workers) as pool:
        parts = list(pool.map(request, chunks))
    secs = time.perf_counter() - start
    return np.concatenate([p[0] for p in parts]), sum(p[1] for p in parts), secs


def long_texts(docs, chars=10_000, count=200):
    """Lange, unterschiedliche Texte aus aneinandergehaengten Passagen."""
    texts, i = [], 0
    for _ in range(count):
        parts, size = [], 0
        while size < chars:
            parts.append(docs[i % len(docs)])
            size += len(parts[-1])
            i += 1
        texts.append("\n\n".join(parts))
    return texts


def run(name):
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    sets = datasets()
    if not sets:
        sys.exit(f"Keine Daten in {DATA}")
    docs = {s.name: [d["text"] for d in read(s / "corpus.jsonl")] for s in sets}
    biggest = max(docs, key=lambda k: len(docs[k]))
    embed(docs[biggest][:256])  # aufwaermen, wird nicht gemessen

    speed = {}
    for s in sets:
        dvec, tokens, secs = embed(docs[s.name])
        qvec, _, _ = embed([PREFIX + q["text"] for q in read(s / "queries.jsonl")])
        np.save(out / f"{s.name}.docs.npy", dvec)
        np.save(out / f"{s.name}.queries.npy", qvec)
        if s.name == biggest:
            speed["kurz"] = {"tok_s": tokens / secs, "tok_pro_text": tokens / len(dvec)}
        print(f"  {s.name}: {len(dvec)} Dokumente, {tokens} Token in {secs:.1f}s", flush=True)

    texts = long_texts(docs[biggest])
    _, tokens, secs = embed(texts, batch=1, workers=32)
    speed["lang"] = {"tok_s": tokens / secs, "tok_pro_text": tokens / len(texts)}

    lat = []
    for q in read(sets[0] / "queries.jsonl")[:100]:
        t = time.perf_counter()
        request([PREFIX + q["text"]])
        lat.append((time.perf_counter() - t) * 1000)
    speed["anfrage_ms_p50"] = float(np.median(lat))
    (out / "result.json").write_text(json.dumps(speed, indent=2))  # zuletzt: markiert "fertig"
    print(f"  Tempo: {json.dumps(speed)}", flush=True)


def norm(x, dim):
    x = x[:, :dim].astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def score(qvec, dvec, relevant):
    """nDCG@10, Treffer auf Platz 1 und Treffer in den Top 10, je Frage."""
    k = min(10, len(dvec))
    rows = []
    for start in range(0, len(qvec), 256):
        sims = qvec[start : start + 256] @ dvec.T
        top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(sims, top, axis=1), axis=1)
        for i, ranked in enumerate(np.take_along_axis(top, order, axis=1)):
            rel = relevant[start + i]
            hits = np.array([d in rel for d in ranked], dtype=float)
            disc = 1 / np.log2(np.arange(2, k + 2))
            ideal = disc[: min(len(rel), k)].sum()
            rows.append(((hits * disc).sum() / ideal, hits[0], hits.max()))
    return np.array(rows)


def interval(delta, n=2000):
    rng = np.random.default_rng(0)
    means = [delta[rng.integers(0, len(delta), len(delta))].mean() for _ in range(n)]
    return np.percentile(means, [2.5, 97.5])


def report():
    names = sorted((p.parent.name for p in OUT.glob("*/result.json")), key=lambda n: (n != "bf16", n))
    if not names:
        sys.exit("Noch nichts gemessen")
    ref = names[0] == "bf16"
    speed = {n: json.loads((OUT / n / "result.json").read_text()) for n in names}

    print("# Vergleich Qwen3-Embedding-8B\n")
    print("Prozentwerte, Differenz in Punkten zu bf16 mit 95-%-Intervall. Schliesst das Intervall 0 ein, "
          "ist kein Unterschied nachweisbar.\n" if ref else "Prozentwerte, ohne Vergleich zum Original (bf16).\n")
    for s in datasets():
        if not (OUT / names[0] / f"{s.name}.docs.npy").exists():
            continue
        ids = {d["id"]: i for i, d in enumerate(read(s / "corpus.jsonl"))}
        relevant = [{ids[r] for r in q["relevant"]} for q in read(s / "queries.jsonl")]
        vecs = {n: [np.load(OUT / n / f"{s.name}.{k}.npy") for k in ("queries", "docs")] for n in names}
        for dim in DIMS:
            print(f"## {s.name}, {dim} Dimensionen ({len(relevant)} Fragen, {len(ids)} Dokumente)\n")
            print("| Variante | nDCG@10 | Differenz | Platz 1 | Top 10 | Kosinus zu bf16 (Mittel / schlechteste 1 %) "
                  "| Fragen gegen bf16-Index |")
            print("|---|---|---|---|---|---|---|")
            if ref:
                bq, bd = (norm(v, dim) for v in vecs["bf16"])
                base = score(bq, bd, relevant)
            for n in names:
                q, d = (norm(v, dim) for v in vecs[n])
                res = score(q, d, relevant)
                m = res.mean(axis=0) * 100
                if not ref:
                    diff, mixed, cos_txt = "-", "-", "-"
                elif n == "bf16":
                    diff, mixed, cos_txt = "Referenz", "-", "1"
                else:
                    delta = (res[:, 0] - base[:, 0]) * 100
                    lo, hi = interval(delta)
                    diff = f"{delta.mean():+.2f} ({lo:+.2f} bis {hi:+.2f})"
                    mixed = f"{score(q, bd, relevant)[:, 0].mean() * 100:.2f}"
                    cos = (d * bd).sum(axis=1)
                    cos_txt = f"{cos.mean():.4f} / {np.percentile(cos, 1):.4f}"
                print(f"| {n} | {m[0]:.2f} | {diff} | {m[1]:.1f} | {m[2]:.1f} | {cos_txt} | {mixed} |")
            print()

    b = speed[names[0]]
    print("## Tempo\n")
    print(f"Kurz = ca. {b['kurz']['tok_pro_text']:.0f} Token pro Text, lang = ca. {b['lang']['tok_pro_text']:.0f}.\n")
    print("| Variante | Token/s kurz | Token/s lang | Einzelanfrage |")
    print("|---|---|---|---|")
    for n in names:
        cells = [f"{speed[n][k]['tok_s']:,.0f}" + (f" ({speed[n][k]['tok_s'] / b[k]['tok_s']:.2f}x)" if ref else "") for k in ("kurz", "lang")]
        print(f"| {n} | {cells[0]} | {cells[1]} | {speed[n]['anfrage_ms_p50']:.1f} ms |")


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"] and len(sys.argv) == 3:
        run(sys.argv[2])
    elif sys.argv[1:] == ["report"]:
        report()
    else:
        sys.exit(__doc__)
