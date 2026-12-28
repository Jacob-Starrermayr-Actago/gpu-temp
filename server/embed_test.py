# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy==2.3.5"]
# ///
"""Vergleicht Embedding-Modelle auf einem eigenen Korpus: alles einbetten, exakt suchen, auszaehlen.

  python embed_test.py einbetten <name>   alle Texte und Fragen (macht nach einem Abbruch weiter)
  python embed_test.py tempo <name>       Token/s bei Volllast und Dauer einer einzelnen Frage
  python embed_test.py suche <name>       je Frage die naechsten 600 Texte, braucht keine GPU
  python embed_test.py fragen <name>      nur die Fragen noch einmal, ohne Anweisung und mit anderen (Sekunden)
  python embed_test.py bericht            alle Modelle vergleichen, braucht keine GPU

"suche <name> --anweisung ohne" sucht mit diesen Fragen in denselben Textvektoren: Vor Texten steht nie eine Anweisung.

Korpus in workspace/korpus (nicht im Git), je eine JSON-Zeile pro Eintrag:
  texte.jsonl.gz    ["Gebiet", "Text"], nach Gebiet sortiert, die Zeilennummer ab 0 ist die Nummer des Textes
  fragen.jsonl.gz   {"satz", "id", "gebiet", "frage", "quelle": Nummer, "worte": [Nummern der Wortsuche in Reihenfolge]}

Gesucht wird exakt, also ohne den Verlust eines Index: Unterschiede kommen nur vom Modell.
Die Ergebnisse liegen bewusst nicht in out/: Von dort gingen sie mit den Logs in einen oeffentlichen PR.
"""
import argparse
import base64
import gzip
import http.client
import itertools
import json
import math
import os
import pathlib
import subprocess
import threading
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
KORPUS = pathlib.Path(os.environ.get("KORPUS", HERE.parent / "workspace" / "korpus"))
OUT = pathlib.Path(os.environ.get("EMBTEST_OUT", HERE.parent / "workspace" / "ergebnisse"))
HOST, PORT = "127.0.0.1", int(os.environ.get("PORT", 8000))
PREFIX = ("Instruct: Given a question in German, retrieve passages from German laws, court decisions and "
          "municipal documents that answer it\nQuery:")
# Zum Vergleich. "web" ist der Satz aus der Modellkarte. Weitere stehen in korpus/anweisungen.json: {"name": "Satz"}
ANWEISUNGEN = {
    "ohne": "",
    "web": "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:",
}
if (KORPUS / "anweisungen.json").exists():
    ANWEISUNGEN |= json.loads((KORPUS / "anweisungen.json").read_text(encoding="utf-8"))
BATCH, WORKERS = 32, 24
TIEFE = 600  # so tief reicht die Mischung mit der Wortsuche bei 200 Kandidaten (3 x 200)
KANDIDATEN = (20, 40, 60, 80, 100, 150, 200)
_local = threading.local()


def read(name):
    with gzip.open(KORPUS / name, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def request(texts):
    """Vektoren in voller Groesse und Tokenzahl, bei Fehlern bis zu 5 Versuche."""
    body = json.dumps({"model": "emb", "input": texts, "encoding_format": "base64"})
    for attempt in range(5):
        if attempt:
            time.sleep(2 ** attempt)
        try:
            if getattr(_local, "conn", None) is None:
                _local.conn = http.client.HTTPConnection(HOST, PORT, timeout=300)
            _local.conn.request("POST", "/v1/embeddings", body, {"Content-Type": "application/json"})
            resp = _local.conn.getresponse()
            raw = resp.read()
        except (OSError, http.client.HTTPException) as e:
            _local.conn = None
            error = repr(e)
            continue
        if resp.status == 200:
            r = json.loads(raw)
            rows = sorted(r["data"], key=lambda x: x["index"])
            return (np.stack([np.frombuffer(base64.b64decode(x["embedding"]), "<f4") for x in rows]),
                    r["usage"]["prompt_tokens"])
        error = f"HTTP {resp.status}: {raw[:300]!r}"
        if 400 <= resp.status < 500 and resp.status != 429:
            break
    raise SystemExit(f"Embedding fehlgeschlagen: {error}")


class Gpu(threading.Thread):
    """Mittlere Auslastung und Leistung waehrend einer Messung. Unter 90 % bremst nicht die Karte."""

    def __init__(self):
        super().__init__(daemon=True)
        self.rows, self.stop = [], threading.Event()

    def run(self):
        while not self.stop.wait(2):
            try:
                line = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,power.draw", "--format=csv,noheader,nounits"],
                                      capture_output=True, text=True).stdout
                self.rows.append([float(x) for x in line.split(",")])
            except (OSError, ValueError):
                return

    def mean(self):
        self.stop.set()
        self.join()
        return [round(x) for x in np.mean(self.rows, axis=0)] if self.rows else [None, None]


def save(name, **values):
    path = OUT / f"tempo-{name}.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    path.write_text(json.dumps({**old, **values}, indent=2), encoding="utf-8")


def fragen_einbetten(name, prefix):
    questions = read("fragen.jsonl.gz")
    vectors = np.concatenate([request([prefix + q["frage"] for q in questions[i : i + BATCH]])[0]
                              for i in range(0, len(questions), BATCH)])
    np.save(OUT / f"fragen-{name}.npy", vectors)
    return vectors


def einbetten(name):
    OUT.mkdir(parents=True, exist_ok=True)
    texts = [t for _, t in read("texte.jsonl.gz")]
    vectors = fragen_einbetten(name, PREFIX)
    dim = vectors.shape[1]

    path, log = OUT / f"vektoren-{name}.f32", OUT / f"fertig-{name}.txt"
    shape = (len(texts), dim)
    if not (path.exists() and path.stat().st_size == 4 * len(texts) * dim):
        log.unlink(missing_ok=True)
        np.memmap(path, "<f4", "w+", shape=shape).flush()
    target = np.memmap(path, "<f4", "r+", shape=shape)
    done = {int(x) for x in log.read_text().split()} if log.exists() else set()
    blocks = [b for b in range(math.ceil(len(texts) / BATCH)) if b not in done]
    # Gemischt statt nach Gebiet, damit das Tempo von Anfang an fuer den ganzen Korpus gilt.
    np.random.default_rng(1).shuffle(blocks)
    print(f"{name}: {len(texts)} Texte mit {dim} Dimensionen, {len(done)} von {len(done) + len(blocks)} Paketen fertig", flush=True)
    if not blocks:
        return

    def one(b):
        part = texts[b * BATCH : (b + 1) * BATCH]
        vecs, tokens = request(part)
        target[b * BATCH : b * BATCH + len(part)] = vecs
        return b, len(part), tokens

    gpu, start, shown, count, tokens = Gpu(), time.perf_counter(), time.perf_counter(), 0, 0
    gpu.start()
    open_blocks, finished = iter(blocks), []

    def flush():
        target.flush()  # erst die Vektoren sichern, dann das Paket als fertig merken
        with log.open("a") as f:
            f.write("".join(f"{b}\n" for b in finished))
        finished.clear()

    with ThreadPoolExecutor(WORKERS) as pool:
        pending = {pool.submit(one, b) for b in itertools.islice(open_blocks, WORKERS * 2)}
        try:
            while pending:
                ready, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in ready:
                    b, n, t = future.result()
                    finished.append(b)
                    count += n
                    tokens += t
                pending |= {pool.submit(one, b) for b in itertools.islice(open_blocks, len(ready))}
                now = time.perf_counter()
                if now - shown > 30:
                    shown = now
                    flush()
                    left = (len(blocks) * BATCH - count) / count * (now - start) / 60
                    print(f"  {count} Texte, {tokens / (now - start):.0f} Token/s, noch {left:.0f} min", flush=True)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        finally:
            flush()
    secs = time.perf_counter() - start
    if not np.isfinite(target[:: max(1, len(texts) // 5000)]).all() or not (np.abs(target[:, 0]) + np.abs(target[:, 1]) > 0).all():
        raise SystemExit("Leere oder ungueltige Vektoren, bitte nicht auswerten")
    load, watt = gpu.mean()
    save(name, korpus={"texte": count, "tokens": tokens, "sekunden": round(secs), "tok_s": round(tokens / secs), "gpu": load, "watt": watt})
    print(f"  fertig: {tokens / secs:.0f} Token/s, GPU {load} %, {watt} W", flush=True)


def tempo(name, seconds):
    OUT.mkdir(parents=True, exist_ok=True)
    texts, questions = [t for _, t in read("texte.jsonl.gz")], read("fragen.jsonl.gz")
    rng = np.random.default_rng(2)
    order, ask = rng.permutation(len(texts)), [questions[i]["frage"] for i in rng.permutation(len(questions))[:220]]
    lock, blocks, tokens = threading.Lock(), itertools.count(), [0]
    warm = time.perf_counter() + 10
    end = warm + seconds

    def user(_):
        while time.perf_counter() < end:
            with lock:
                b = next(blocks)
            t = request([texts[i] for i in np.take(order, range(b * BATCH, (b + 1) * BATCH), mode="wrap")])[1]
            if warm < time.perf_counter() < end:
                with lock:
                    tokens[0] += t

    gpu = Gpu()
    gpu.start()
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(user, range(WORKERS)))
    load, watt = gpu.mean()
    times = []
    for q in ask:
        t = time.perf_counter()
        request([PREFIX + q])
        times.append(1000 * (time.perf_counter() - t))
    p50, p95 = np.percentile(times[20:], [50, 95])
    save(name, volllast={"tok_s": round(tokens[0] / seconds), "gpu": load, "watt": watt},
         frage={"p50_ms": round(p50, 1), "p95_ms": round(p95, 1)})
    print(f"{name}: {tokens[0] / seconds:.0f} Token/s, GPU {load} %, {watt} W, eine Frage {p50:.1f} ms (p95 {p95:.1f})", flush=True)


def suche(base, dims, instruction=None):
    questions, areas = read("fragen.jsonl.gz"), np.array([a for a, _ in read("texte.jsonl.gz")])
    name = f"{base}-{instruction}" if instruction else base
    ask, path = np.load(OUT / f"fragen-{name}.npy"), OUT / f"vektoren-{base}.f32"
    if path.exists():
        dim = path.stat().st_size // 4 // len(areas)
        vectors = np.memmap(path, "<f4", "r", shape=(len(areas), dim))
    else:  # ohne die vollen Vektoren reichen die gekuerzten
        dim = 1024
        vectors = np.memmap(OUT / f"kurz-{base}-1024.f16", "<f2", "r", shape=(len(areas), dim))
    ask = ask[:, :dim]
    for dim in [d for d in dims if d <= ask.shape[1]] or [ask.shape[1]]:
        cut = lambda m: (lambda x: x / np.linalg.norm(x, axis=1, keepdims=True))(np.asarray(m[:, :dim], np.float32))
        hits = np.full((len(questions), TIEFE), -1, np.int32)
        for area in np.unique(areas):
            rows, wer = np.flatnonzero(areas == area), np.array([i for i, q in enumerate(questions) if q["gebiet"] == area])
            if not len(wer):
                continue
            assert rows[-1] - rows[0] + 1 == len(rows), "Texte muessen nach Gebiet sortiert sein"
            q, best, wo = cut(ask[wer]), np.empty((len(wer), 0), np.float32), np.empty((len(wer), 0), np.int64)
            for start in range(rows[0], rows[-1] + 1, 50_000):
                part = cut(vectors[start : min(start + 50_000, rows[-1] + 1)])
                best = np.hstack([best, q @ part.T])
                wo = np.hstack([wo, np.broadcast_to(np.arange(start, start + len(part)), (len(wer), len(part)))])
                if best.shape[1] > TIEFE:
                    top = np.argpartition(-best, TIEFE - 1, axis=1)[:, :TIEFE]
                    best, wo = np.take_along_axis(best, top, 1), np.take_along_axis(wo, top, 1)
            order = np.lexsort((wo, -best), axis=1)  # gleiche Texte stehen bei jedem Modell in derselben Reihenfolge
            hits[wer, : order.shape[1]] = np.take_along_axis(wo, order, 1)
        np.save(OUT / f"treffer-{name}-{dim}.npy", hits)
        if dim == 1024 < ask.shape[1] and not instruction:  # klein genug zum Mitnehmen, damit laesst sich spaeter ohne GPU ein Index bauen
            with (OUT / f"kurz-{name}-1024.f16").open("wb") as f:
                for start in range(0, len(areas), 50_000):
                    f.write(cut(vectors[start : start + 50_000]).astype("<f2").tobytes())
        print(f"{name}, {dim} Dimensionen: gesucht", flush=True)


def mcnemar(a, b):
    """Zweiseitiger exakter Test: Wie oft trifft nur a, wie oft nur b, und wie wahrscheinlich waere das bei Zufall."""
    only_a, only_b = int((a & ~b).sum()), int((b & ~a).sum())
    n = only_a + only_b
    return only_a, only_b, min(1.0, 2 * sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n) if n else 1.0


def mischen(vektor, worte, pool, n):
    """Vektor- und Wortsuche zusammen, Kehrwert der Raenge mit k = 60 (RRF)."""
    score = defaultdict(float)
    for liste in (vektor[:pool], worte[:pool]):
        for rang, i in enumerate(liste, 1):
            score[i] += 1 / (60 + rang)
    return sorted(score, key=lambda i: -score[i])[:n]


def table(head, rows):
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in [head, ["---"] * len(head), *rows]) + "\n"


def bericht():
    questions = read("fragen.jsonl.gz")
    source = np.array([q["quelle"] for q in questions])
    sets, areas = np.array([q["satz"] for q in questions]), np.array([q["gebiet"] for q in questions])
    place = lambda liste, i: next((r for r, x in enumerate(liste, 1) if x == source[i]), 0)  # 0 = nicht dabei
    vec, cand = {}, {}
    for path in sorted(OUT.glob("treffer-*.npy")):
        name, hits = path.stem.removeprefix("treffer-"), np.load(path)
        assert len(hits) == len(questions), path
        found = hits == source[:, None]
        vec[name] = np.where(found.any(1), found.argmax(1) + 1, 0)
        lists = hits.tolist()
        cand[name] = {n: np.array([place(mischen([x for x in lists[i] if x >= 0], q["worte"], max(3 * n, 30), n), i)
                                   for i, q in enumerate(questions)]) for n in (40, *(k for k in KANDIDATEN if k != 40))}
        rows = defaultdict(list)  # fuer das Dashboard, im selben Format wie seine Suchtests
        for i, q in enumerate(questions):
            c, v = int(cand[name][40][i]) or None, int(vec[name][i])
            rows[q["satz"]].append([q["id"], q["gebiet"], c, c, 0, v if 0 < v <= 60 else None,
                                    place(q["worte"][:60], i) or None, None, 0, None, None, None])
        (OUT / f"raenge-{name}.json").write_text(json.dumps(rows), encoding="utf-8")
    if not vec:
        raise SystemExit(f"Noch keine Treffer in {OUT}")

    names, out = list(vec), ["# Embedding-Modelle im Vergleich\n\nExakte Suche im Gebiet der Frage, Anteil der Fragen in Prozent, "
                             "deren Ursprungstext gefunden wird.\n"]
    pct = lambda x: f"{100 * x.mean():.1f}"
    top = lambda n, k: (vec[n] > 0) & (vec[n] <= k)
    for s in np.unique(sets):
        m = sets == s
        out.append(f"## {s}, {m.sum()} Fragen\n\n" + table(
            ["Modell", "Platz 1", "Top 5", "Top 10", "Top 60", *(f"unter {k} Kandidaten" for k in KANDIDATEN)],
            [[n, *(pct(top(n, k)[m]) for k in (1, 5, 10, 60)), *(pct(cand[n][k][m] > 0) for k in KANDIDATEN)] for n in names]))
        out.append("Top 10 je Gebiet:\n\n" + table(
            ["Modell", *(f"{a} ({(m & (areas == a)).sum()})" for a in np.unique(areas))],
            [[n, *(pct(top(n, 10)[m & (areas == a)]) for a in np.unique(areas))] for n in names]))
    rows = []
    for a, b in itertools.combinations(names, 2):
        for label, x, y in (("Top 10", top(a, 10), top(b, 10)), *((f"{k} Kandidaten", cand[a][k] > 0, cand[b][k] > 0) for k in (40, 100))):
            for s in np.unique(sets):
                only_a, only_b, p = mcnemar(x[sets == s], y[sets == s])
                rows.append([f"{a} / {b}", label, s, f"{100 * (only_a - only_b) / (sets == s).sum():+.1f}", only_a, only_b, f"{p:.3f}"])
    if rows:
        out.append("## A gegen B\n\nAb p < 0.05 ist der Unterschied kein Zufall.\n\n"
                   + table(["A / B", "Mass", "Satz", "Unterschied in Punkten", "nur A trifft", "nur B trifft", "p"], rows))
    speed = []
    for path in sorted(OUT.glob("tempo-*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        full, ask, whole = d.get("volllast", {}), d.get("frage", {}), d.get("korpus", {})
        speed.append([path.stem.removeprefix("tempo-"), full.get("tok_s", ""), full.get("gpu", ""), full.get("watt", ""),
                      ask.get("p50_ms", ""), ask.get("p95_ms", ""), whole.get("tok_s", ""), whole.get("sekunden", "")])
    if speed:
        out.append("## Tempo\n\nUnter 90 % Auslastung bremst nicht die Karte, sondern das Zerlegen der Texte auf der CPU.\n\n"
                   + table(["Modell", "Token/s", "GPU %", "Watt", "eine Frage ms", "p95 ms", "Token/s ganzer Korpus", "Sekunden"], speed))
    (OUT / "bericht.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("einbetten").add_argument("name")
    p = sub.add_parser("tempo")
    p.add_argument("name")
    p.add_argument("--sekunden", type=float, default=45)
    p = sub.add_parser("suche")
    p.add_argument("name")
    p.add_argument("--dims", type=lambda s: [int(x) for x in s.split(",")], default=[1024, 2560])
    p.add_argument("--anweisung", choices=ANWEISUNGEN)
    sub.add_parser("fragen").add_argument("name")
    sub.add_parser("bericht")
    a = ap.parse_args()
    if a.cmd == "einbetten":
        einbetten(a.name)
    elif a.cmd == "tempo":
        tempo(a.name, a.sekunden)
    elif a.cmd == "suche":
        suche(a.name, [1024] if a.anweisung else a.dims, a.anweisung)
    elif a.cmd == "fragen":
        for kind, prefix in ANWEISUNGEN.items():
            fragen_einbetten(f"{a.name}-{kind}", prefix)
        print(f"{a.name}: Fragen mit {len(ANWEISUNGEN)} anderen Anweisungen eingebettet", flush=True)
    else:
        bericht()


if __name__ == "__main__":
    main()
