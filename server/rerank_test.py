"""Vergleicht Reranker auf eigenen Fragen: Trefferquote je Kandidatenzahl, Schwelle, Tempo unter Last.

  python rerank_test.py werte <name>   alle Paare bewerten lassen (macht nach einem Abbruch weiter)
  python rerank_test.py last <name>    Fragen live, einmal ohne und einmal mit grosser Einbettung nebenher
  python rerank_test.py bericht        alles auswerten, braucht keine GPU

Daten in data/rerank (nicht im Git), je eine JSON-Zeile pro Eintrag:
  texte.jsonl.gz    "Titel — Abschnitt — Text", die Zeilennummer ab 0 ist die Nummer des Textes
  fragen.jsonl.gz   {"id", "satz", "frage", "docs": [Nummern], "quelle": [Nummern], "listen": {"40": [Nummern in Suchreihenfolge]}}
                    Listen wie "4b-40" enthalten die Kandidaten eines anderen Embedding-Modells zum Vergleich.
                    "quelle" sind die Texte, zu denen die Frage gehoert. Der Satz "ohne" enthaelt Fragen, auf die
                    kein Kandidat antwortet, daraus kommt die Schwelle.

Einen anderen Dienst mit derselben Schnittstelle nimmt man mit RERANK_URL, RERANK_MODEL und RERANK_KEY.
Cohere auf AWS Bedrock geht genauso, wenn "bedrock" in der URL vorkommt: Das Modell steht dort in der URL, RERANK_MODEL faellt weg.
Die Ergebnisse liegen in results/rerank und bewusst nicht in out/: Von dort gingen sie mit den Logs in einen oeffentlichen PR.
"""
import argparse
import gzip
import http.client
import json
import math
import os
import pathlib
import random
import subprocess
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
DATA = pathlib.Path(os.environ.get("RERANK_DATA", HERE.parent / "data" / "rerank"))
OUT = pathlib.Path(os.environ.get("RERANK_OUT", HERE.parent / "results" / "rerank"))
RERANK = os.environ.get("RERANK_URL", "http://127.0.0.1:8003/v1/rerank")
EMBED = os.environ.get("EMBED_URL", "http://127.0.0.1:8000/v1/embeddings")
MODEL, KEY = os.environ.get("RERANK_MODEL", "rerank"), os.environ.get("RERANK_KEY")
PREFIX = ("Instruct: Given a question in German, retrieve passages from German laws, court decisions and "
          "municipal documents that answer it\nQuery:")
DOCS_PER_REQUEST = int(os.environ.get("RERANK_DOCS", 100))  # Cohere rechnet je 100 Texte ab, vLLM ist es egal
OHNE = "ohne"
_local = threading.local()


def read(name):
    with gzip.open(DATA / name, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def post(url, body, key=None):
    """Eine Anfrage ueber eine offene Verbindung je Thread, bei Fehlern bis zu 5 Versuche."""
    u = urllib.parse.urlsplit(url)
    if not hasattr(_local, "conns"):
        _local.conns = {}
    headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
    for attempt in range(5):
        if attempt:
            time.sleep(2 ** (attempt - 1))
        try:
            conn = _local.conns.get(u.netloc)
            if conn is None:
                kind = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
                conn = _local.conns[u.netloc] = kind(u.netloc, timeout=300)
            t = time.perf_counter()
            conn.request("POST", u.path, json.dumps(body), headers)
            resp = conn.getresponse()
            raw = resp.read()
            _local.ms = 1000 * (time.perf_counter() - t)  # nur der letzte Versuch, ohne Wartezeit
            if resp.status == 200:
                return json.loads(raw)
            error = f"HTTP {resp.status}: {raw[:300]!r}"
            if 400 <= resp.status < 500 and resp.status != 429:
                raise SystemExit(f"{url}: {error}")
        except (OSError, http.client.HTTPException) as e:
            _local.conns.pop(u.netloc, None)
            error = repr(e)
        print(f"  Versuch {attempt + 1}: {error[:200]}", flush=True)
    raise SystemExit(f"{url}: {error}")


def rerank(question, docs):
    kind = {"api_version": 2} if "bedrock" in RERANK else {"model": MODEL}
    r = post(RERANK, {**kind, "query": question, "documents": docs, "top_n": len(docs)}, KEY)["results"]
    scores = {x["index"]: x["relevance_score"] for x in r}
    if len(scores) != len(docs):
        raise SystemExit(f"{len(docs)} Texte geschickt, {len(scores)} Werte bekommen")
    return [scores[i] for i in range(len(docs))]


def load_scores(name):
    """{(Satz, Id): {Textnummer: Wert}}. Eine halbe letzte Zeile nach einem Abbruch faellt weg."""
    done, path = {}, OUT / f"werte-{name}.jsonl"
    for line in path.open(encoding="utf-8") if path.exists() else ():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        done[r["satz"], r["id"]] = dict(zip(r["docs"], r["werte"]))
    return done


def werte(name, lists, share, workers):
    questions, texts = read("fragen.jsonl.gz"), read("texte.jsonl.gz")
    questions = questions[: math.ceil(len(questions) * share)]  # die Datei ist gemischt, ein Anteil ist also eine Stichprobe
    OUT.mkdir(parents=True, exist_ok=True)
    done = load_scores(name)
    todo = []
    for q in questions:
        docs = q["docs"] if not lists else list(dict.fromkeys(d for k in lists for d in q["listen"].get(k, [])))
        if docs and not set(docs) <= done.get((q["satz"], q["id"]), {}).keys():
            todo.append((q, docs))
    pairs = sum(len(d) for _, d in todo)
    print(f"{name}: {len(done)} Fragen fertig, {len(todo)} offen mit {pairs} Paaren", flush=True)
    lock, start, count, shown = threading.Lock(), time.perf_counter(), 0, time.perf_counter()

    def one(item):
        nonlocal count, shown
        q, docs = item
        scores, ms = [], []
        for i in range(0, len(docs), DOCS_PER_REQUEST):
            scores += rerank(q["frage"], [texts[d] for d in docs[i : i + DOCS_PER_REQUEST]])
            ms.append(round(_local.ms))
        with lock:
            out.write("\n" + json.dumps({"satz": q["satz"], "id": q["id"], "docs": docs, "werte": scores, "ms": ms}))
            out.flush()
            count += len(docs)
            now = time.perf_counter()
            if now - shown > 30 or count == pairs:
                shown, rate = now, count / (now - start)
                print(f"  {count}/{pairs} Paare, {rate:.0f}/s, noch {(pairs - count) / rate / 60:.0f} min", flush=True)

    with (OUT / f"werte-{name}.jsonl").open("a", encoding="utf-8") as out, ThreadPoolExecutor(workers) as pool:
        try:
            list(pool.map(one, todo))
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise


def percentile(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, math.ceil(p / 100 * len(values)) - 1)] if values else math.nan


def last(name, seconds):
    """Eine Frage = Vektor fuer die Frage, dann Reranking, wie im echten Ablauf, aber ohne die Suche dazwischen."""
    if (OUT / f"last-{name}.json").exists():
        print(f"{name}: Tempo schon gemessen", flush=True)
        return
    questions, texts = read("fragen.jsonl.gz"), read("texte.jsonl.gz")
    questions = [q for q in questions if q["satz"] != OHNE]
    random.Random(1).shuffle(questions)
    stop, tokens, errors = threading.Event(), [0], []
    lock, counter = threading.Lock(), iter(range(10**9))

    def bulk():
        try:
            while not stop.is_set():
                with lock:
                    i = next(counter) * 64 % (len(texts) - 64)
                r = post(EMBED, {"model": "emb", "input": texts[i : i + 64], "encoding_format": "base64"})
                with lock:
                    tokens[0] += r["usage"]["prompt_tokens"]
        except SystemExit as e:
            errors.append(str(e))

    rows, position = [], 0
    for load in (False, True):
        stop.clear()
        workers = [threading.Thread(target=bulk, daemon=True) for _ in range(16 if load else 0)]
        for w in workers:
            w.start()
        time.sleep(5 if load else 0)
        for n in ("40", "100", "200"):
            for users in (1, 5):
                times, end = [], time.perf_counter() + seconds

                def user(k):
                    i = k
                    while time.perf_counter() < end:
                        q = questions[(position + i) % len(questions)]
                        i += users
                        t0 = time.perf_counter()
                        post(EMBED, {"model": "emb", "input": [PREFIX + q["frage"]], "encoding_format": "base64"})
                        t1 = time.perf_counter()
                        rerank(q["frage"], [texts[d] for d in q["listen"][n]])
                        times.append((t1 - t0, time.perf_counter() - t1))

                before, t = tokens[0], time.perf_counter()
                with ThreadPoolExecutor(users) as pool:
                    list(pool.map(user, range(users)))
                position += len(times) + users  # jede Frage nur einmal, sonst hilft der Cache
                ms = lambda part, p: round(1000 * percentile([part(x) for x in times], p))
                row = {"kandidaten": int(n), "nutzer": users, "einbettung": load, "fragen": len(times),
                       "vektor_p50": ms(lambda x: x[0], 50), "vektor_p95": ms(lambda x: x[0], 95),
                       "rerank_p50": ms(lambda x: x[1], 50), "rerank_p95": ms(lambda x: x[1], 95),
                       "einbettung_tok_s": round((tokens[0] - before) / (time.perf_counter() - t))}
                rows.append(row)
                print("  " + ", ".join(f"{k} {v}" for k, v in row.items()), flush=True)
        stop.set()
        for w in workers:
            w.join()
        if errors:
            raise SystemExit(errors[0])
    try:
        memory = subprocess.run(["nvidia-smi", "--query-compute-apps=used_memory,name", "--format=csv,noheader"],
                                capture_output=True, text=True).stdout.strip().splitlines()
    except OSError:
        memory = []
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"last-{name}.json").write_text(json.dumps({"zeilen": rows, "gpu_speicher": memory}, indent=2), encoding="utf-8")


def mcnemar(a, b):
    """Zweiseitiger exakter Test: Wie oft trifft nur a, wie oft nur b, und wie wahrscheinlich waere das bei Zufall."""
    only_a, only_b = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))
    n = only_a + only_b
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n) if n else 1.0
    return only_a, only_b, p


def table(head, rows):
    lines = ["| " + " | ".join(map(str, r)) + " |" for r in [head, ["---"] * len(head), *rows]]
    return "\n".join(lines) + "\n"


def bericht():
    names = sorted(p.stem.removeprefix("werte-") for p in OUT.glob("werte-*.jsonl"))
    scores = {n: load_scores(n) for n in names}
    if not names:
        raise SystemExit(f"Keine Werte in {OUT}")
    questions = read("fragen.jsonl.gz")
    out = ["# Reranker im Vergleich\n"]

    def ranked(name, q, n):
        """Kandidaten in der Reihenfolge des Rerankers, None wenn nicht alle bewertet sind."""
        order = q["listen"].get(n)
        s = scores[name].get((q["satz"], q["id"]))
        if order is None or s is None or not s.keys() >= set(order):
            return None
        return sorted(order, key=lambda d: -s[d])

    def place(order, q):
        source = set(q["quelle"])
        return next((i for i, d in enumerate(order, 1) if d in source), None)

    depths = sorted({k for q in questions for k in q["listen"] if k.isdigit()}, key=int)
    sets = sorted({q["satz"] for q in questions} - {OHNE})
    # Nur Fragen, die alle Reranker bewertet haben, damit der Vergleich fair ist.
    places = {}  # (Name, Kandidaten) -> {Frage: Platz}
    for n in depths:
        full = [m for m in names if any(ranked(m, q, n) for q in questions if q["satz"] != OHNE)]
        for q in questions:
            if q["satz"] == OHNE or n not in q["listen"]:
                continue
            orders = {m: ranked(m, q, n) for m in full}
            if full and all(orders.values()):
                key = q["satz"], q["id"]
                for m in full:
                    places.setdefault((m, n), {})[key] = place(orders[m], q)
                places.setdefault(("ohne Reranker", n), {})[key] = place(q["listen"][n], q)
    systems = ["ohne Reranker", *names]
    hit = lambda k: lambda r: r is not None and r <= k
    metrics = (("Quelle in den Top 5", hit(5)), ("Quelle auf Platz 1", hit(1)),
               ("MRR@5", lambda r: 1 / r if hit(5)(r) else 0))
    for title, f in metrics:
        rows = []
        for s in sets:
            for n in depths:
                keys = [k for k in places.get(("ohne Reranker", n), {}) if k[0] == s]
                if not keys:
                    continue
                value = lambda m, g=f: (f"{100 * sum(g(places[m, n][k]) for k in keys) / len(keys):.1f}"
                                        if (m, n) in places else "")
                rows.append([s, n, len(keys), value("ohne Reranker", lambda r: r is not None), *map(value, systems)])
        out.append(f"## {title}, in Prozent\n\n" + table(["Satz", "Kandidaten", "Fragen", "unter den Kandidaten", *systems], rows))

    test = lambda a, b, keys: mcnemar(*([hit(5)(places[x][k]) for k in keys] for x in (a, b)))
    rows = []
    for m in names:
        for n in depths:
            base = places.get((m, "40"))
            if n == "40" or not base or (m, n) not in places:
                continue
            for s in sets:
                keys = [k for k in places[m, n] if k in base and k[0] == s]
                more, less, p = test((m, n), (m, "40"), keys)
                rows.append([m, s, n, more, less, f"{p:.3f}"])
    out.append("## Mehr Kandidaten gegen 40, Quelle in den Top 5\n\nAb p < 0.05 ist der Unterschied kein Zufall.\n\n"
               + table(["Reranker", "Satz", "Kandidaten", "gewonnen", "verloren", "p"], rows))
    rows = []
    for i, a in enumerate(systems):
        for b in systems[i + 1 :]:
            for n in depths:
                if (a, n) in places and (b, n) in places:
                    for s in sets:
                        keys = [k for k in places[a, n] if k[0] == s]
                        only_a, only_b, p = test((a, n), (b, n), keys)
                        rows.append([f"{a} / {b}", s, n, only_a, only_b, f"{p:.3f}"])
    if rows:
        out.append("## Reranker gegeneinander, Quelle in den Top 5\n\n"
                   + table(["A / B", "Satz", "Kandidaten", "nur A trifft", "nur B trifft", "p"], rows))

    others = sorted({tuple(k.rsplit("-", 1)) for q in questions for k in q["listen"] if "-" in k}, key=lambda x: (x[0], int(x[1])))
    rows = []
    for other, n in others:
        for s in sets:
            both = [m for m in names if any(ranked(m, q, f"{other}-{n}") for q in questions if q["satz"] == s)]
            asked = [q for q in questions if q["satz"] == s and all(ranked(m, q, k) for m in both for k in (n, f"{other}-{n}"))]
            for m in [systems[0], *both] if both and asked else ():
                order = (lambda q, k: q["listen"][k]) if m == systems[0] else (lambda q, k, m=m: ranked(m, q, k))
                here, there = ([place(order(q, k), q) for q in asked] for k in (n, f"{other}-{n}"))
                share = lambda p, k: f"{100 * sum(hit(k)(x) for x in p) / len(p):.1f}"
                only_a, only_b, p = mcnemar([hit(5)(x) for x in here], [hit(5)(x) for x in there])
                rows.append([s, n, len(asked), m, other, share(here, 5), share(there, 5), only_a, only_b, f"{p:.3f}", share(here, 1), share(there, 1)])
    if rows:
        out.append("## Kandidaten vom anderen Embedding-Modell\n\nDerselbe Reranker, links die Kandidaten vom 8B, rechts die vom anderen. "
                   "Ab p < 0.05 ist der Unterschied in den Top 5 kein Zufall.\n\n"
                   + table(["Satz", "Kandidaten", "Fragen", "Reranker", "anderes", "Top 5 mit 8B", "Top 5 mit anderem", "nur 8B trifft",
                            "nur anderes trifft", "p", "Platz 1 mit 8B", "Platz 1 mit anderem"], rows))

    rows = []
    for m in names:
        for n in ("40", "100"):
            best = lambda q: (lambda o: o and scores[m][q["satz"], q["id"]][o[0]])(ranked(m, q, n))
            none = [b for b in (best(q) for q in questions if q["satz"] == OHNE) if b is not None]
            real, kept, found = [], 0, 0
            for q in questions:
                if q["satz"] == OHNE or not (order := ranked(m, q, n)) or not hit(5)(place(order, q)):
                    continue
                s = scores[m][q["satz"], q["id"]]
                real.append(s[order[0]])
                found += 1
                kept += s[order[place(order, q) - 1]] >= s[order[0]] / 2
            if not real or not none:
                continue
            fixed = [("0.3 (heute)", 0.3)] + [(None, percentile(real, p)) for p in (1, 2, 5, 10)]
            for label, t in fixed:
                rows.append([m, n, label or f"{t:.4g}", f"{100 * sum(x < t for x in real) / len(real):.1f}",
                             f"{100 * sum(x >= t for x in none) / len(none):.1f}", f"{100 * kept / found:.1f}"])
    out.append(
        "## Schwelle\n\nVerglichen wird der beste Wert je Frage. Abgelehnt zaehlt nur Fragen, deren Quelle in den Top 5 steht. "
        "Durchgelassen zaehlt Fragen, die absichtlich im falschen Gebiet gesucht wurden.\nDie letzte Spalte: Quelle erreicht "
        "mindestens den halben Bestwert, darunter nimmt der RAG sie nicht fuer die Antwort.\n\n"
        + table(["Reranker", "Kandidaten", "Schwelle", "zu Unrecht abgelehnt %", "zu Unrecht durchgelassen %",
                 "Quelle ueber halbem Bestwert %"], rows))

    for path in sorted(OUT.glob("last-*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        rows = [[r["kandidaten"], r["nutzer"], "ja" if r["einbettung"] else "nein", r["fragen"],
                 f'{r["vektor_p50"]} / {r["vektor_p95"]}', f'{r["rerank_p50"]} / {r["rerank_p95"]}', r["einbettung_tok_s"]]
                for r in d["zeilen"]]
        out.append(f"## Tempo {path.stem.removeprefix('last-')}\n\nMillisekunden, Mitte / 95 %.\n\n"
                   + table(["Kandidaten", "gleichzeitig", "Einbettung nebenher", "Fragen", "Vektor", "Reranking",
                            "Einbettung Token/s"], rows)
                   + "".join(f"\nGPU-Speicher: {m}\n" for m in d["gpu_speicher"]))
    text = "\n".join(out)
    (OUT / "bericht.md").write_text(text, encoding="utf-8")
    return text


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("werte")
    p.add_argument("name")
    p.add_argument("--listen", type=lambda s: s.split(","), help="nur diese Listen, zum Beispiel 40,100 (Standard: alle Texte)")
    p.add_argument("--anteil", type=float, default=1, help="nur dieser Anteil der Fragen, zum Beispiel 0.25")
    p.add_argument("--parallel", type=int, default=4)
    p = sub.add_parser("last")
    p.add_argument("name")
    p.add_argument("--sekunden", type=float, default=15, help="je Messung, es sind 12")
    sub.add_parser("bericht")
    a = ap.parse_args()
    if a.cmd == "werte":
        werte(a.name, a.listen, a.anteil, a.parallel)
    elif a.cmd == "last":
        last(a.name, a.sekunden)
    else:
        print(bericht())


if __name__ == "__main__":
    main()
