# /// script
# requires-python = ">=3.10"
# ///
"""Bettet eine JSONL-Datei ein und speichert laufend lokal. Normalerweise ueber: .\\gpu.ps1 embed -File texte.jsonl

Eingabe: eine Zeile pro Text, {"id": "d1", "text": "..."}
Ausgabe: results/<dateiname>.<variante>-1024.sqlite, Tabelle vectors(id, vec), daneben ein Protokoll als .log
         lesen mit numpy: np.frombuffer(vec, dtype="<f4"), 1024 Werte, auf Laenge 1 normiert
Neu starten macht genau da weiter, wo es aufgehoert hat.
Exit-Code 0 = fertig, 2 = Server nicht mehr erreichbar (Fortschritt ist gespeichert).
"""
import argparse
import base64
import http.client
import itertools
import json
import logging
import pathlib
import sqlite3
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

BATCH, WORKERS = 16, 16
DIM = 1024  # Grundrezept, Fragen und Dokumente muessen gleich viele Dimensionen haben
PAUSES = (2, 5, 10, 15)  # Wartezeiten zwischen den Versuchen, danach gilt der Server als weg
local = threading.local()
gone = threading.Event()


def say(text):
    print(text, flush=True)
    logging.info(text.strip())


class ServerGone(Exception):
    pass


class BadInput(Exception):
    pass


def post(port, texts):
    if getattr(local, "conn", None) is None:
        local.conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    body = json.dumps({"model": "emb", "input": texts, "dimensions": DIM, "encoding_format": "base64"})
    try:
        local.conn.request("POST", "/v1/embeddings", body, {"Content-Type": "application/json"})
        resp = local.conn.getresponse()
        raw = resp.read()
    except (OSError, http.client.HTTPException):
        local.conn.close()
        local.conn = None
        raise
    if resp.status in (400, 413, 422):
        raise BadInput(raw[:200].decode("utf-8", "replace"))
    if resp.status != 200:
        raise OSError(f"HTTP {resp.status}: {raw[:200]!r}")
    rows = sorted(json.loads(raw)["data"], key=lambda r: r["index"])
    vecs = [base64.b64decode(r["embedding"]) for r in rows]
    if any(len(v) != DIM * 4 for v in vecs):
        raise ValueError(f"Server liefert {len(vecs[0]) // 4} statt {DIM} Dimensionen")
    return vecs


def post_retry(port, texts):
    for pause in (*PAUSES, None):
        if gone.is_set():
            break
        try:
            return post(port, texts)
        except (OSError, http.client.HTTPException) as e:
            logging.info("Versuch fehlgeschlagen: %r", e)
            if pause is None:
                gone.set()
                raise ServerGone(str(e)) from e
            gone.wait(pause)
    raise ServerGone("")


def work(port, batch):
    """Liefert (gespeicherte Zeilen, abgelehnte Texte)."""
    try:
        return list(zip((i for i, _ in batch), post_retry(port, [t for _, t in batch]))), []
    except BadInput as e:
        if len(batch) == 1:
            return [], [(batch[0][0], str(e))]
    ok, bad = [], []  # ein Text ist ungueltig, z. B. zu lang: einzeln wiederholen
    for item in batch:
        o, b = work(port, [item])
        ok += o
        bad += b
    return ok, bad


def rows(path):
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    r = json.loads(line)
                    yield str(r["id"]), r["text"]
                except (ValueError, KeyError) as e:
                    sys.exit(f"{path}, Zeile {n}: ungueltig ({e!r})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", type=pathlib.Path)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--port", type=int, default=18000)
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path(__file__).parent / "results")
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    target = a.out / f"{a.file.stem}.{a.variant}-{DIM}.sqlite"  # je Variante eine Datei, nie mischen
    logging.basicConfig(filename=target.with_suffix(".log"), encoding="utf-8", level=logging.INFO,
                        format="%(asctime)s %(message)s", datefmt="%Y-%m-%dT%H:%M:%S%z")
    db = sqlite3.connect(target)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE IF NOT EXISTS vectors (id TEXT PRIMARY KEY, vec BLOB NOT NULL)")
    done = {r[0] for r in db.execute("SELECT id FROM vectors")}
    total = len({i for i, _ in rows(a.file)})
    say(f"{total} Texte, davon {len(done)} schon fertig -> {target}")

    todo = (r for r in rows(a.file) if r[0] not in done)
    batches = iter(lambda: list(itertools.islice(todo, BATCH)), [])
    rejected, lost, new, start, last = [], None, 0, time.time(), 0.0

    with ThreadPoolExecutor(WORKERS) as pool:
        pending = {pool.submit(work, a.port, b) for b in itertools.islice(batches, WORKERS * 2)}
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in finished:
                try:
                    ok, bad = fut.result()
                except ServerGone as e:
                    lost = e if lost is None or str(e) else lost
                    continue
                db.executemany("INSERT OR REPLACE INTO vectors VALUES (?, ?)", ok)
                new += len(ok)
                rejected += bad
            db.commit()
            if lost is None:
                pending |= {pool.submit(work, a.port, b) for b in itertools.islice(batches, len(finished))}
            if time.time() - last > 5:
                last = time.time()
                say(f"  {len(done) + new}/{total}  ({new / (last - start + 1e-9):.0f} Texte/s)")

    saved = db.execute("SELECT count(*) FROM vectors").fetchone()[0]
    db.close()
    for n, (i, why) in enumerate(rejected):  # im Protokoll alle, im Fenster nur die ersten
        (say if n < 10 else logging.info)(f"  uebersprungen: {i}: {why}")
    if rejected:
        say(f"{len(rejected)} Texte vom Server abgelehnt, meist zu lang (Grenze 28672 Token)")
    if lost is not None:
        say(f"UNTERBROCHEN bei {saved}/{total}, alles bis hier ist gespeichert. Letzter Fehler: {lost}")
        sys.exit(2)
    say(f"FERTIG: {saved}/{total}")


if __name__ == "__main__":
    main()
