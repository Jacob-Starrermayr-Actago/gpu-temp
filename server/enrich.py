#!/usr/bin/env python3
"""Laesst Gemma (llm.sh) deutsche Dokumente beschreiben. Der Satz kommt beim Einbetten vor den Text.

  python enrich.py dokumente.jsonl ergebnis.jsonl             eine Beschreibung je Dokument, aus dem Anfang
  python enrich.py dokumente.jsonl ergebnis.jsonl --chunks    ein Satz je Abschnitt, mit dem ganzen Dokument im Blick

Eingabe, eine Zeile je Dokument: {"id": "d1", "text": "...", "chunks": ["...", "..."]}. "chunks" braucht nur --chunks.
Ausgabe: {"id": "d1", "text": "Beschreibung", "ende": "stop"}, bei Abschnitten "d1#0", "d1#1" und so weiter.
Nach einem Abbruch nochmal starten, Fertiges bleibt. Ist "ende" nicht "stop", wurde der Text abgeschnitten.
Tempo: --parallel 64 passt zu llm.sh ohne Angaben, --parallel 192 zu MEM=0.55 SEQS=256 TOKENS=16384.
"""
import argparse
import http.client
import itertools
import json
import os
import pathlib
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

PORT = int(os.environ.get("LLM_PORT", 8020))
KOPF = 6000       # Zeichen vom Anfang, das reicht fuer Art und Thema
FENSTER = 24000   # Zeichen je Block bei --chunks, laengere Dokumente werden geteilt
SYSTEM = ("Du beschreibst deutsche Dokumente für eine Suchmaschine. Du antwortest nur mit der Beschreibung, auf Deutsch, "
          "ohne Einleitung, ohne Überschrift und ohne Formatierung. Du schreibst nur, was im Text steht.")
DOKUMENT = """Hier ist der Anfang eines Dokuments (Gesetz, Verordnung, Gerichtsurteil oder Dokument einer Stadtverwaltung):

<dokument>
{}
</dokument>

Schreibe ein bis zwei Sätze, zusammen höchstens 45 Wörter: Was für ein Dokument ist das und worum geht es genau? Verwende die \
Fachbegriffe, nach denen jemand suchen würde. Nenne bei einem Urteil den Streitpunkt und den Sachverhalt, bei einem Gesetz den \
geregelten Bereich, bei einem Dokument der Stadt Vorhaben und Ort. Keine Aktenzeichen, keine Daten, keine Namen von Personen."""
# Das Dokument steht vorn und bleibt je Block gleich, dann rechnet vLLM es nur einmal (Prefix-Cache).
ABSCHNITT = """Hier ist ein Dokument:

<dokument>
{}
</dokument>

Hier ist ein Abschnitt daraus:

<abschnitt>
{}
</abschnitt>

Schreibe einen Satz mit höchstens 30 Wörtern, der diesen Abschnitt in das Dokument einordnet, damit man ihn bei einer Suche \
findet: Um welchen Streitpunkt oder welches Thema geht es hier, und welche Aussage trifft der Abschnitt dazu? Verwende \
Fachbegriffe. Keine Aktenzeichen, keine Daten."""
_local = threading.local()


def ask(prompt, max_tokens):
    body = json.dumps({"model": "llm", "temperature": 0, "max_tokens": max_tokens,
                       "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                       "chat_template_kwargs": {"enable_thinking": False}})
    for versuch in range(4):
        try:
            if getattr(_local, "conn", None) is None:
                _local.conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=600)
            _local.conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
            antwort = _local.conn.getresponse()
            roh = antwort.read()
            if antwort.status == 200:
                d = json.loads(roh)
                return (d["choices"][0]["message"]["content"] or "").strip(), d["choices"][0]["finish_reason"], d["usage"]
            fehler = f"{antwort.status} {roh[:200]!r}"
            if 400 <= antwort.status < 500:
                break
        except (OSError, http.client.HTTPException) as e:
            _local.conn = None
            fehler = repr(e)
        time.sleep(2 ** versuch)
    raise SystemExit(f"Gemma antwortet nicht: {fehler}")


def jobs(path, chunks):
    """Liefert (id, Aufforderung, hoechstens Token), liest die Datei dabei Zeile fuer Zeile."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if not chunks:
                yield str(d["id"]), DOKUMENT.format(d["text"][:KOPF]), 110
                continue
            bloecke, laenge = [[]], 0
            for i, c in enumerate(d["chunks"]):
                if laenge > FENSTER:
                    bloecke.append([])
                    laenge = 0
                bloecke[-1].append((i, c))
                laenge += len(c)
            for block in bloecke:
                ganz = "\n".join(c for _, c in block)
                for i, c in block:
                    yield f"{d['id']}#{i}", ABSCHNITT.format(ganz, c), 80


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("eingabe")
    a.add_argument("ausgabe")
    a.add_argument("--chunks", action="store_true")
    a.add_argument("--parallel", type=int, default=64)
    a = a.parse_args()
    ziel, fertig = pathlib.Path(a.ausgabe), set()
    if ziel.exists():
        gut = []
        for line in ziel.read_text(encoding="utf-8").splitlines():
            try:
                fertig.add(json.loads(line)["id"])
                gut.append(line)
            except ValueError:  # halbe Zeile nach einem Abbruch
                pass
        ziel.write_text("".join(z + "\n" for z in gut), encoding="utf-8")
    offen = (j for j in jobs(a.eingabe, a.chunks) if j[0] not in fertig)
    start = letzte = time.time()
    n = rein = raus = 0
    with ThreadPoolExecutor(a.parallel) as pool, ziel.open("a", encoding="utf-8") as f:
        reihe = deque((j[0], pool.submit(ask, j[1], j[2])) for j in itertools.islice(offen, 2 * a.parallel))
        while reihe:
            nr, ergebnis = reihe.popleft()
            text, ende, usage = ergebnis.result()
            f.write(json.dumps({"id": nr, "text": text, "ende": ende}, ensure_ascii=False) + "\n")
            n, rein, raus = n + 1, rein + usage["prompt_tokens"], raus + usage["completion_tokens"]
            for j in itertools.islice(offen, 1):
                reihe.append((j[0], pool.submit(ask, j[1], j[2])))
            if time.time() - letzte > 30:
                letzte = time.time()
                f.flush()
                s = letzte - start
                print(f"{n} fertig, {n / s:.1f}/s, {rein / s:.0f} Token/s gelesen, {raus / s:.0f} geschrieben", flush=True)
    s = max(time.time() - start, 0.001)
    print(f"FERTIG: {n} neu, {len(fertig)} schon da, {n / s:.1f}/s, {rein / s:.0f} Token/s gelesen, {raus / s:.0f} geschrieben")


if __name__ == "__main__":
    main()
