#!/usr/bin/env python3
"""Misst alle Dienste aus stack.sh gleichzeitig: Wie lange dauert eine Suche, wenn nebenher anderes laeuft?

  python load_test.py <lauf> [--sekunden 25] [--stufen "suche 1 je s" "umzug voll"]

Eine Suche besteht aus dem Einbetten der Frage und dem Reranken ihrer 100 Kandidaten (KANDIDATEN=50 fuer weniger). Suchen kommen zu zufaelligen Zeitpunkten,
gezaehlt wird ab dem Wunschzeitpunkt, auch wenn vorher noch andere warten. Die uebrigen Dienste arbeiten mit einer festen Zahl an
Anfragen gleichzeitig. Ergebnis: workspace/last/<lauf>.jsonl, eine Zeile je Stufe.

Daten in workspace/ (nicht im Git), jeder Dienst braucht nur seine eigenen:
  data/rerank/       fragen.jsonl.gz und texte.jsonl.gz, Format siehe rerank_test.py
  korpus/            texte.jsonl.gz, Format siehe embed_test.py
  last/seiten/       Seitenbilder als .jpg mit 130 dpi
  last/dokumente.jsonl   {"id", "text"} wie fuer enrich.py
  stt/gold.jsonl     Aufnahmen aus "stt_test.py daten"

VORRANG=1 schickt die Fragen mit Vorrang, dafuer muss das Embedding mit VORRANG=1 gestartet sein (serve.sh).
"""
import argparse
import base64
import gzip
import http.client
import itertools
import json
import multiprocessing as mp
import os
import pathlib
import random
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from embed_test import PREFIX
from enrich import DOKUMENT, KOPF, SYSTEM

STACK = pathlib.Path(__file__).resolve().parent.parent
W = STACK / "workspace"
PORTS = {"einbetten": 8000, "rerank": 8003, "ocr": 8010, "llm": 8020, "stt": 8030, "pii": int(os.environ.get("PII_PORT", 5110))}
VORRANG = {"priority": -1} if os.environ.get("VORRANG") else {}
KANDIDATEN = int(os.environ.get("KANDIDATEN", 100))
R, P = "je Sekunde", "gleichzeitig"
STUFEN = {
    "suche 0,5 je s": [("suche", R, 0.5)],
    "suche 1 je s": [("suche", R, 1)],
    "suche 2 je s": [("suche", R, 2)],
    "suche 3 je s": [("suche", R, 3)],
    "allein einbetten": [("einbetten", P, 24)],
    "allein ocr": [("ocr", P, 48)],
    "allein llm": [("llm", P, 64)],
    "allein pii": [("pii", P, 12)],
    "allein stt": [("stt", P, 32)],
    # ein normaler Tag: eine Suche je Sekunde, daneben laeuft jeder Dienst ein wenig
    "alltag": [("suche", R, 1), ("pii", R, 3), ("stt", P, 1), ("ocr", P, 1), ("einbetten", P, 1), ("llm", P, 1)],
    # ein neuer Kunde wird eingelesen, einmal mit Ruecksicht auf die Suche und einmal ohne
    "umzug gedrosselt": [("suche", R, 1), ("pii", P, 2), ("ocr", P, 8), ("einbetten", P, 3), ("llm", P, 16)],
    "umzug voll": [("suche", R, 1), ("pii", P, 12), ("ocr", P, 48), ("einbetten", P, 24), ("llm", P, 64)],
    "suche und einbetten voll": [("suche", R, 1), ("einbetten", P, 24)],
    "suche und llm voll": [("suche", R, 1), ("llm", P, 64)],
    "suche und ocr voll": [("suche", R, 1), ("ocr", P, 48)],
    "suche und pii voll": [("suche", R, 1), ("pii", P, 12)],
}
# Personendaten: Texte mit 2000 Zeichen je Sekunde, allein, neben Suche, Sprache, OCR und etwas Einbetten, und neben vollem Einbetten
NEBENBEI = [("suche", R, 1), ("stt", P, 1), ("ocr", P, 1), ("einbetten", P, 1)]
for n in (10, 20, 40, 60, 80, 120):
    STUFEN |= {f"pii {n} je s": [("pii", R, n)], f"pii {n} je s und alltag": [("pii", R, n), *NEBENBEI],
               f"pii {n} je s und einbetten voll": [("pii", R, n), ("suche", R, 1), ("einbetten", P, 24)]}
_local = threading.local()


def lies(path, hoechstens=None):
    auf = gzip.open if str(path).endswith(".gz") else open
    with auf(path, "rt", encoding="utf-8") as f:
        return [json.loads(z) for z in itertools.islice(f, hoechstens)]


def post(*args):
    try:
        return senden(*args)
    except (OSError, http.client.HTTPException):  # der Server schliesst Verbindungen, die 5 Sekunden ruhen
        return senden(*args)


def senden(dienst, pfad, body, typ="application/json"):
    conns = _local.__dict__.setdefault("conns", {})
    if dienst not in conns:
        conns[dienst] = http.client.HTTPConnection("127.0.0.1", PORTS[dienst], timeout=300)
    try:
        conns[dienst].request("POST", pfad, body if isinstance(body, bytes) else json.dumps(body), {"Content-Type": typ})
        antwort = conns[dienst].getresponse()
        roh = antwort.read()
    except (OSError, http.client.HTTPException):
        conns.pop(dienst, None)
        raise
    if antwort.status != 200:
        raise RuntimeError(f"{dienst} {antwort.status} {roh[:200]!r}")
    return roh


def einbetten(texte, **extra):
    return post("einbetten", "/v1/embeddings", {"model": "emb", "input": texte, "encoding_format": "base64", "dimensions": 1024, **extra})


def anfragen(dienst, zufall):
    """Liefert eine Funktion, die eine Anfrage schickt und (Menge, Einzelzeiten) zurueckgibt."""
    nummer = itertools.count()
    if dienst == "suche":
        fragen = [f for f in lies(STACK / "data/rerank/fragen.jsonl.gz") if f["satz"] != "ohne"]
        texte = lies(STACK / "data/rerank/texte.jsonl.gz")
        zufall.shuffle(fragen)

        def eine():
            f = fragen[next(nummer) % len(fragen)]
            kandidaten = (f["listen"].get("4b-100") or max(f["listen"].values(), key=len))[:KANDIDATEN]
            start = time.perf_counter()
            einbetten([PREFIX + f["frage"]], **VORRANG)
            mitte = time.perf_counter()
            post("rerank", "/v1/rerank", {"model": "rerank", "query": f["frage"], "documents": [texte[k] for k in kandidaten], "top_n": 10})
            return 1, (mitte - start, time.perf_counter() - mitte)
    elif dienst == "einbetten":
        texte = [t for _, t in lies(W / "korpus/texte.jsonl.gz", 120_000)]
        zufall.shuffle(texte)

        def eine():
            i = next(nummer) * 32 % (len(texte) - 32)
            return json.loads(einbetten(texte[i:i + 32]))["usage"]["prompt_tokens"], ()
    elif dienst == "pii":
        text = "\n".join(t for _, t in lies(W / "korpus/texte.jsonl.gz", 20_000))
        stuecke = [text[i:i + 2000] for i in range(0, len(text) - 2000, 2000)]
        zufall.shuffle(stuecke)

        def eine():
            post("pii", "/analyze", {"text": stuecke[next(nummer) % len(stuecke)], "language": "de"})
            return 2000, ()
    elif dienst == "ocr":
        seiten = [base64.b64encode(p.read_bytes()).decode() for p in sorted((W / "last/seiten").glob("*.jpg"))]
        zufall.shuffle(seiten)

        def eine():
            bild = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + seiten[next(nummer) % len(seiten)]}}
            post("ocr", "/v1/chat/completions", {"model": "glm-ocr", "temperature": 0, "max_tokens": 6000,
                                                 "messages": [{"role": "user", "content": [bild, {"type": "text", "text": "Text Recognition:"}]}]})
            return 1, ()
    elif dienst == "llm":
        texte = [d["text"][:KOPF] for d in lies(W / "last/dokumente.jsonl")]
        zufall.shuffle(texte)

        def eine():
            inhalt = DOKUMENT.format(texte[next(nummer) % len(texte)])
            roh = post("llm", "/v1/chat/completions", {
                "model": "llm", "temperature": 0, "max_tokens": 110, "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": inhalt}]})
            return json.loads(roh)["usage"]["completion_tokens"], ()
    else:
        gold = [g for g in lies(W / "stt/gold.jsonl") if "lang" not in g["satz"]]
        zufall.shuffle(gold)

        def eine():
            g, b = gold[next(nummer) % len(gold)], "xxGRENZExx"
            felder = "".join(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n' for k, v in (("model", "stt"), ("language", "de")))
            kopf = f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n'
            body = (felder + kopf).encode() + (W / "stt" / g["datei"]).read_bytes() + f"\r\n--{b}--\r\n".encode()
            post("stt", "/v1/audio/transcriptions", body, f"multipart/form-data; boundary={b}")
            return g["s"], ()
    return eine


def strom(dienst, art, wert, sekunden, saat, bereit, los, ergebnisse):
    zufall = random.Random(saat)
    eine, werte, fehler = anfragen(dienst, zufall), [], []
    bereit.release()
    los.wait()
    start = time.perf_counter() + 4  # die ersten 4 Sekunden zaehlen nicht
    ende = start + sekunden

    def messen(wunsch=None):
        t = wunsch or time.perf_counter()
        try:
            menge, teile = eine()
        except Exception as e:
            fehler.append(str(e)[:160])
            time.sleep(0.2)
            return
        jetzt = time.perf_counter()
        if t >= start and (jetzt <= ende or art == R):
            werte.append((jetzt - t, menge, teile))

    if art == R:
        t = time.perf_counter()
        with ThreadPoolExecutor(128) as pool:
            while (t := t + zufall.expovariate(wert)) < ende:
                time.sleep(max(0, t - time.perf_counter()))
                pool.submit(messen, t)
    else:
        def dauerlauf(_):
            while time.perf_counter() < ende:
                messen()
        with ThreadPoolExecutor(wert) as pool:
            list(pool.map(dauerlauf, range(wert)))

    def ms(zeiten, anteil):
        z = sorted(zeiten)
        return round(1000 * z[min(len(z) - 1, int(anteil * len(z)))]) if z else None
    r = {"dienst": dienst, art: wert, "anzahl": len(werte), "menge_je_s": round(sum(w[1] for w in werte) / sekunden, 2),
         "p50_ms": ms([w[0] for w in werte], 0.5), "p95_ms": ms([w[0] for w in werte], 0.95), "fehler": len(fehler), "beispiel": fehler[:1]}
    for i, teil in enumerate(("einbetten", "rerank") if dienst == "suche" else ()):
        r |= {f"{teil}_p50_ms": ms([w[2][i] for w in werte], 0.5), f"{teil}_p95_ms": ms([w[2][i] for w in werte], 0.95)}
    ergebnisse.put(r)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("lauf")
    a.add_argument("--sekunden", type=float, default=25)
    a.add_argument("--stufen", nargs="+", default=[s for s in STUFEN if s[:4] != "pii "], choices=list(STUFEN), metavar="STUFE")
    a = a.parse_args()
    ziel = W / "last" / f"{a.lauf}.jsonl"
    ziel.parent.mkdir(parents=True, exist_ok=True)
    for n, name in enumerate(a.stufen):
        ergebnisse, bereit, los = mp.Queue(), mp.Semaphore(0), mp.Event()
        # Je Dienst ein eigener Prozess, sonst bremst Python den Test und nicht die Karte.
        prozesse = [mp.Process(target=strom, args=(*s, a.sekunden, 100 * n + k, bereit, los, ergebnisse)) for k, s in enumerate(STUFEN[name])]
        for p in prozesse:
            p.start()
        for _ in prozesse:
            while not bereit.acquire(timeout=1):
                if any(p.exitcode for p in prozesse):
                    raise SystemExit("Daten fehlen, siehe Fehler oben")
        gpu = subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu,power.draw,memory.used", "--format=csv,noheader,nounits",
                                "-lms", "500"], stdout=subprocess.PIPE, text=True)
        los.set()
        dienste = [ergebnisse.get() for _ in prozesse]
        for p in prozesse:
            p.join()
        gpu.terminate()
        zeilen = [[float(x) for x in z.split(",")] for z in gpu.stdout.read().splitlines() if z.count(",") == 2]
        last, watt, mib = (round(sum(s) / len(s)) for s in zip(*zeilen))
        with ziel.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"lauf": a.lauf, "stufe": name, "kandidaten": KANDIDATEN, "gpu": last, "watt": watt,
                                "gib": round(mib / 1024, 1), "dienste": dienste}, ensure_ascii=False) + "\n")
        print(f"== {name}: GPU {last} %, {watt} W, {mib / 1024:.1f} GiB")
        for d in dienste:
            print("  ", ", ".join(f"{k} {v}" for k, v in d.items() if v not in (None, [], 0)), flush=True)


if __name__ == "__main__":
    main()
