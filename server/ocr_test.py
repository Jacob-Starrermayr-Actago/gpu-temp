"""Testet ein Modell, das Text aus Seitenbildern liest: Genauigkeit gegen den Solltext, Wartezeit und Durchsatz.

  python ocr_test.py lesen <url> <modell> [--name glm-ocr] [--gleich 16]   alle Seiten lesen und speichern
  python ocr_test.py last <url> <modell> [--gleich 1 8 32 64]              Seiten pro Sekunde und Wartezeit
  python ocr_test.py bericht                                               auswerten, braucht rapidfuzz

Daten in $OCR (sonst workspace/ocr): seiten/<id>-<art>.jpg und gold.jsonl mit {"id", "text"}. <url> ist ein OpenAI-Endpunkt (.../v1).
"""
import argparse
import base64
import json
import os
import pathlib
import re
import statistics
import time
import unicodedata
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
OCR = pathlib.Path(os.environ.get("OCR", HERE.parent / "workspace" / "ocr"))


def fragen(url, modell, bild, auftrag="Text Recognition:", tokens=6000):
    """(Text, Sekunden, Tokens, Grund fuer das Ende)"""
    daten = "data:image/jpeg;base64," + base64.b64encode(bild).decode()
    body = {"model": modell, "temperature": 0, "max_tokens": tokens,
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": daten}}, {"type": "text", "text": auftrag}]}]}
    r = urllib.request.Request(url + "/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"})
    t = time.perf_counter()
    with urllib.request.urlopen(r, timeout=300) as a:
        d = json.load(a)
    return d["choices"][0]["message"]["content"] or "", time.perf_counter() - t, d["usage"]["completion_tokens"], d["choices"][0]["finish_reason"]


def lesen(url, modell, name, gleich):
    seiten = sorted((OCR / "seiten").glob("*.jpg"))
    fragen(url, modell, seiten[0].read_bytes())
    t = time.perf_counter()
    with ThreadPoolExecutor(gleich) as pool:
        alle = list(pool.map(lambda p: fragen(url, modell, p.read_bytes()), seiten))
    dauer = time.perf_counter() - t
    (OCR / "laeufe").mkdir(exist_ok=True)
    with (OCR / "laeufe" / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for p, (text, s, n, grund) in zip(seiten, alle):
            f.write(json.dumps({"seite": p.stem, "s": round(s, 3), "tokens": n, "ende": grund, "text": text}, ensure_ascii=False) + "\n")
    print(f"{name}: {len(seiten)} Seiten in {dauer:.1f} s, {sum(a[3] != 'stop' for a in alle)} abgeschnitten", flush=True)


def last(url, modell, gleich, sekunden, name):
    bilder = [p.read_bytes() for p in sorted((OCR / "seiten").glob("*.jpg"))]
    fragen(url, modell, bilder[0])
    for n in gleich:
        start, zeiten, tokens = time.perf_counter(), [], []

        def arbeiten(k):
            i = k
            while time.perf_counter() - start < sekunden:
                _, s, m, _ = fragen(url, modell, bilder[i % len(bilder)])
                zeiten.append(s)
                tokens.append(m)
                i += n

        with ThreadPoolExecutor(n) as pool:
            list(pool.map(arbeiten, range(n)))
        dauer = time.perf_counter() - start
        zeiten.sort()
        zeile = {"name": name, "gleich": n, "seiten_s": round(len(zeiten) / dauer, 2), "p50_s": round(zeiten[len(zeiten) // 2], 2),
                 "p95_s": round(zeiten[int(0.95 * len(zeiten))], 2), "tokens_s": round(sum(tokens) / dauer), "seiten": len(zeiten)}
        print(json.dumps(zeile), flush=True)
        with (OCR / "last.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(zeile) + "\n")


def glatt(s):
    """Nur der Inhalt zaehlt: Markdown, HTML, Trennstriche am Zeilenende und Leerraum weg."""
    s = unicodedata.normalize("NFC", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"^\s*\|?[\s:|-]+\|[\s:|\-]*$", "", s, flags=re.M)
    s = re.sub(r"^\s{0,3}#{1,6}\s+", "", s, flags=re.M).replace("|", " ").replace("**", "")
    s = re.sub(r"(?<=[^\W\d_])-\s*\n\s*(?!(?:und|oder|bzw|sowie)\b)(?=[a-zäöüß])", "", s).replace("§", " § ")
    s = s.translate(str.maketrans({"–": "-", "—": "-", "‑": "-", "‒": "-", "−": "-", "„": '"', "“": '"', "”": '"', "‚": "'", "‘": "'", "’": "'", "•": " ", "\xa0": " ", "\xad": ""}))
    return " ".join(s.split())


def inhalt(s):
    """Ohne Kopf- und Fusszeilen: Manche Modelle lassen sie absichtlich weg."""
    s = re.sub(r"Ein Service des .{0,170}?internet\.? ?de", " ", glatt(s))
    s = re.sub(r"(?:- ?)?Seite \d+ von \d+(?: ?-)?|(?<!\S)- ?\d+ ?-(?!\S)|\bV/\d{4}/\d{4}(?:/\d)?|^\d{1,3}(?= )", " ", s)
    return " ".join(s.split())


def woerter(s):
    return Counter(w for x in s.split() if (w := x.strip(".,;:!?()[]\"'-*")))


def bericht():
    from rapidfuzz.distance import Levenshtein

    gold = {z["id"]: z for z in map(json.loads, (OCR / "gold.jsonl").open(encoding="utf-8"))}
    zeilen = []
    for datei in sorted((OCR / "laeufe").glob("*.jsonl")):
        lauf = {z["seite"]: z for z in map(json.loads, datei.open(encoding="utf-8"))}
        for art in ("gut", "schlecht"):
            seiten = [(glatt(g["text"]), glatt(lauf[f"{i}-{art}"]["text"]), inhalt(g["text"]), inhalt(lauf[f"{i}-{art}"]["text"])) for i, g in gold.items()]
            quote = lambda a, b: 100 * sum((x & y).total() for x, y in zip(a, b)) / sum(x.total() for x in a)
            alles, gelesen, soll, ist = ([woerter(x) for x in spalte] for spalte in zip(*seiten))
            zahlen = [Counter({w: n for w, n in x.items() if re.search(r"\d", w)}) for x in soll]
            fehler = [Levenshtein.distance(x[2], x[3]) / len(x[2]) for x in seiten]
            zeilen.append([datei.stem, art, f"{quote(alles, gelesen):.1f}", f"{quote(soll, ist):.1f}", f"{quote(zahlen, ist):.1f}",
                           f"{100 * sum((y - x).total() for x, y in zip(soll, ist)) / sum(x.total() for x in soll):.1f}",
                           f"{100 * statistics.median(fehler):.1f}", sum(f > 0.2 for f in fehler)])
    kopf = ["Modell", "Scan", "Woerter richtig, ganze Seite %", "Woerter richtig %", "Zahlen richtig %", "falsche Woerter %", "Zeichenfehler Median %", "Seiten ueber 20 % Fehler"]
    text = "\n".join("| " + " | ".join(map(str, z)) + " |" for z in [kopf, ["---"] * len(kopf), *zeilen]) + "\n"
    (OCR / "bericht.md").write_text(text, encoding="utf-8")
    print(text)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("lesen", "last"):
        p = sub.add_parser(cmd)
        p.add_argument("url")
        p.add_argument("modell")
        p.add_argument("--name", default="")
        p.add_argument("--gleich", type=int, **({"default": 16} if cmd == "lesen" else {"nargs": "+", "default": [1, 8, 32, 64]}))
        if cmd == "last":
            p.add_argument("--sekunden", type=float, default=12)
    sub.add_parser("bericht")
    a = ap.parse_args()
    if a.cmd == "lesen":
        lesen(a.url, a.modell, a.name or a.modell, a.gleich)
    elif a.cmd == "last":
        last(a.url, a.modell, a.gleich, a.sekunden, a.name or a.modell)
    else:
        bericht()


if __name__ == "__main__":
    main()
