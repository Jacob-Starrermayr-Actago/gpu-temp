#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["jiwer==4.0.0", "num2words==0.5.14", "numpy==2.3.5", "pyarrow==22.0.0", "soundfile==0.13.1"]
# ///
"""Misst Sprache zu Text auf Deutsch: Wortfehler, Tempo und lange Aufnahmen.

  python stt_test.py daten            Testaufnahmen auspacken (braucht pyarrow und soundfile)
  python stt_test.py werte <name>     alle Aufnahmen umschreiben lassen, das Modell laeuft schon (stt.sh)
  python stt_test.py last <name>      Tempo mit 1 bis 96 Anfragen gleichzeitig
  python stt_test.py bericht          Wortfehler ausrechnen (braucht jiwer und num2words, keine GPU)

Testdaten sind oeffentlich, die Dateien vorher nach workspace/stt legen (oder STT_DIR setzen):
  fleurs.parquet   google/fleurs @ 70bb2e84b976b7e960aa89f1c648e09c59f894dd, parquet-data/de_de/test-00000-of-00001.parquet (CC-BY-4.0)
  vox.parquet      facebook/voxpopuli @ 42f01879c780b4a2e90ec0b4f616c2ece526e4f1, de/test-00000-of-00001.parquet (CC0)

FLEURS sind vorgelesene Saetze, VoxPopuli Reden im EU-Parlament. In VoxPopuli passen einzelne Texte nicht zum Ton,
die Fehlerquote faellt dort fuer jedes Modell zu hoch aus. Zum Vergleichen reicht es.
Vor dem Vergleich werden Zahlen ausgeschrieben und Satzzeichen entfernt: "12 %" und "zwoelf Prozent" gelten als gleich.
"""
import http.client
import io
import json
import os
import pathlib
import re
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

ORDNER = pathlib.Path(os.environ.get("STT_DIR", pathlib.Path(__file__).resolve().parent.parent / "workspace" / "stt"))
PORT = int(os.environ.get("STT_PORT", 8030))
SAETZE = (("fleurs", "fleurs.parquet", "raw_transcription", "transcription"), ("voxpopuli", "vox.parquet", "raw_text", "normalized_text"))
HOECHSTENS = 900  # Aufnahmen je Satz
LANG = ((0, 10), (150, 60))  # lange Aufnahmen: ab welcher Aufnahme, wie viele Minuten
_local = threading.local()


def daten():
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf

    gold = []
    for name, datei, feld, ersatz in SAETZE:
        tabelle = pq.read_table(ORDNER / datei)
        (ORDNER / name).mkdir(exist_ok=True)
        alle = []
        for z in range(tabelle.num_rows):
            r = {k: tabelle[k][z].as_py() for k in tabelle.column_names}
            text = r.get(feld) or r.get(ersatz)
            if not text or not text.strip() or r.get("is_gold_transcript") is False:
                continue
            ton, rate = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
            ton = ton if ton.ndim == 1 else ton.mean(1)
            if len(ton) / rate < 1:
                continue
            pfad = f"{name}/{len(alle):04d}.wav"
            sf.write(ORDNER / pfad, ton, rate, subtype="PCM_16")
            alle.append((ton, rate, text))
            gold.append({"datei": pfad, "satz": name, "s": round(len(ton) / rate, 2), "text": text})
            if len(alle) >= HOECHSTENS:
                break
        for k, minuten in LANG:  # viele Beitraege hintereinander, dazwischen 0,4 s Pause
            teile, texte, s = [], [], 0
            while s < minuten * 60:
                ton, rate, text = alle[k % len(alle)]
                teile += [ton, np.zeros(int(0.4 * rate), "float32")]
                texte.append(text)
                s += len(ton) / rate + 0.4
                k += 1
            pfad = f"{name}-lang{minuten}.wav"
            sf.write(ORDNER / pfad, np.concatenate(teile), rate, subtype="PCM_16")
            gold.append({"datei": pfad, "satz": f"{name}-lang{minuten}", "s": round(s), "text": " ".join(texte)})
    with open(ORDNER / "gold.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(g, ensure_ascii=False) + "\n" for g in gold)
    print(f"{len(gold)} Aufnahmen, {sum(g['s'] for g in gold) / 60:.0f} Minuten")


def lies_gold():
    with open(ORDNER / "gold.jsonl", encoding="utf-8") as f:
        return [json.loads(z) for z in f]


def senden(pfad, felder):
    grenze = uuid.uuid4().hex
    teile = [f'--{grenze}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
             for k, v in (("model", "stt"), ("language", "de"), ("temperature", "0"), *felder)]
    kopf = f'--{grenze}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n'
    body = b"".join(teile) + kopf.encode() + (ORDNER / pfad).read_bytes() + f"\r\n--{grenze}--\r\n".encode()
    if getattr(_local, "conn", None) is None:
        _local.conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=900)
    start = time.perf_counter()
    _local.conn.request("POST", "/v1/audio/transcriptions", body, {"Content-Type": f"multipart/form-data; boundary={grenze}"})
    antwort = _local.conn.getresponse()
    roh = antwort.read()
    if antwort.status != 200:
        raise RuntimeError(f"{antwort.status} {roh[:300]!r}")
    return json.loads(roh), time.perf_counter() - start


def schreibe(pfad, *felder):
    try:
        return senden(pfad, felder)
    except (OSError, http.client.HTTPException):  # der Server schliesst ruhende Verbindungen
        _local.conn = None
        return senden(pfad, felder)


def werte(name):
    gold = lies_gold()
    kurz, lang = [g for g in gold if "lang" not in g["satz"]], [g for g in gold if "lang" in g["satz"]]
    with open(ORDNER / f"text-{name}.jsonl", "w", encoding="utf-8") as f, ThreadPoolExecutor(16) as pool:
        def merke(g, r, s):
            f.write(json.dumps({"datei": g["datei"], "text": r["text"], "s": round(s, 3)}, ensure_ascii=False) + "\n")
        for g, (r, s) in zip(kurz, pool.map(lambda g: schreibe(g["datei"]), kurz)):
            merke(g, r, s)
        for g in lang:
            r, s = schreibe(g["datei"])
            merke(g, r, s)
            print(f"{name} {g['datei']}: {g['s'] / 60:.0f} Minuten Ton in {s:.1f} s", flush=True)


def last(name):
    gold = [g for g in lies_gold() if "lang" not in g["satz"]]
    for n in (1, 8, 32, 96):
        zeiten, start = [], time.perf_counter()

        def arbeit(i):
            while time.perf_counter() - start < 15:
                g = gold[i % len(gold)]
                zeiten.append((schreibe(g["datei"])[1], g["s"]))
                i += n

        with ThreadPoolExecutor(n) as pool:
            list(pool.map(arbeit, range(n)))
        dauer, z = time.perf_counter() - start, sorted(s for s, _ in zeiten)
        print(json.dumps({"name": name, "gleichzeitig": n, "sekunden_ton_je_sekunde": round(sum(t for _, t in zeiten) / dauer),
                          "p50_ms": round(1000 * z[len(z) // 2]), "p95_ms": round(1000 * z[int(0.95 * len(z))])}), flush=True)


def norm(t):
    from num2words import num2words

    wort = lambda x: num2words(x, lang="de")
    t = t.lower().replace("ß", "ss").replace("%", " prozent ").replace("€", " euro ").replace("&", " und ")
    t = re.sub(r"(?<=\d)[. ](?=\d{3}\b)", "", t)
    t = re.sub(r"\d+,\d+", lambda m: wort(float(m[0].replace(",", "."))), t)
    t = re.sub(r"\d+", lambda m: wort(int(m[0])) if len(m[0]) < 13 else m[0], t).replace("ß", "ss")
    return " ".join(re.sub(r"[^\w]+|_", " ", t.replace("'", "").replace("’", "")).split())


def bericht():
    import jiwer

    gold = {g["datei"]: g for g in lies_gold()}
    print("| Modell | Aufnahmen | Anzahl | Wortfehler % | davon fehlende Woerter % |\n|---|---|---|---|---|")
    for p in sorted(ORDNER.glob("text-*.jsonl")):
        with open(p, encoding="utf-8") as f:
            texte = {z["datei"]: z["text"] for z in map(json.loads, f)}
        for satz in dict.fromkeys(g["satz"] for g in gold.values()):
            da = [d for d in texte if gold[d]["satz"] == satz]
            if da:
                r = jiwer.process_words([norm(gold[d]["text"]) for d in da], [norm(texte[d]) or "-" for d in da])
                woerter = r.hits + r.substitutions + r.deletions
                print(f"| {p.stem[5:]} | {satz} | {len(da)} | {100 * r.wer:.2f} | {100 * r.deletions / woerter:.2f} |")


if __name__ == "__main__":
    befehl = {"daten": daten, "bericht": bericht, "werte": werte, "last": last}.get(sys.argv[1] if len(sys.argv) > 1 else "")
    if not befehl:
        sys.exit(__doc__)
    befehl(*sys.argv[2:])
