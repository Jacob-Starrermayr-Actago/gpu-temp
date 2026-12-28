"""Vergleicht Modelle, die Namen, Adressen und andere persoenliche Angaben finden: Treffer, Fehlalarme, Tempo.

  python pii_test.py treffer <modell> [--stueck 250]   alle Texte durchgehen, Stellen mit Sicherheit speichern (GPU)
  python pii_test.py tempo <modell> [--geraet cpu]     Zeit fuer ein Fenster mit 2000 Zeichen, einzeln und gebuendelt
  python pii_test.py last <url> --gleich 1 8 32        ganzer Presidio-Dienst unter Last: Zeichen/s und Wartezeit
  python pii_test.py bericht                           auswerten, braucht keine GPU

Daten in $PII (sonst workspace/pii): gold.jsonl mit {"id", "satz", "teil": "dev"|"test", "text", "spans": [[von, bis, Typ]], "egal"},
modelle/<ordner> und wahlweise labels.json mit {"<modell>": {"labels": {Label: Typ}, "schwellen": {Label: Wert}}}.
Die Texte werden zerlegt wie in Presidio: 250 Zeichen mit 50 Ueberlappung, an Wortgrenzen.
"""
import argparse
import json
import math
import os
import pathlib
import re
import time
from collections import defaultdict

HERE = pathlib.Path(__file__).resolve().parent
PII = pathlib.Path(os.environ.get("PII", HERE.parent / "workspace" / "pii"))
LABELS = {"person": "PERSON", "address": "LOCATION", "date of birth": "DATE_TIME", "username": "USERNAME", "medication": "MEDICATION",
          "medical condition": "MEDICAL_CONDITION", "medical procedure": "MEDICAL_PROCEDURE"}
EIGEN = json.loads((PII / "labels.json").read_text(encoding="utf-8")) if (PII / "labels.json").exists() else {}
# Name: (Ordner, Bauart). "+org" fragt zusaetzlich nach Organisationen und wirft sie weg, damit sie nicht als Person gelten.
MODELLE = {"prod": ("prod", "gliner"), "prod+org": ("prod", "gliner"), "nobody": ("nobody", "gliner"), "nobody+org": ("nobody", "gliner"),
           "gliner2-pii": ("gliner2-pii", "gliner2"), "gliner2-pii+org": ("gliner2-pii", "gliner2"), "gliner25": ("gliner25", "gliner2"),
           "gliner25+org": ("gliner25", "gliner2"), "privacy": ("privacy", "token")}
GEBURT = re.compile(r"\d{1,2}\.\s?\d{1,2}\.|\d{1,2}/\d{1,2}/|\d{4}-\d{1,2}-\d{1,2}|\d{1,2}\.?\s+[^\W\d_]{3,}\.?\s+\d{2,4}")
GRUPPEN = {"FIRSTNAME": "PERSON", "MIDDLENAME": "PERSON", "LASTNAME": "PERSON", "STREET": "LOCATION", "BUILDINGNUMBER": "LOCATION",
           "SECONDARYADDRESS": "LOCATION", "ZIPCODE": "LOCATION", "CITY": "LOCATION", "DATEOFBIRTH": "DATE_TIME", "USERNAME": "USERNAME",
           "ACCOUNTNAME": "USERNAME"}


def stuecke(text, groesse, ueber=50):
    """Wie CharacterBasedTextChunker in Presidio."""
    start, out = 0, []
    while start < len(text):
        ende = min(start + groesse, len(text))
        while ende < len(text) and text[ende] not in " \n":
            ende += 1
        out.append((start, text[start:ende]))
        if ende >= len(text):
            break
        weiter = max(ende - ueber, start + 1)
        while weiter < ende and text[weiter] not in " \n" and text[weiter - 1] not in " \n":
            weiter += 1
        start = weiter
    return out


def doppelte_weg(spans):
    """Die sicherste Stelle bleibt, wenn sich zwei vom gleichen Typ mehr als zur Haelfte ueberdecken."""
    gut = []
    for s in sorted(spans, key=lambda s: -s[3]):
        if not any(s[2] == g[2] and min(s[1], g[1]) - max(s[0], g[0]) > 0.5 * min(s[1] - s[0], g[1] - g[0]) for g in gut):
            gut.append(s)
    return sorted(gut)


class Modell:
    def __init__(self, name, geraet="cuda", halb=False):
        import torch
        self.torch, self.geraet = torch, geraet
        if geraet != "cpu":
            torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GPU_ANTEIL", 1)))  # neben anderer Arbeit begrenzen
        ordner, self.art = MODELLE[name]
        self.labels = dict(EIGEN.get(name.split("+")[0], {}).get("labels", LABELS))
        if "+org" in name:
            self.labels["organization"] = None
        pfad = str(PII / "modelle" / ordner)
        if self.art == "gliner":
            from gliner import GLiNER
            self.m = GLiNER.from_pretrained(pfad, map_location=geraet).eval()
        elif self.art == "gliner2":
            from gliner2 import AutoExtractor
            self.m = AutoExtractor.from_pretrained(pfad).to(geraet).eval()
        else:
            from transformers import AutoModelForTokenClassification, AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(pfad)
            self.m = AutoModelForTokenClassification.from_pretrained(pfad, dtype=torch.bfloat16).to(geraet).eval()
            namen = self.m.config.id2label
            self.typen = sorted(set(GRUPPEN.values()))
            self.zuordnung = torch.tensor([[1.0 if GRUPPEN.get(namen[i][2:]) == t else 0.0 for t in self.typen] for i in range(len(namen))], device=geraet)
        if halb:
            self.m = self.m.half()
            if self.art == "gliner":  # In 16 Bit wird aus hoher Sicherheit genau 1,0, dann gewinnt oft der Vorname gegen den ganzen Namen
                forward = self.m.model.forward

                def neu(*args, **kwargs):
                    out = forward(*args, **kwargs)
                    out.logits = out.logits.float()
                    return out

                self.m.model.forward = neu

    def finden(self, texte, schwelle, buendel):
        """Je Text eine Liste aus [von, bis, Typ, Sicherheit, Label]."""
        namen = list(self.labels)
        with self.torch.inference_mode():
            if self.art == "gliner":
                r = self.m.inference(texte, namen, flat_ner=True, threshold=schwelle, multi_label=False, batch_size=buendel)
                return [[[e["start"], e["end"], self.labels[e["label"]], e["score"], e["label"]] for e in x if self.labels.get(e["label"])] for x in r]
            if self.art == "gliner2":
                r = self.m.batch_extract_entities(texte, namen, batch_size=buendel, threshold=schwelle, include_confidence=True, include_spans=True)
                return [[[e["start"], e["end"], self.labels[k], e["confidence"], k] for k, v in x["entities"].items() if self.labels.get(k) for e in v] for x in r]
            return [y for i in range(0, len(texte), buendel) for y in self.token(texte[i : i + buendel], schwelle)]

    def token(self, texte, schwelle):
        e = self.tok(texte, return_tensors="pt", padding=True, return_offsets_mapping=True)
        orte = e.pop("offset_mapping").tolist()
        p = (self.m(**e.to(self.geraet)).logits.float().softmax(-1) @ self.zuordnung).max(-1)
        out = []
        for text, ort, wert, typ in zip(texte, orte, p.values.tolist(), p.indices.tolist()):
            spans = []
            for (a, b), w, t in zip(ort, wert, typ):
                while a < b and text[a].isspace():
                    a += 1
                if a >= b or w < schwelle:
                    continue
                t = self.typen[t]
                if spans and spans[-1][2] == t and re.fullmatch(r"[\s,]{0,2}", text[spans[-1][1] : a]):
                    spans[-1][1] = b
                    spans[-1][3].append(w)
                else:
                    spans.append([a, b, t, [w]])
            # Ein Ort allein ist keine Anschrift: Es braucht Strasse oder Postleitzahl, also eine Ziffer.
            out.append([[a, b, t, sum(w) / len(w), t] for a, b, t, w in spans if t != "LOCATION" or re.search(r"\d", text[a:b])])
        return out


def lesen():
    return [json.loads(z) for z in (PII / "gold.jsonl").open(encoding="utf-8")]


def treffer(name, groesse, schwelle=0.1):
    gold, m = lesen(), Modell(name)
    alle = [(i, v, t) for i, g in enumerate(gold) for v, t in stuecke(g["text"], groesse)]
    alle.sort(key=lambda x: len(x[2]))  # aehnlich lange zusammen, spart Fuellzeichen
    began = time.perf_counter()
    gefunden = defaultdict(list)
    for s in range(0, len(alle), 4096):
        teil = alle[s : s + 4096]
        for (i, v, t), spans in zip(teil, m.finden([t for _, _, t in teil], schwelle, 32)):
            gefunden[i] += [[a + v, b + v, typ, w, label] for a, b, typ, w, label in spans]  # erst nach doppelte_weg runden
    ziel = PII / "treffer" / (name + ("" if groesse == 250 else f"-{groesse}") + ".jsonl")
    ziel.parent.mkdir(exist_ok=True)
    with ziel.open("w", encoding="utf-8", newline="\n") as f:
        for i, g in enumerate(gold):
            spans = [[a, b, typ, round(w, 4), label] for a, b, typ, w, label in doppelte_weg(gefunden[i])]
            f.write(json.dumps({"id": g["id"], "spans": spans}, ensure_ascii=False) + "\n")
    print(f"{ziel.stem}: {len(alle)} Stuecke in {time.perf_counter() - began:.0f} s", flush=True)


def mcnemar(a, b):
    nur_a, nur_b = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))
    n = nur_a + nur_b
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(nur_a, nur_b) + 1)) / 2**n) if n else 1.0


def gedeckt(von, bis, spans):
    """Ist die ganze Stelle verdeckt? Sonst bliebe ein Rest im Klartext."""
    offen = [(von, bis)]
    for a, b, *_ in spans:
        offen = [(x, y) for u, o in offen for x, y in ((u, min(o, a)), (max(u, b), o)) if x < y]
    return not offen


def zaehlen(gold, spans, typ, grenze):
    """(je Stelle: ganz verdeckt?), Zahl der Treffer, Zahl der Fehlalarme"""
    ja, gut, falsch = [], 0, 0
    for g in gold:
        meine = [s for s in spans[g["id"]] if s[2] == typ and s[3] >= grenze]
        soll = [s for s in g["spans"] if s[2] == typ]
        ja += [gedeckt(a, b, meine) for a, b, _ in soll]
        for a, b, *_ in meine:
            if any(a < y and x < b for x, y, _ in soll):
                gut += 1
            elif not any(a < y and x < b for x, y in g["egal"]):
                falsch += 1
    return ja, gut, falsch


def tabelle(kopf, zeilen):
    return "\n".join("| " + " | ".join(map(str, z)) + " |" for z in [kopf, ["---"] * len(kopf), *zeilen]) + "\n"


def bericht():
    gold = lesen()
    namen = sorted(p.stem for p in (PII / "treffer").glob("*.jsonl"))
    alle = {}
    for n in namen:
        alle[n] = {z["id"]: z["spans"] for z in map(json.loads, (PII / "treffer" / f"{n}.jsonl").open(encoding="utf-8"))}
        for i, text in ((g["id"], g["text"]) for g in gold):
            alle[n][i] = [s for s in alle[n][i] if s[2] != "DATE_TIME" or GEBURT.search(text[s[0] : s[1]])]
    prod = EIGEN.get("prod", {}).get("schwellen", {}).get("person", 0.5)
    stufen = [x / 100 for x in range(10, 100, 2)] + [0.99, 0.995, 0.999]
    out = [f"# Personen finden\n\nGefunden zaehlt nur, wenn der ganze Name verdeckt ist. PROD nimmt die Schwelle {prod}. Die anderen Schwellen kommen aus dem "
           "Teil dev: die hoechste, mit der ein Modell dort mindestens so viele Namen findet wie PROD. Gemessen ist auf dem Teil test.\n"]
    for satz in ("urteile", "nachrichten", "schreiben"):
        dev, test = ([g for g in gold if g["satz"] == satz and g["teil"] == t] for t in ("dev", "test"))
        zeichen = sum(len(g["text"]) for g in test)
        quote = lambda ja: sum(ja) / len(ja)
        ziel = quote(zaehlen(dev, alle["prod"], "PERSON", prod)[0])
        basis = zaehlen(test, alle["prod"], "PERSON", prod)[0]
        zeilen = []
        for n in namen:
            kurve = [(s, quote(zaehlen(dev, alle[n], "PERSON", s)[0])) for s in stufen]
            gleich = max((s for s, q in kurve if q >= ziel), default=None)
            grenze = prod if n == "prod" else gleich or stufen[0]
            ja, gut, falsch = zaehlen(test, alle[n], "PERSON", grenze)
            zeilen.append([n, f"{grenze:g}" + ("" if n == "prod" or gleich else " (erreicht PROD nicht)"), f"{100 * quote(ja):.1f}", f"{mcnemar(ja, basis):.3f}",
                           f"{100 * gut / max(gut + falsch, 1):.1f}", falsch, f"{1e5 * falsch / zeichen:.1f}"])
        out.append(f"## {satz}: {len(basis)} Namen in {zeichen} Zeichen\n\n" + tabelle(["Modell", "Schwelle", "gefunden %", "p gegen PROD", "davon richtig %", "Fehlalarme", "Fehlalarme je 100.000 Zeichen"], zeilen))
        out.append("Bei festen Schwellen, gefunden % / richtig %:\n\n" + tabelle(["Modell", *(s := [0.3, 0.4, 0.5, 0.7, 0.9])], [
            [n, *(f"{100 * quote(j):.1f} / {100 * g / max(g + f, 1):.1f}" for x in s for j, g, f in [zaehlen(test, alle[n], "PERSON", x)])] for n in namen]))
    test = [g for g in gold if g["satz"] == "schreiben" and g["teil"] == "test"]
    typen = sorted({s[2] for g in test for s in g["spans"]} - {"PERSON"})
    grenzen = {LABELS.get(k, EIGEN["prod"]["labels"].get(k)): v for k, v in EIGEN["prod"]["schwellen"].items()} if EIGEN else {}
    out.append("## Andere Angaben in den Schreiben\n\nGefunden % / Fehlalarme, bei den Schwellen aus PROD.\n\n" + tabelle(["Modell", *typen], [
        [n, *(f"{100 * sum(j) / len(j):.1f} / {f}" for t in typen for j, _, f in [zaehlen(test, alle[n], t, grenzen.get(t, 0.5))])] for n in namen]))
    text = "\n".join(out)
    (PII / "bericht.md").write_text(text, encoding="utf-8")
    print(text)


def tempo(name, geraet, halb):
    """Ein Fenster mit 2000 Zeichen, wie es die Anwendung schickt: Stueck fuer Stueck wie in Presidio und gebuendelt."""
    text = "\n".join(g["text"] for g in lesen() if g["satz"] == "urteile")
    m = Modell(name, geraet, halb)
    fenster = [[t for _, t in stuecke(text[i : i + 2000], 250)] for i in range(0, 2000 * (4 if geraet == "cpu" else 60), 2000)]
    m.finden(fenster[0], 0.3, 64)
    zeile = {"modell": name, "geraet": geraet, "halb": halb}
    for art in ("einzeln", "gebuendelt"):
        zeiten = []
        for f in fenster:
            t = time.perf_counter()
            [m.finden([x], 0.3, 1) for x in f] if art == "einzeln" else m.finden(f, 0.3, 64)
            zeiten.append(1000 * (time.perf_counter() - t))
        zeiten.sort()
        zeile[art] = {"p50": round(zeiten[len(zeiten) // 2], 1), "p95": round(zeiten[int(0.95 * len(zeiten))], 1)}
    if geraet != "cpu":
        viele = [t for _, t in stuecke(text[:1_000_000], 250)]
        t = time.perf_counter()
        m.finden(viele, 0.3, 128)
        zeile["zeichen_s"] = round(1_000_000 / (time.perf_counter() - t))
        zeile["speicher_mb"] = round(m.torch.cuda.max_memory_allocated() / 1e6)
    print(json.dumps(zeile), flush=True)
    with (PII / "tempo.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(zeile) + "\n")


def last(url, gleich, sekunden, name):
    """So viele Anfragen gleichzeitig, jede mit einem Fenster von 2000 Zeichen. Sobald eine fertig ist, kommt die naechste."""
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    text = "\n".join(g["text"] for g in lesen() if g["satz"] == "urteile")
    fenster = [text[i : i + 2000] for i in range(0, len(text) - 2000, 2000)]

    def eine(f):
        t = time.perf_counter()
        body = json.dumps({"text": f, "language": "de"}).encode()
        with urllib.request.urlopen(urllib.request.Request(url + "/analyze", body, {"content-type": "application/json"}), timeout=300) as r:
            json.load(r)
        return time.perf_counter() - t

    for n in gleich:
        with ThreadPoolExecutor(n) as pool:
            list(pool.map(eine, fenster[-3 * n :]))  # aufwaermen
            start, zeiten = time.perf_counter(), []

            def arbeiten(k):
                i = k
                while time.perf_counter() - start < sekunden:
                    zeiten.append(eine(fenster[i % len(fenster)]))
                    i += n

            list(pool.map(arbeiten, range(n)))
            dauer = time.perf_counter() - start
        zeiten.sort()
        zeile = {"name": name, "gleich": n, "zeichen_s": round(2000 * len(zeiten) / dauer), "p50_ms": round(1000 * zeiten[len(zeiten) // 2]),
                 "p95_ms": round(1000 * zeiten[int(0.95 * len(zeiten))]), "anfragen": len(zeiten)}
        print(json.dumps(zeile), flush=True)
        with (PII / "last.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(zeile) + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("treffer")
    p.add_argument("modell", choices=MODELLE)
    p.add_argument("--stueck", type=int, default=250)
    p = sub.add_parser("tempo")
    p.add_argument("modell", choices=MODELLE)
    p.add_argument("--geraet", default="cuda")
    p.add_argument("--halb", action="store_true", help="16 statt 32 Bit")
    p = sub.add_parser("last")
    p.add_argument("url")
    p.add_argument("--gleich", type=int, nargs="+", default=[1, 8, 32])
    p.add_argument("--sekunden", type=float, default=12)
    p.add_argument("--name", default="")
    sub.add_parser("bericht")
    a = ap.parse_args()
    if a.cmd == "treffer":
        treffer(a.modell, a.stueck)
    elif a.cmd == "tempo":
        tempo(a.modell, a.geraet, a.halb)
    elif a.cmd == "last":
        last(a.url, a.gleich, a.sekunden, a.name)
    else:
        bericht()


if __name__ == "__main__":
    main()
