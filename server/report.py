#!/usr/bin/env python3
"""Sucht den naechsten Lauf, der noch keinen PR hat, und packt Bericht und Logs dazu. Wird von gpu.ps1 aufgerufen.

Ein Lauf ist alles, was ohne Pause von mehr als 5 Minuten bei Darkstar, Reranker, Muse oder Qwen4 ankommt (API, embed und bench).
Er ist abgeschlossen, sobald danach 5 Minuten Ruhe war.

  report.py                 packt den naechsten abgeschlossenen Lauf, gibt eine JSON-Zeile aus oder nichts
  report.py --final         nimmt auch einen Lauf, dessen 5 Minuten noch nicht um sind (vor dem Loeschen)
  report.py --fertig ZEIT   merkt sich, dass bis hierhin berichtet ist
"""
import argparse
import collections
import csv
import gzip
import ipaddress
import json
import os
import pathlib
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
from datetime import datetime

PAUSE = 300
HERE = pathlib.Path(__file__).resolve().parent
STATE = pathlib.Path("/opt/logs/berichtet-bis")
ARCHIVE = "/opt/bericht.tar.gz"
# Die PRs landen in einem oeffentlichen Repo. Was hier passt, wird vorher ersetzt.
IPV4 = re.compile(r"(?<![\d.])\d{1,3}(?:\.\d{1,3}){3}(?!\d|\.\d)")
IPV4_HOST = re.compile(r"(?<![\w-])\d{1,3}(?:-\d{1,3}){3}(?=\.[a-z])")  # Hostnamen wie 94-237-1-2.fi-hel2.upcloud.host
IPV6 = re.compile(r"(?<![\w:])[0-9a-fA-F]{0,4}(?::[0-9a-fA-F]{0,4}){2,7}(?![\w:])")
OTHER = [(re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "<MAIL>"),
         (re.compile(r"\bsk-[\w-]{8,}"), "<KEY>"),
         (re.compile(r"""(input_value=|['"](?:input|messages|content|prompt|arguments|query|documents)['"]: ?).*"""), r"\1<TEXT>")]  # Fehlermeldungen zitieren manchmal die Eingabe
REQUEST = re.compile(r'^(\d+\.\d+) .*"POST /v1/\S+ HTTP/[\d.]+" (\d{3})')


def find_run(since, final):
    """Erster Lauf nach since: (Anfang, Ende, Anfragen, davon Fehler) oder None."""
    cmd = ["journalctl", "-q", "--no-pager", "-o", "short-unix", "--since", f"@{since}", "CONTAINER_NAME=emb", "CONTAINER_NAME=rerank", "CONTAINER_NAME=muse", "CONTAINER_NAME=qwen4"]
    start = end = None
    total = errors = 0
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, errors="replace") as p:
        for line in p.stdout:
            m = REQUEST.match(line)
            if not m:
                continue
            t = float(m[1])
            if end is not None and t - end > PAUSE:
                p.terminate()
                break
            start = t if start is None else start
            end = t
            total += 1
            errors += m[2] >= "400"
    if end is None or (not final and time.time() - end <= PAUSE):
        return None
    return start, end, total, errors


def gpu_rows(path, start, end):
    """Messwerte waehrend des Laufs, dazu die Zahl der Zeilen, in denen die GPU nicht geantwortet hat."""
    good, bad = [], 0
    for r in csv.DictReader(path.open(encoding="utf-8")):
        if start - 10 <= datetime.fromisoformat(r["zeit"]).timestamp() <= end + 10:
            try:
                good.append({k: float(r[k]) for k in ("utilization.gpu", "memory.used", "temperature.gpu", "power.draw")})
            except (TypeError, ValueError):
                bad += 1
    return good, bad


def tokens(path, model, metric="prompt_tokens_total"):
    """Summe der Zuwaechse, damit ein Neustart von vLLM (Zaehler wieder bei 0) nicht stoert."""
    last, total = None, 0.0
    for line in path.open(encoding="utf-8"):
        if f" vllm:{metric}{{" in line and f'model_name="{model}"' in line:
            value = float(line.rsplit(" ", 1)[1])
            total += value - last if last is not None and value >= last else value if last is not None else 0
            last = value
    return total


def count(path, pattern):
    return sum(bool(re.search(pattern, line)) for line in path.open(encoding="utf-8", errors="replace"))


def anonymize(folder):
    """Ersetzt IPs (gleiche IP, gleiche Nummer), Mailadressen, Keys und zitierte Eingaben in allen Dateien."""
    seen = {}

    def ip(m):
        try:
            addr = ipaddress.ip_address(m[0].replace("-", "."))
        except ValueError:
            return m[0]  # Uhrzeit, PCI-Adresse oder Aehnliches
        if addr.is_loopback or addr.is_unspecified:
            return m[0]
        return f"<IP-{seen.setdefault(addr, len(seen) + 1)}>"

    for path in [f for f in folder.rglob("*") if f.is_file()]:
        clean = path.with_name(path.name + ".neu")
        with path.open(encoding="utf-8", errors="replace") as src, clean.open("w", encoding="utf-8") as dst:
            for line in src:
                for pattern in (IPV4, IPV4_HOST, IPV6):
                    line = pattern.sub(ip, line)
                for pattern, text in OTHER:
                    line = pattern.sub(text, line)
                dst.write(line)
        clean.replace(path)


def write_report(out, run, since, until):
    start, end, total, errors = run
    fmt = lambda t, f="%d.%m.%Y %H:%M:%S": datetime.fromtimestamp(t).strftime(f)
    variant = subprocess.run(["docker", "inspect", "-f", "{{.Config.Labels.variant}}, {{.Config.Image}}", "emb"],
                             capture_output=True, text=True).stdout.strip()
    api = collections.Counter()
    for line in (out / "caddy.log").open(encoding="utf-8", errors="replace"):
        if '"handled request"' in line:
            entry = json.loads(line[line.index("{"):])
            api["/v1/" if entry["request"]["uri"].startswith("/v1/") else "fremd", entry["status"]] += 1
    codes = lambda kind: ", ".join(f"{n}x {s}" for (k, s), n in sorted(api.items()) if k == kind) or "keine"
    metrics = out / "vllm-metrics.txt"
    good, bad = gpu_rows(out / "gpu.csv", start, end)

    rows = [("Lauf", f"{fmt(start)} bis {fmt(end)} ({(end - start) / 60:.1f} min)"),
            ("Logs", f"{fmt(since) if since else 'Serverstart'} bis {fmt(until)}"),
            ("Variante", variant or "unbekannt"),
            ("Anfragen an vLLM", f"{total}, davon {errors} mit Fehler"),
            ("Tokens Embedding", f"{tokens(metrics, 'emb'):.0f}"),
            ("Tokens Reranker", f"{tokens(metrics, 'rerank'):.0f}"),
            ("Tokens Muse", f"{tokens(metrics, 'muse'):.0f} gelesen, "
                            f"{tokens(metrics, 'muse', 'generation_tokens_total'):.0f} geschrieben"),
            ("Tokens Qwen4", f"{tokens(metrics, 'qwen4'):.0f} gelesen, "
                             f"{tokens(metrics, 'qwen4', 'generation_tokens_total'):.0f} geschrieben"),
            ("Öffentliche API", codes("/v1/")),
            ("Fremde Zugriffe (gesperrt)", codes("fremd"))]
    if good:
        avg = lambda k: sum(r[k] for r in good) / len(good)
        top = lambda k: max(r[k] for r in good)
        rows += [("GPU-Auslastung", f"im Schnitt {avg('utilization.gpu'):.0f} %, höchstens {top('utilization.gpu'):.0f} %"),
                 ("GPU-Speicher", f"höchstens {top('memory.used') / 1024:.1f} GiB"),
                 ("Leistung", f"im Schnitt {avg('power.draw'):.0f} W, höchstens {top('power.draw'):.0f} W"),
                 ("Temperatur", f"höchstens {top('temperature.gpu'):.0f} °C")]
    rows += [("GPU ohne Antwort", f"{bad} Messungen"),
             ("GPU-Fehler (Xid)", count(out / "kernel.log", "NVRM: Xid")),
             ("Fehlerzeilen vLLM", count(out / "vllm.log", r"\bERROR\b|Traceback")),
             ("Fehlerzeilen Reranker", count(out / "rerank.log", r"\bERROR\b|Traceback")),
             ("Fehlerzeilen Muse", count(out / "muse.log", r"\bERROR\b|Traceback")),
             ("Fehlerzeilen Qwen4", count(out / "qwen4.log", r"\bERROR\b|Traceback")),
             ("Fehlerzeilen LiteLLM", count(out / "litellm.log", r"\bERROR\b|Traceback"))]
    (out / "bericht.md").write_text(
        "| | |\n|---|---|\n" + "".join(f"| {k} | {v} |\n" for k, v in rows), encoding="utf-8")
    return f"Lauf {fmt(start, '%d.%m.%Y %H:%M')} bis {fmt(end, '%H:%M')}, {total} Anfragen"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--fertig", type=int)
    a = ap.parse_args()
    if a.fertig:
        STATE.write_text(str(a.fertig))
        return
    since = int(STATE.read_text()) if STATE.exists() else 0
    run = find_run(since, a.final)
    if not run:
        return
    until = min(int(run[1] + PAUSE), int(time.time()) + 1)
    with tempfile.TemporaryDirectory() as tmp:
        out = pathlib.Path(tmp)
        env = {**os.environ, "VON": str(since), "BIS": str(until), "ZIEL": tmp}
        subprocess.run([HERE / "logs.sh"], env=env, check=True, stdout=subprocess.DEVNULL)
        title = write_report(out, run, since, until)
        (out / "alles.log").unlink()  # SSH-Logins und Interna des Servers bleiben lokal, der Rest steht in den anderen Dateien
        anonymize(out)
        for f in out.rglob("*"):  # GitHub nimmt hoechstens 100 MB pro Datei
            if f.is_file() and f.stat().st_size > 20e6:
                with f.open("rb") as src, gzip.open(f"{f}.gz", "wb") as dst:
                    shutil.copyfileobj(src, dst)
                f.unlink()
        with tarfile.open(ARCHIVE, "w:gz") as tar:
            tar.add(out, ".")
    name = datetime.fromtimestamp(run[0]).strftime("%Y-%m-%d_%H%M%S")
    print(json.dumps({"name": name, "titel": title, "bis": until}))


if __name__ == "__main__":
    main()
