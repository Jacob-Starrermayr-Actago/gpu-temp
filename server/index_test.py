"""Baut einen DiskANN-Index ueber die Vektoren aus embed_test.py und sucht damit dieselben Fragen.

  python index_test.py <name>   zum Beispiel nvfp4-4b, braucht kurz-<name>-1024.f16 und fragen-<name>.npy

Laeuft in einem eigenen Postgres-Container mit pgvector 0.8.7 und pgvectorscale 0.9.1: ohne Netz, mit eigenem Volume, begrenztem
RAM und niedriger CPU-Prioritaet, also auch neben anderer Arbeit. Das Ergebnis (treffer-<name>-diskann-1024.npy) nimmt
"embed_test.py bericht" mit auf.

  INDEX_SSH    ssh-Befehl zu einem anderen Rechner, dann laeuft nur der Container dort, zum Beispiel "ssh nutzer@rechner"
  INDEX_IMAGE  fertiges Image mit beiden Erweiterungen, sonst wird eins gebaut
  INDEX_NAME   Name des Containers, sonst pgtest
  INDEX_KERNE  Kerne fuer den Container, sonst 2-7

Aufraeumen: docker rm -f -v <Name>
"""
import json
import os
import shlex
import subprocess
import sys
import time

import numpy as np

from embed_test import OUT, TIEFE, read

DIM = 1024
BASE = "pgvector/pgvector:pg17@sha256:b513c48566e4777cd3370451400000c78eda6a08131d68f4c31d4a76f27bd8fd"
DEB = "https://github.com/timescale/pgvectorscale/releases/download/0.9.1/pgvectorscale-0.9.1-pg17-amd64.zip"
DEB_SHA = "0e1594f09ec2f648be77e9bc8a0dced1a1f2fa8961c53a2c3fe54d7080c10c2b"
DOCKERFILE = f"""FROM {BASE}
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl unzip && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL -o /tmp/v.zip {DEB} && echo "{DEB_SHA}  /tmp/v.zip" | sha256sum -c && unzip -q /tmp/v.zip -d /tmp/v && dpkg -i $(ls /tmp/v/*.deb | grep -v dbgsym)
"""
INDEX = ("CREATE INDEX t_diskann ON t USING diskann (embedding vector_cosine_ops, area_labels) "
         "WITH (num_neighbors = 50, search_list_size = 100, max_alpha = 1.2)")
SSH = shlex.split(os.environ.get("INDEX_SSH", ""))
IMAGE = os.environ.get("INDEX_IMAGE", "")
BOX = os.environ.get("INDEX_NAME", "pgtest")
CORES = os.environ.get("INDEX_KERNE", "2-7")
name = sys.argv[1]


def docker(*args):
    return [*SSH, shlex.join(["docker", *args])] if SSH else ["docker", *args]


def sh(*args, text="", check=True):
    p = subprocess.run(docker(*args), input=text.encode(), stdout=subprocess.PIPE, stderr=None if check else subprocess.DEVNULL)
    if check and p.returncode:
        raise SystemExit(f"docker {args[0]} fehlgeschlagen")
    return p.stdout.decode() if p.returncode == 0 else None


def psql(sql):
    return sh("exec", "-i", BOX, "psql", "-U", "postgres", "-X", "-q", "-A", "-t", "-F", "|", "-v", "ON_ERROR_STOP=1", text=sql)


def step(text):
    print(f"{time.strftime('%H:%M:%S')} {text}", flush=True)


def start():
    if sh("inspect", BOX, check=False) is not None:
        return
    image = IMAGE
    if not image:
        image = "pgtest"
        sh("build", "-q", "-t", image, "-", text=DOCKERFILE)
    sh("run", "-d", "--name", BOX, "--network", "none", "--cpuset-cpus", CORES, "--cpu-shares", "128", "--memory", "10g", "--memory-swap", "10g",
       "--shm-size", "5g", "-e", "POSTGRES_HOST_AUTH_METHOD=trust", image, "postgres", "-c", "shared_buffers=2GB",
       "-c", "maintenance_work_mem=4GB", "-c", "max_parallel_maintenance_workers=6", "-c", "max_wal_size=8GB", "-c", "random_page_cost=1.1",
       "-c", "wal_level=minimal", "-c", "max_wal_senders=0", "-c", "fsync=off")  # Wegwerf-Datenbank, schont die Platte
    ready = 0  # beim ersten Start faehrt Postgres einmal hoch und wieder runter
    while ready < 5:
        ready = ready + 1 if sh("exec", BOX, "pg_isready", "-U", "postgres", check=False) else 0
        time.sleep(1)


def load(label):
    psql("CREATE EXTENSION IF NOT EXISTS vectorscale CASCADE; DROP TABLE IF EXISTS t; "
         f"CREATE UNLOGGED TABLE t (nr int, area_labels smallint[], embedding halfvec({DIM}));")
    vectors = np.memmap(OUT / f"kurz-{name}-{DIM}.f16", "<f2", "r").reshape(-1, DIM)
    assert len(vectors) == len(label)
    row = np.dtype([("n", ">i2"), ("l1", ">i4"), ("nr", ">i4"), ("l2", ">i4"), ("feld", ">i4", 5), ("l3", ">i4"), ("label", ">i2"),
                    ("l4", ">i4"), ("dim", ">i2"), ("null", ">i2"), ("v", ">f2", DIM)])
    p = subprocess.Popen(docker("exec", "-i", BOX, "psql", "-U", "postgres", "-X", "-q", "-c", "COPY t FROM STDIN (FORMAT binary)"),
                         stdin=subprocess.PIPE)
    p.stdin.write(b"PGCOPY\n\xff\r\n\0" + bytes(8))
    for s in range(0, len(vectors), 20_000):
        part = vectors[s : s + 20_000]
        a = np.zeros(len(part), row)
        a["n"], a["l1"], a["nr"], a["l2"], a["l3"] = 3, 4, np.arange(s, s + len(part)), 26, 2
        a["feld"] = (1, 0, 21, 1, 1)  # Array mit einer Dimension, ohne NULL, smallint, 1 Element, ab 1
        a["label"], a["l4"], a["dim"], a["v"] = label[s : s + len(part)], 4 + 2 * DIM, DIM, part
        p.stdin.write(a.tobytes())
    p.stdin.write(b"\xff\xff")
    p.stdin.close()
    if p.wait():
        raise SystemExit("Laden fehlgeschlagen")
    # DiskANN kann keine UNLOGGED-Tabelle. Zufaellige Reihenfolge wie beim Einbetten in die echte Tabelle, sonst laege jedes Gebiet am Stueck.
    psql(f"CREATE TABLE m AS SELECT nr, area_labels, embedding::vector({DIM}) AS embedding FROM t ORDER BY md5(nr::text); "
         "DROP TABLE t; ALTER TABLE m RENAME TO t; ALTER TABLE t ADD PRIMARY KEY (nr); ANALYZE t;")


def search(questions, ask, label_of, limit, rescore):
    sql = [f"SET diskann.query_search_list_size = 50; SET diskann.query_rescore = {rescore}; SET enable_seqscan = off;"]
    for i, q in enumerate(questions):
        v = "[" + ",".join(f"{x:.7g}" for x in ask[i]) + "]"
        sql.append(f"SELECT {i}, (SELECT string_agg(nr::text, ',' ORDER BY d) FROM (SELECT nr, embedding <=> '{v}'::vector AS d FROM t "
                   f"WHERE area_labels && '{{{label_of[q['gebiet']]}}}'::smallint[] ORDER BY embedding <=> '{v}'::vector LIMIT {limit}) x);")
    hits = np.full((len(questions), TIEFE), -1, np.int32)
    for line in psql("\n".join(sql)).splitlines():
        i, found = line.split("|")
        found = [int(x) for x in found.split(",") if x]
        hits[int(i), : len(found)] = found
    return hits


def main():
    questions, areas = read("fragen.jsonl.gz"), np.array([a for a, _ in read("texte.jsonl.gz")])
    label_of = {a: i + 1 for i, a in enumerate(np.unique(areas))}
    label = np.vectorize(label_of.get)(areas)
    ask = np.load(OUT / f"fragen-{name}.npy")[:, :DIM]
    ask = ask / np.linalg.norm(ask, axis=1, keepdims=True)
    start()
    if psql("SELECT count(*) FROM pg_class WHERE relname = 't_diskann'").strip() != "1":
        step("lade Vektoren")
        load(label)
        step("baue den Index")
        began = time.time()
        psql("SET max_parallel_maintenance_workers = 6; " + INDEX + ";")
        step(f"Index fertig nach {(time.time() - began) / 60:.1f} min")
        (OUT / f"index-{name}.json").write_text(json.dumps({"minuten": round((time.time() - began) / 60, 1)}), encoding="utf-8")
    plan = psql("SET enable_seqscan = off; EXPLAIN SELECT nr FROM t WHERE area_labels && '{1}'::smallint[] "
                "ORDER BY embedding <=> (SELECT embedding FROM t LIMIT 1) LIMIT 60;")
    if "t_diskann" not in plan:
        raise SystemExit("Die Suche nimmt den Index nicht:\n" + plan)
    print("Groesse:", psql("SELECT pg_size_pretty(pg_relation_size('t_diskann'))").strip(), flush=True)
    # Der Server holt dreimal so viele Treffer wie Kandidaten, 300 reichen also fuer 100. Nachsortiert werden dort 60.
    for limit, rescore, kind in ((300, 60, "diskann"), (600, 600, "diskann600")):
        np.save(OUT / f"treffer-{name}-{kind}-{DIM}.npy", search(questions, ask, label_of, limit, rescore))
        step(f"gesucht: {limit} Treffer, {rescore} nachsortiert")
    exact = np.load(OUT / f"treffer-{name}-{DIM}.npy")
    found = np.load(OUT / f"treffer-{name}-diskann-{DIM}.npy")
    share = np.mean([len(set(a[:10]) & set(b[:10])) / 10 for a, b in zip(exact, found)])
    print(f"Von den exakten Top 10 findet der Index {100 * share:.1f} %", flush=True)


main()
