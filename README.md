<img src="assets/icon.svg" width="64" height="64" alt="">

# GPU_Temp

Mietet eine RTX PRO 6000 bei UpCloud und startet Qwen3-Embedding-8B in 4 Bit (Darkstar NVFP4) mit vLLM.
Auf Wunsch läuft Muse Glimmer 1.5 30B (Chat, Bilder, Videos) auf derselben Karte mit.
Dazu gibt es einen Reranker (Nemotron 3.5 Rerank 8B, Qwen3-Reranker-8B oder -4B, alle NVFP4).
Öffentlich erreichbar über LiteLLM mit API-Key und HTTPS.

**[REZEPTE.md](REZEPTE.md)** fasst zusammen, welche Modelle zusammen auf eine Karte passen, wie schnell und wie gut sie sind: Embedding, Reranker,
OCR, Sprache zu Text, Personendaten und ein Sprachmodell zum Anreichern von Texten.

## Voraussetzungen

Windows mit PowerShell, [uv](https://docs.astral.sh/uv/), ein SSH-Key unter `~\.ssh\id_ed25519` und
[upctl](https://upcloudltd.github.io/upcloud-cli/latest/), angemeldet mit `upctl account login --with-token`.
Für die PRs mit den Logs außerdem [gh](https://cli.github.com/), angemeldet mit `gh auth login`.

## Ablauf

```powershell
.\gpu.ps1 start              # mietet als Spot und richtet alles ein, ab hier kostet es
.\gpu.ps1 rerank             # optional: Reranker dazu starten
.\gpu.ps1 muse               # optional: Muse Glimmer 1.5 dazu starten
.\gpu.ps1 stack              # statt Darkstar und Muse: alle Dienste aus REZEPTE.md auf einer Karte, braucht -DiskGB 200 beim Mieten
.\gpu.ps1 bench              # optional: Suchqualität und Tempo auf Deutsch, Bericht landet in results\
.\gpu.ps1 down               # holt die Logs, löscht dann Server und Disk
```

`start` macht nacheinander `up`, `setup`, `serve` und `gateway`. Bricht es ab, einfach nochmal starten.
Ist keine Karte frei, versucht es `start` eine Stunde lang jede Minute neu (`-WaitMinutes`). Freie Karten zeigt `upctl zone devices`.
`-OnDemand` mietet ohne Unterbrechungsrisiko zum doppelten Preis, `-OrOnDemand` nur, wenn kein Spot frei ist.
`-Hours 8` stellt die Notbremse auf 8 statt 4 Stunden, `-DiskGB 200` mietet eine größere Disk.

## Grundrezept

Qwen3-Embedding-8B in 4 Bit (Darkstar NVFP4), vLLM v0.32.0, stabiler Modus, **1024 Dimensionen**. `start` richtet genau das ein,
`embed` und die API liefern ohne weitere Angabe 1024 Dimensionen, auf Länge 1 normiert.

Gemessen am 23.12.2026 auf einer RTX PRO 6000, nDCG@10 auf Deutsch:

| Dimensionen | GermanDPR | GermanQuAD | Speicher je 1 Mio. Texte (float32) |
|---|---|---|---|
| **1024** | 82,6 | 96,7 | 4,1 GB |
| 4096 | 83,2 | 97,0 | 16,4 GB |

Tempo: 75.000 Token/s bei etwa 200 Token pro Text, 70.000 bei 380, 60.000 bei 3.200. Die GPU rechnet immer alle 4096 Dimensionen aus,
1024 spart also Speicher, Leitung und Suchzeit, aber keine GPU-Zeit. Die Karte hängt dabei am Stromlimit (587 von 600 W).

## API benutzen

Alles läuft auf dem GPU-Server, auf der Gegenseite ist nichts zu installieren:

```
Internet -> Caddy (HTTPS, 443) -> LiteLLM (prüft den Key) -> vLLM
```

`gateway` zeigt die Adresse und legt den Key lokal in `.litellm.env` ab (nicht im Git).

```python
from openai import OpenAI
client = OpenAI(base_url="https://<IP>/v1", api_key="sk-...")
client.embeddings.create(model="qwen3-embedding-8b", input=["Text"])  # 1024 Dimensionen
```

- **Für Durchsatz immer `encoding_format: "base64"` mitschicken**, das OpenAI-Python-Paket macht das von selbst. Als Zahlen
  ist ein Vektor rund 22 KB groß, als base64 5,5 KB. Bei Volllast sind das etwa 65 und 16 Mbit/s, sonst bremst die Leitung
  statt der GPU. 64 Texte pro Anfrage und 16 Anfragen gleichzeitig reichen.
- Andere Größen gehen mit `dimensions`, zum Beispiel 4096. Nie zwei Größen in einem Index mischen.
- Von außen offen sind nur `/v1/embeddings`, `/v1/rerank`, `/v1/chat/completions` und `/v1/models`, alles andere gibt 404. vLLM und LiteLLM hören nur auf 127.0.0.1.
- Ein falscher Key gibt 400 („No connected db"), kein Key gibt 401. Mehrere Keys oder Limits bräuchten Postgres.
- Der Key bleibt gleich, auch auf einem neuen Server, solange `.litellm.env` lokal existiert. Datei löschen und `gateway`
  auf einem neuen Server starten erzeugt einen neuen. Die IP ändert sich nach `down` wahrscheinlich.
- LiteLLM nie auf `latest` stellen: v1.107.0 wurde im Oktober 2026 manipuliert verteilt. Die Version steht fest in `server/config.sh`.

## Reranker

`.\gpu.ps1 rerank` startet einen Reranker neben Darkstar, erreichbar unter `/v1/rerank` im Format von Cohere, Modellname `reranker`:

```python
requests.post("https://<IP>/v1/rerank", headers={"Authorization": "Bearer sk-..."},
              json={"model": "reranker", "query": "Frage", "documents": ["Text A", "Text B"], "top_n": 2})
```

| `-Reranker` | Modell | Lizenz |
|---|---|---|
| `nemotron` (Standard) | Nemotron 3.5 Rerank 8B, Quant von Darkstar, mit genau dieser vLLM-Version vermessen | OpenMDW-1.1 |
| `qwen3` | Qwen3-Reranker-8B, Quant von excpt, auf Deutsch getestet | Apache-2.0 |
| `qwen3-recht` | derselbe, die eingebaute Anweisung nennt deutsche Rechtstexte statt Websuche | Apache-2.0 |
| `qwen3-4b` | Qwen3-Reranker-4B, Quant von Darkstar, mit genau dieser vLLM-Version vermessen | Apache-2.0 |

- Normalerweise läuft nur einer. Sein Anteil am GPU-Speicher ist `RERANK_MEM` in `server/config.sh` (0.12, rund 11 GB).
  Für Vergleiche startet `PORT=8004 ./rerank.sh qwen3-4b` auf dem Server einen zweiten daneben.
- Alle Werte liegen zwischen 0 und 1, die Skalen sind aber verschieden. Nemotron liegt laut Modellkarte meist zwischen 0,02 und 0,12.
  **Eine Schwelle vom alten Reranker nie übernehmen**, sondern mit `rerank-test` neu bestimmen.
- Beim Start prüft `rerank.sh` an einem Beispiel, ob die passende Stelle vorn liegt. Eine falsche Vorlage fiele sonst nicht auf.

### Reranker vergleichen

`.\gpu.ps1 rerank-test` misst alle vier nacheinander auf eigenen Fragen und holt die Ergebnisse nach `results\rerank\`:

- wie oft die richtige Stelle in den Top 5 und auf Platz 1 landet, für 20 bis 200 Kandidaten
- welche Schwelle passt, gemessen an Fragen ohne passenden Kandidaten
- wie lange eine Frage dauert, auch während nebenher eine große Einbettung läuft

Die Testdaten liegen in `data\rerank\`, das Format steht oben in `server/rerank_test.py`. Nach einem Abbruch nochmal starten, fertige
Werte bleiben. `-Reranker nemotron,qwen3` nimmt nur diese, `-Share 0.5` nur die Hälfte der Fragen. Ist die GPU schon weg, wertet
`uv run --no-project python server\rerank_test.py bericht` die gespeicherten Werte neu aus. Daten und Ergebnisse bleiben lokal,
sie kommen nicht in den PR mit den Logs.

## Muse Glimmer 1.5

`.\gpu.ps1 muse` startet das Modell neben Darkstar, mit Bild- und Videoeingabe, Werkzeugaufrufen und dem DFlash-2-Zusatzmodell
für mehr Tempo. Adresse und Key sind dieselben:

```python
client.chat.completions.create(model="muse-glimmer-1.5", reasoning_effort="low",
                               messages=[{"role": "user", "content": "Hallo"}])
```

- `reasoning_effort` geht von `low` über `medium` und `high` bis `xhigh`. Ohne Angabe gilt `xhigh`, das denkt am längsten nach.
- Gemessen am 23.12.2026 mit `low`, während nebenbei Embeddings liefen: 110 bis 380 Token/s für eine einzelne Anfrage,
  594 Token/s bei 8 und 1.062 Token/s bei 32 gleichzeitigen Anfragen. Beide Modelle teilen sich die Rechenleistung der Karte.
- Den GPU-Speicher teilt `server/config.sh` auf (`EMB_MEM`, `MUSE_MEM`). Mit einem Anteil von 0.36 passen 567.000 Token Kontext
  hinein, zusammen über alle Anfragen.
- Das Modell braucht ein eigenes vLLM-Image (33 GB auf der Disk). Die Gewichte (19 GB) liegen deshalb im Arbeitsspeicher
  und werden nach einem Neustart des Servers neu geladen.

## Qwen4-35B-A3B

`/opt/stack/server/qwen4.sh` auf dem Server startet das Modell in NVFP4 mit MTP, Modellname `qwen4-35b-a3b`. Es nutzt das Image von
Muse. Neben Darkstar ist dafür auf der 100-GB-Disk kein Platz: vorher Container, Image und Gewichte von Darkstar löschen
und Muse mit `MEM=0.36` starten. Der Arbeitsspeicher ist dann mit 70 von 78 GB belegt.

Gemessen am 23.12.2026 neben dem unbelasteten Muse, `reasoning_effort: "low"`, je 800 Token Antwort:

| Gleichzeitige Anfragen | Qwen4 Token/s | Muse Token/s |
|---|---|---|
| 1 | 222 | 122 |
| 8 | 982 | 615 |
| 32 | 1.731 | 1.099 |

**Für deutsche Texte nicht geeignet.** In rund 40 % der Texte (je etwa 500 Wörter) stehen einzelne chinesische Wörter, bei Muse
in keinem von 32. An unseren Einstellungen liegt das nicht, auch voller KV-Cache und Betrieb ohne MTP ändern nichts:

| Einstellung | Code-Aufgaben richtig (`low`) | Texte mit fremden Zeichen |
|---|---|---|
| KV-Cache NVFP4, MTP (Standard in `qwen4.sh`) | 201 von 240 | 13 von 32 |
| KV-Cache in voller Genauigkeit, MTP | 201 von 240 | 15 von 32 |
| KV-Cache in voller Genauigkeit, ohne MTP | 201 von 240 | 13 von 32 |
| Muse zum Vergleich | 225 von 240 | 0 von 32 |

Temperatur 0.3 senkt den Anteil von 19 auf 8 von 48 Texten, ein Systemprompt („nur Deutsch“) hilft nicht, `high` macht es
schlechter (30 von 48). Ob das am Modell selbst oder an den NVFP4-Gewichten liegt, ist offen: Die BF16-Gewichte passten nicht mehr
auf die Disk. MTP bringt bei einer Anfrage 45 % mehr Tempo (244 statt 168 Token/s), bei 32 gleichzeitigen nichts mehr.
Stark ist der lange Kontext: 899.000 Token in einer Anfrage, alle drei versteckten Angaben gefunden, 35 Sekunden.

## Zugänge per SSH

Auf den Server dürfen der eigene Schlüssel (`~\.ssh\id_ed25519`) und jeder öffentliche Schlüssel in `ssh-keys\`, eine
`.pub`-Datei pro Person. Der Ordner ist nicht im Git. `up` und `setup` übertragen ihn. Kommt später jemand dazu oder fällt weg:
Datei ablegen oder löschen, dann `.\gpu.ps1 setup`. Achtung, das stellt auch die Notbremse neu.

Anmelden: `ssh root@<IP>`. Das ist voller Root-Zugang. Einen anderen Schlüssel für `gpu.ps1` nimmt man mit
`$env:GPU_SSH_KEY = "<Pfad>"`.

## Eigene Texte einbetten

Für große Mengen, geht direkt an vLLM. Eine JSONL-Zeile pro Text (`{"id": "d1", "text": "..."}`):

```powershell
.\gpu.ps1 embed -File texte.jsonl    # Ergebnis: results\texte.nvfp4-ds-1024.sqlite
```

Außerdem: `status` (Server, Disks, Guthaben), `ssh`, `extend -Hours 2` (Notbremse neu stellen), `serve <variante>`,
`tunnel` (vLLM direkt unter http://localhost:8000, Modellname `emb`).

## Wenn der Server plötzlich weg ist

Alle fertigen Vektoren liegen schon lokal in `results\`. `embed` sucht bei einem Abbruch selbst nach der Ursache,
von Hand geht das mit `check`. Danach:

```powershell
.\gpu.ps1 resume                    # wartet auf eine freie Karte, startet, stellt die Notbremse neu
.\gpu.ps1 embed -File texte.jsonl   # macht dort weiter, wo es aufgehört hat
.\gpu.ps1 serve                     # nur für die API: LiteLLM und Caddy starten von selbst, vLLM nicht
.\gpu.ps1 muse                      # falls Muse mitlaufen soll
```

| Zustand | Ursache |
|---|---|
| Server `stopped`, Notbremse noch nicht fällig | UpCloud hat die Spot-GPU zurückgeholt |
| Server `stopped`, Notbremse fällig | Notbremse |
| Server `started`, SSH geht, vLLM beendet | vLLM ist abgestürzt, `check` zeigt das Log |
| Server `started`, SSH geht, `nvidia-smi` nicht | GPU- oder Treiberfehler |
| Server `started`, SSH geht nicht | Betriebssystem hängt oder Netzproblem |

## Logs

Auf dem Server wird alles mitgeschrieben und übersteht Abstürze, Neustarts und Variantenwechsel, aber nicht `down`.
Deshalb holen `bench`, `embed` und `down` die Logs vorher nach `logs\<Zeit>\`, jederzeit geht das mit `.\gpu.ps1 logs`.

| Datei | Inhalt |
|---|---|
| `alles.log` | komplettes Systemlog der Reihe nach, auch SSH und Herunterfahren |
| `ablauf.log` | Ausgaben von `setup`, `serve`, `rerank`, `muse`, `stack`, `gateway`, `bench` |
| `vllm.log`, `rerank.log`, `muse.log`, `ocr.log`, `stt.log`, `llm.log`, `litellm.log`, `caddy.log` | die Dienste (`vllm.log` ist das Embedding), in `caddy.log` jede API-Anfrage mit IP, Status, Dauer und Größe |
| `gpu.csv` | alle 10 s Auslastung, Speicher, Temperatur, Watt, Takt, Drosselung, ECC-Fehler, RAM, Disk |
| `vllm-metrics.txt` | alle 10 s Tokens, Warteschlange und Laufzeiten aus vLLM |
| `kernel.log`, `zustand.txt` | GPU-Fehler (Xid), Neustarts, Container, `nvidia-smi -q` |
| `bench\` | Ergebnisse je Variante |

Auf dem eigenen Rechner: `logs\gpu-ps1.log` (jeder Befehl mit Zeit und Fehler) und `results\<datei>.<variante>-1024.log` zu jedem `embed`.
Eingebettete Texte, Chats und der API-Key werden nicht geloggt.

### Automatischer PR nach jedem Lauf

Kommt 5 Minuten lang keine Anfrage bei Darkstar, Reranker oder Muse an, entsteht hier im Repo ein PR mit Zeitraum, Kennzahlen und den Logs seit
dem letzten PR, abgelegt unter `laeufe/<Zeit>/`. Das gilt für API, `embed`, `bench` und `rerank-test`. `down` nimmt den letzten Lauf auch
ohne die 5 Minuten mit.

- Den PR erstellt der eigene Rechner, auf dem Server liegt kein GitHub-Zugang. Dafür läuft `.\gpu.ps1 watch` unsichtbar im
  Hintergrund, gestartet von `serve`, `rerank`, `rerank-test`, `muse`, `embed`, `bench` und `resume`. Es endet von selbst, wenn der Server aus ist.
- War der Rechner aus, kommen die PRs beim nächsten `serve`, `embed`, `bench`, `watch` oder `down` nach.
- Das Repo ist öffentlich: IPs, Mailadressen, Keys und in Fehlern zitierte Texte werden vorher ersetzt (`<IP-1>`, `<MAIL>`,
  `<KEY>`, `<TEXT>`). `alles.log` mit den SSH-Logins bleibt lokal.

### Server schon aus

Ist der Server schon aus, kommt `down` nicht an die Logs und löscht nichts. Dann entweder erst `resume` oder `down -Force`.

## Varianten

| Name | Was | Quelle |
|---|---|---|
| `bf16` | Original, Referenz | Qwen/Qwen3-Embedding-8B |
| `fp8` | 8 Bit, erzeugt vLLM beim Laden aus dem Original | wie oben |
| `nvfp4-ds` | **Standard.** 4 Bit, auf der RTX PRO 6000 mit genau dieser vLLM-Version gemessen | HangGlidersRule/Darkstar-…-NVFP4 |
| `nvfp4` | 4 Bit, auf Deutsch getestet, aber auf einer RTX PRO 4000 | excpt/Qwen3-Embedding-8B-NVFP4 |
| `nvfp4-4b` | das kleinere Qwen3-Embedding-4B in 4 Bit, gut anderthalbmal so schnell, im ganzen Stack die erste Wahl. Seine Vektoren passen nicht zu denen vom 8B | excpt/Qwen3-Embedding-4B-NVFP4 |

Versionen und Revisionen stehen fest in `server/config.sh`. `bench` misst nur Darkstar in der laufenden Konfiguration.
Vergleich mit dem Original und den anderen, per `.\gpu.ps1 ssh`:
`STABLE=1 /opt/stack/server/bench.sh bf16 fp8 nvfp4 nvfp4-ds`

### 4B gegen 8B auf eigenen Daten

`.\gpu.ps1 embed-test` bettet einen eigenen Korpus mit dem 4B ein, sucht exakt darin, misst das Tempo beider Modelle und schreibt den
Vergleich nach `workspace\ergebnisse\bericht.md`. Vom 8B müssen die Treffer schon dort liegen, sonst einmal mit
`-Variant nvfp4-ds` starten. Nach einem Abbruch nochmal starten, fertige Texte bleiben. Der Korpus liegt in `workspace\korpus\`, das Format
steht oben in `server/embed_test.py`. Beides bleibt lokal und kommt nicht in den PR mit den Logs.

**Mit und ohne Anweisung vor der Frage:** Läuft das Modell, bettet `embed_test.py fragen nvfp4-ds` auf dem Server nur die Fragen noch
einmal ein, ohne Anweisung, mit dem Satz aus der Modellkarte und mit eigenen Sätzen aus `workspace\korpus\anweisungen.json`. Das dauert Sekunden. `embed_test.py suche nvfp4-ds --anweisung ohne` sucht damit
in denselben Textvektoren.

**Mit Index statt exakter Suche:** `server/index_test.py nvfp4-4b` baut aus den geholten Vektoren einen DiskANN-Index in einem eigenen
Postgres-Container und stellt ihm dieselben Fragen. Das braucht keine GPU. Mit `INDEX_SSH="ssh nutzer@rechner"` läuft der Container auf einem
anderen Rechner.

### GLiNER, OCR und Sprache messen

- `server/pii_test.py` vergleicht Modelle, die Namen, Adressen und Gesundheitsangaben finden: Treffer, Fehlalarme und Tempo.
  Bei halber Genauigkeit rechnet es den letzten Schritt in 32 Bit. Sonst steht jede hohe Sicherheit auf genau 1,0, und dann gewinnt oft
  der Vorname gegen den ganzen Namen.
- `server/ocr_test.py` liest Seiten über eine OpenAI-API, misst Seiten pro Sekunde und zählt richtige Wörter und Zahlen, mit und ohne
  Kopf- und Fußzeilen. Bei GLM-OCR bremst vor allem die Auflösung: 110 statt 200 dpi war 3-mal so schnell, bei gleicher Genauigkeit.
- `server/stt_test.py` misst Sprache zu Text auf öffentlichen deutschen Aufnahmen: Wortfehler, Tempo und Aufnahmen von einer Stunde.

Die Daten liegen in `workspace/` und kommen nicht ins Git. Wie sie aussehen müssen, steht oben in den Skripten.

## Gut zu wissen

- **Notbremse:** Der Server fährt nach Ablauf herunter. Die GPU kostet dann nichts mehr, Disk und IPv4 schon.
  Ganz weg ist alles erst nach `down`.
- **Fragen und Dokumente:** Fragen brauchen das Präfix
  `Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:`, Dokumente keins.
- **Tokenizer:** Die in den Repos von `nvfp4` und `nvfp4-4b` schneiden bei 1024 Token ab. `serve.sh` nimmt dort deshalb den
  vom Original oder von Darkstar, das Vokabular ist dasselbe.
- **Index:** Fragen und Dokumente mit derselben Variante einbetten. Alles läuft im stabilen Modus, damit Vektoren
  nach einem Neustart gleich bleiben.
- **Textlänge:** höchstens 28.672 Token pro Text.
- **Durchsatz:** Mit kurzen Texten (ca. 200 Token) schafft die Karte rund 75.000 Token/s bei 96 % Auslastung und 576 W, mehr geht
  nicht. Gemessen am 23.12.2026: größere Batches (16384, 32768), mehr Renderer und der nicht stabile Modus bringen nichts oder
  kosten bis zu 5 %. 32768 mit 8 Renderern und der nicht stabile Modus verändern dazu die Vektoren.
- **4-Bit-Kontrolle:** `serve` bricht ab, wenn vLLM auf einen langsamen oder nur halb quantisierten Rechenkern ausweicht.
- **Eigene Testdaten:** Format steht oben in `prepare_data.py`. Einfach als weiteren Ordner unter `data\` ablegen.
