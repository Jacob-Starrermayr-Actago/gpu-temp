# Rezepte

Was auf einer RTX PRO 6000 (96 GB) läuft, mit welchen Einstellungen, wie schnell und wie gut. Alles selbst gemessen zwischen dem 23. und
28.12.2026, mit vLLM v0.32.0, auf deutschen Texten. Modelle, Revisionen und Images stehen fest in [`server/config.sh`](server/config.sh).

## Auf einen Blick

| Aufgabe | Modell | Start auf dem Server | Port | Speicher | Tempo | Lizenz |
|---|---|---|---|---|---|---|
| **Einbetten** | Qwen3-Embedding-4B NVFP4 | `STABLE=1 ./serve.sh nvfp4-4b` | 8000 | 0.12 | 111.000 Token/s | Apache-2.0 |
| Einbetten, genauer | Qwen3-Embedding-8B NVFP4 (Darkstar) | `STABLE=1 ./serve.sh nvfp4-ds` | 8000 | 0.2 | 71.000 Token/s | Apache-2.0 |
| **Neu sortieren** | Nemotron 3.5 Rerank 8B NVFP4 (Darkstar) | `./rerank.sh nemotron` | 8003 | 0.12 | 100 Texte in 0,41 s | OpenMDW-1.1 |
| **Text aus Bildern** | GLM-OCR | `./ocr.sh` | 8010 | 0.12 | 5,1 Seiten/s | MIT |
| **Sprache zu Text** | Cohere Transcribe 2.0 | `./stt.sh` | 8030 | 0.12 | 1 Stunde Ton in 4 s | Apache-2.0 |
| **Texte anreichern** | Gemma 4 26B-A4B NVFP4 | `./llm.sh` | 8020 | 0.27 | 17 Dokumente/s | Apache-2.0 |
| **Personendaten finden** | nobody-pii-de + gliner_multi_pii-v1 | in Presidio, siehe unten | – | 13 GB | 102.000 Zeichen/s | Apache-2.0 |
| Chat | Muse Glimmer 1.5 30B NVFP4 | `./muse.sh` | 8001 | 0.65 | 1.062 Token/s bei 32 Anfragen | siehe Modellkarte |

„Speicher“ ist der Anteil am GPU-Speicher (`--gpu-memory-utilization`). Das Tempo gilt, wenn der Dienst die Karte für sich hat.
Die Tempowerte von OCR und Gemma stammen von Läufen mit mehr Speicher, die Einstellungen stehen im jeweiligen Abschnitt.

**Alles zusammen:** `./stack.sh` startet die fünf fett gedruckten Dienste, die über vLLM laufen, nacheinander. Zusammen sind das 0.75 der
Karte, dazu 13 GB für die Personendaten. Muse passt nicht zusätzlich hinein. Vom eigenen Rechner aus: `.\gpu.ps1 up -DiskGB 200`,
`.\gpu.ps1 setup`, `.\gpu.ps1 stack`. Die üblichen 100 GB Disk reichen für die beiden vLLM-Images und alle Gewichte nicht.

## Einbetten: Qwen3-Embedding-4B

Gemessen auf 697.750 deutschen Rechtstexten (Gesetze, Urteile, Dokumente von Städten), 1024 Dimensionen, exakte Suche, danach Nemotron.
Gezählt ist, wie oft die richtige Stelle in den ersten 5 Treffern steht:

| | Normale Fragen | Umformulierte Fragen | Fragen nach Paragrafen |
|---|---|---|---|
| 4B, 100 Kandidaten | 90,9 % | 62,9 % | 61,3 % |
| 4B, 200 Kandidaten | 91,8 % | 67,5 % | 66,5 % |
| 8B, 100 Kandidaten | 91,6 % | 67,5 % | 63,9 % |

30 Mio. Textstücke mit rund 180 Token dauern mit dem 4B etwa 13,6 Stunden, mit dem 8B 21,3.

- **Immer 1024 Dimensionen, auf Länge 1 normiert.** Vektoren von 4B und 8B passen nicht zusammen, ein Wechsel heißt alles neu einbetten.
- **Nur Fragen bekommen eine Anweisung davor, Texte nie.** Verwendet wurde
  `Instruct: Given a question in German, retrieve passages from German laws, court decisions and municipal documents that answer it\nQuery:`
- **Tokenizer:** Der im Repo des 4B schneidet bei 1024 Token ab. `serve.sh` nimmt deshalb den von Darkstar, das Vokabular ist dasselbe.
- **`STABLE=1`** für jeden echten Index. Sonst hängen die Vektoren leicht davon ab, was gleichzeitig gerechnet wird. Für gleiche Vektoren
  nach einem Umzug auch den Ordner `/opt/vllm-cache` mitnehmen.
- **`encoding_format: "base64"`** mitschicken, 32 Texte je Anfrage und 24 Anfragen gleichzeitig. Als Zahlen bremst sonst die Leitung.
- Mehr Speicher als 0.12 macht den 4B nicht schneller.
- Ein DiskANN-Index kostet weniger als einen Punkt Trefferquote gegenüber der exakten Suche.

## Neu sortieren: Nemotron 3.5 Rerank 8B

Gemessen mit 100 Kandidaten vom 8B, richtige Stelle in den ersten 5:

| Modell | Normale Fragen | Umformuliert | Paragrafen | Dauer | Passende Schwelle |
|---|---|---|---|---|---|
| **Nemotron 8B** | 91,6 % | 67,5 % | 63,9 % | 0,41 s | 0,065 |
| Qwen3-Reranker 8B | 88,8 % | 62,9 % | 62,9 % | 0,41 s | 0,90 |
| Qwen3-Reranker 4B | 88,4 % | 59,9 % | 62,9 % | 0,33 s | 0,96 |
| ohne | 74,0 % | 26,4 % | 31,4 % | – | – |

- **Die Schwelle gilt immer nur für ein Modell.** Mit 0,3 würde Nemotron 99 % aller Texte ablehnen.
- 100 Kandidaten lohnen sich gegenüber 40. 200 bringen beim 4B noch einmal 1 bis 5 Punkte, dauern aber doppelt so lange.
- Nemotron braucht `seq_pooling_type: MEAN` und die Vorlage aus dem Modell-Repo. `rerank.sh` prüft beim Start an einem Beispiel, ob die
  Reihenfolge stimmt. Eine falsche Vorlage fällt sonst nicht auf: Die Werte sehen normal aus, die Reihenfolge ist Zufall.
- Eine eigene Anweisung für Rechtstexte hat beim Reranker nichts gebracht.

## Text aus Bildern: GLM-OCR

| Auflösung | Nur Text | Mit Layout-Erkennung |
|---|---|---|
| 200 dpi | 2,1 Seiten/s | |
| **130 dpi** | 5,1 Seiten/s | 4,8 Seiten/s |
| 110 dpi | 6,9 Seiten/s | |

Die Genauigkeit war bei allen drei Auflösungen gleich, sehr kleine Schrift ist nicht geprüft. Die Tempowerte sind mit
`MEM=0.5 SEQS=256 TOKENS=65536 APIS=6 ./ocr.sh` gemessen.

- **Nur Text:** Bild und die Aufforderung `Text Recognition:` an `/v1/chat/completions` schicken, `temperature: 0`.
- **Mit Tabellen:** Davor muss die Layout-Erkennung laufen. Das macht das Paket `glmocr` 0.1.5 mit dem Modell `ocr-layout` aus `config.sh`.
- **Vorsicht, `glmocr` schickt Dokumente ab Werk in die Cloud des Herstellers.** In der `config.yaml` umstellen, bevor das erste Dokument
  hineingeht, und keinen `ZHIPU_API_KEY` oder `GLMOCR_API_KEY` in der Umgebung haben. Am besten zusätzlich in einem Docker-Netz ohne Internet
  (`docker network create --internal`) laufen lassen:

  ```yaml
  pipeline:
    maas:
      enabled: false
    ocr_api:
      api_host: 127.0.0.1
      api_port: 8010
      model: glm-ocr
  ```

  Dazu bei der Layout-Erkennung `model_dir` auf den Ordner `ocr-layout` stellen, sonst lädt sie das Modell aus dem Internet.
- Falsch gelesene Wörter sehen oft echt aus, in Tabellen fehlen manchmal Leerzeichen.

## Sprache zu Text: Cohere Transcribe 2.0

Wortfehler auf Deutsch, Zahlen vorher ausgeschrieben, damit „12 %“ und „zwölf Prozent“ als gleich gelten:

| Testdaten | Cohere Transcribe 2.0 | Whisper large-v3 |
|---|---|---|
| FLEURS, vorgelesene Sätze (862 Aufnahmen) | **2,5 %** | 3,8 % |
| VoxPopuli, Reden im EU-Parlament (900 Aufnahmen) | **9,3 %** | 17,1 % |
| FLEURS, eine Stunde am Stück | **2,6 %** in 4 s | 9,7 % in rund 30 s |

Gemessen, während nebenher Embedding und Gemma auf derselben Karte liefen. In VoxPopuli passen einzelne Texte nicht zum Ton, die Quote ist
dort für beide Modelle zu hoch. Whisper lässt bei schwierigen Aufnahmen ganze Sätze weg oder erfindet ein „Vielen Dank.“.

- Braucht das eigene vLLM-Image `cohere-asr-v2`, in v0.32.0 fehlt das Modell. Das Image belegt rund 39 GB.
- Immer `language=de` mitschicken. Zeitstempel je Wort: `response_format=verbose_json` und `timestamp_granularities[]=word`.
- vLLM lehnt lange Aufnahmen ab Werk ab. `stt.sh` hebt die drei Grenzen (`VLLM_MAX_AUDIO_…`) auf gut eine Stunde an.
- Das Modell sagt nicht, wer spricht. Dafür käme `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4` infrage, das ist nicht gemessen.
- Der Dienst schließt ruhende Verbindungen. Clients sollten eine Anfrage nach „Broken pipe“ einmal wiederholen.

Nachmessen: `server/stt_test.py`, die Testdaten sind öffentlich.

## Texte anreichern: Gemma 4 26B-A4B

Gemma schreibt zu jedem Dokument ein bis zwei Sätze, worum es geht. Sie kommen beim Einbetten vor den Text. Start mit
`MEM=0.55 SEQS=256 TOKENS=16384 ./llm.sh`, dann:

```bash
/opt/venv/bin/python enrich.py dokumente.jsonl ergebnis.jsonl --parallel 32
```

| | Gemessen |
|---|---|
| Lesen / Schreiben, wenn die Karte frei ist | 24.800 / 1.110 Token/s |
| Dokumente je Sekunde (1.457 Token rein, 65 raus) | 17 |
| Neben einer vollen Einbettung | rund 15.500 / 690 Token/s |
| Fremde Zeichen, leere oder abgeschnittene Antworten | 0 von 6.160 |

- Gemma schreibt sauberes Deutsch. Qwen4-35B-A3B ist schneller, mischt aber chinesische Wörter in deutsche Texte.
- Bei Urteilen nicht die ersten Seiten schicken, sondern Leitsatz, Tenor und den Anfang des Tatbestands. Bei PDFs helfen Dateiname, Anfang und
  die Liste der Überschriften mehr als der Anfang allein.
- `--chunks` schreibt einen Satz je Abschnitt. Das Dokument steht dabei vorn und wird dank Prefix-Cache nur einmal gelesen.
- **Offen:** Wie stark das die Suche verbessert, wird gerade gemessen.

## Personendaten finden: zwei GLiNER-Modelle

| Modell | Revision | Zuständig für |
|---|---|---|
| `naeyn/nobody-pii-de` | `311329838bba75d974be36b042af7836f99b30fa` | Namen, Adressen, Geburtsdaten |
| `urchade/gliner_multi_pii-v1` | `1fcf13e85f4eef5394e1fcd406cf2ca9ea82351d` | alles andere, vor allem Gesundheitsangaben |

nobody-pii-de hat bei Namen in Urteilen nur ein Achtel der Fehlalarme, findet aber nur ein Drittel der Diagnosen. Zusammen ergänzen sie sich.

| Aufbau | Zeichen/s |
|---|---|
| Presidio auf CPU, nur gliner_multi_pii-v1 | 9.300 |
| beide Modelle auf der GPU, 4 Prozesse (13 GB) | 102.000 |
| beide Modelle auf der GPU, 14 Prozesse | 249.000 |

Einfach auf die GPU umziehen bringt nur das Dreifache. Der Rest kommt aus drei Änderungen am Recognizer von Presidio:

1. **Bündeln:** Presidio schneidet Texte in Stücke von 250 Zeichen und rechnet sie einzeln. Alle Stücke eines Textes auf einmal ans Modell geben.
2. **Halbe Genauigkeit, aber den letzten Schritt in 32 Bit.** Sonst runden hohe Sicherheiten auf genau 1,0, und dann gewinnt der Vorname
   gegen den ganzen Namen. Bei 18 von 2.099 Namen blieb so der Nachname lesbar.
3. **NVIDIA MPS**, damit mehrere Prozesse gleichzeitig rechnen: `nvidia-cuda-mps-control -d` auf dem Server, den Container mit `--ipc=host`
   und `-v /tmp/nvidia-mps:/tmp/nvidia-mps` starten.

nobody-pii-de ist nur mit künstlichen Texten trainiert. Vor dem Einsatz auf eigenen Texten prüfen, dafür gibt es `server/pii_test.py`.

## Speicherplan für eine Karte

| Dienst | Anteil | GB |
|---|---|---|
| Einbetten 4B | 0.12 | 11,5 |
| Reranker | 0.12 | 11,5 |
| OCR | 0.12 | 11,5 |
| Sprache zu Text | 0.12 | 11,5 |
| Gemma 4 | 0.27 | 26 |
| Personendaten, 4 Prozesse | – | 13 |
| **Summe, gerechnet** | | **rund 85 von 96** |

Jeder vLLM-Dienst belegt in Wirklichkeit etwa 2 GB mehr als seinen Anteil, die Karte ist damit fast voll.

- Die Dienste nacheinander starten. vLLM misst beim Start, wie viel frei ist, und zwei gleichzeitige Starts stören sich.
- Gemma mit 0.55 passt nur, wenn Reranker, OCR und Personendaten aus sind.
- Alle teilen sich die Rechenleistung. Große Umzüge neben dem Betrieb deshalb gedrosselt laufen lassen.

## Wenn die Disk nicht reicht

Ein zweites großes Image passt auf die üblichen 100 GB nicht. Dann hilft eine zweite Disk mit einem eigenen Docker darauf:

- Der zweite `dockerd` braucht auch einen eigenen `containerd`. Teilt er sich den vorhandenen, landet das Image doch auf der vollen Disk.
- Start mit eigenem `--data-root`, `--exec-root`, `-H unix:///run/docker2.sock`, `--pidfile` und `--containerd`, dazu
  `--bridge=none --iptables=false --ip6tables=false`. Danach den ersten Docker einmal neu starten, der zweite nimmt ihm das Netz `docker0` weg.
- `DOCKER_HOST=unix:///run/docker2.sock MODELS=/mnt/temp/modelle ./stt.sh` startet dann den Dienst von dort.
