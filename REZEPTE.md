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
| Texte anreichern, für die Suche nicht nötig | Gemma 4 26B-A4B NVFP4 | `./llm.sh` | 8020 | 0.27 | 17 Dokumente/s | Apache-2.0 |
| **Personendaten finden** | nobody-pii-de + gliner_multi_pii-v1 | in Presidio, siehe unten | – | 38 GB | 248.000 Zeichen/s mit 12 Prozessen | Apache-2.0 |
| Chat | Muse Glimmer 1.5 30B NVFP4 | `./muse.sh` | 8001 | 0.65 | 1.062 Token/s bei 32 Anfragen | siehe Modellkarte |

„Speicher“ ist der Anteil am GPU-Speicher (`--gpu-memory-utilization`). Das Tempo gilt, wenn der Dienst die Karte für sich hat.
Die Tempowerte von OCR und Gemma stammen von Läufen mit mehr Speicher, die Einstellungen stehen im jeweiligen Abschnitt.

**Alles zusammen:** `./stack.sh` startet die vier fett gedruckten Dienste, die über vLLM laufen, nacheinander, das dauert rund fünf Minuten.
Mit 12 Prozessen für Personendaten sind danach 84 von 96 GB belegt. `GEMMA=1 ./stack.sh` nimmt Gemma dazu, dann passen nur 4 Prozesse hinein.
Wie schnell die Suche dabei bleibt, steht unter [Alles gleichzeitig](#alles-gleichzeitig), was im Betrieb zu beachten ist, unter
[Im Betrieb](#im-betrieb). Vom eigenen Rechner aus: `.\gpu.ps1 up -DiskGB 200`,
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

### Titel und Abschnitt mit einbetten

Format: `Titel › Abschnitt`, Leerzeile, Text. Gemessen auf allen 697.750 Texten:

| | Normale Fragen | Umformulierte Fragen | Aktenzeichen und Paragrafen |
|---|---|---|---|
| unter 100 Kandidaten, nur Text | 95,1 % | 67,0 % | **61,9 %** |
| unter 100 Kandidaten, mit Titel und Abschnitt | 96,1 % | **69,7 %** | 54,1 % |
| in den ersten 5 nach Nemotron, nur Text | – | 61,9 % | **61,3 %** |
| in den ersten 5 nach Nemotron, mit Titel und Abschnitt | – | **64,6 %** | 53,1 % |

Der Reranker bekam in beiden Fällen Titel, Abschnitt und Text. Steht derselbe Text mehrfach in der Datenbank, zählt hier nur eine Stelle, deshalb
liegen die Werte bis zu einem Punkt unter der Tabelle oben.

- **Ja, wenn der Titel etwas über den Inhalt sagt.** Bei Gesetzen steigen umformulierte Fragen in den ersten 5 von 83,5 auf 91,5 %.
- **Nein, wenn darin nur Gericht, Datum und Aktenzeichen stehen.** Bei Urteilen hilft das kaum. Fragt jemand nach dem Aktenzeichen einer
  Vorinstanz, landen Urteile mit ähnlichem Aktenzeichen weiter vorn, bei Arbeitsgerichten fällt die Quote von 53 auf 32 %.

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

Gemma schreibt zu jedem Dokument oder zu jedem Abschnitt, worum es geht. **Für die Suche hat sich das nicht gelohnt.** Gemessen auf 1.000
Urteilen mit 46.735 Abschnitten, richtige Stelle unter 100 Kandidaten:

| Im Vektor steht | Umformulierte Fragen | Aktenzeichen | Zeit für 30 Mio. Abschnitte |
|---|---|---|---|
| nur Text | 77,5 % | **67,5 %** | keine |
| Titel und Abschnitt | **80,8 %** | 55,8 % | keine |
| Text und ein Satz je Abschnitt | 79,2 % | 56,7 % | rund 20 Tage |
| Text und eine Beschreibung je Dokument | 75,8 % | 50,8 % | 11 bis 17 Stunden |

- Nur der Gewinn durch den Titel ist statistisch sicher. Beschreibt man das ganze Dokument, bekommen alle seine Abschnitte denselben Satz und
  werden sich zu ähnlich. Auch in der Wortsuche brachten die Sätze nichts Messbares.
- Die Fragen suchen einzelne Stellen. Für „Finde ein Dokument zum Thema X“ sagt der Test nichts aus.
- **Suchfragen umschreiben hilft mehr**, siehe nächster Abschnitt.

Wer die Beschreibungen für etwas anderes braucht, zum Beispiel für Übersichten, startet Gemma mit
`MEM=0.55 SEQS=256 TOKENS=16384 ./llm.sh` und dann:

```bash
/opt/venv/bin/python enrich.py dokumente.jsonl ergebnis.jsonl --parallel 128            # je Dokument
/opt/venv/bin/python enrich.py dokumente.jsonl ergebnis.jsonl --parallel 128 --chunks   # je Abschnitt
```

| | Gemessen |
|---|---|
| Lesen / Schreiben, wenn die Karte frei ist | 24.800 / 1.110 Token/s |
| Dokumente je Sekunde, frei / neben einer vollen Einbettung | 17 / 11 |
| Abschnitte je Sekunde neben einer vollen Einbettung | 17 |
| Leere Antworten, fremde Schriftzeichen | 0 von 15.750 |

- Gemma schreibt sauberes Deutsch. Von 21 geprüften Beschreibungen war eine inhaltlich falsch, sie übersah eine Verneinung. Die Texte also
  nie als Zitat zeigen. Qwen4-35B-A3B ist schneller, mischt aber chinesische Wörter in deutsche Texte.
- Bei Urteilen nicht die ersten Seiten schicken, sondern Tenor und den Anfang des Tatbestands. Bei PDFs Dateiname, Anfang und die Liste
  der Überschriften.
- Bei `--chunks` steht das Dokument vorn und wird dank Prefix-Cache nur einmal gelesen.

## Suchfragen umschreiben

Ein Sprachmodell formuliert die Frage in Fachsprache um, gesucht wird mit beiden Fassungen zugleich, danach sortiert Nemotron 100 Kandidaten.
240 umformulierte Fragen:

| Wer umschreibt | unter 100 Kandidaten | in den ersten 5 | p |
|---|---|---|---|
| niemand | 66,2 % | 60,2 % | |
| Gemma 4 26B-A4B auf der Karte | 72,4 % | 64,5 % | 0,02 |
| gpt-6-luna, als zwei Zusatzfelder im Suchaufruf | 72,7 % | 63,8 % | 0,06 |
| gpt-6-luna mit Nachdenken, eigener Aufruf | 79,8 % | 69,1 % | < 0,001 |
| gpt-6-sol, eigener Aufruf | 80,8 % | 70,0 % | < 0,001 |
| Claude Sonnet 5.6, eigener Aufruf | 81,7 % | 69,5 % | < 0,001 |

Die Zusatzfelder kosten keinen eigenen Aufruf, ihr Gewinn ist aber knapp nicht sicher. Bei normalen Fragen und Paragrafen hat das Umschreiben nichts
verschlechtert, dort sind es aber nur 80 und 40 Fragen.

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
| beide Modelle auf der GPU, 12 Prozesse (38 GB) | 248.000 |
| beide Modelle auf der GPU, 14 Prozesse | 249.000 |

Einfach auf die GPU umziehen bringt nur das Dreifache. Der Rest kommt aus drei Änderungen am Recognizer von Presidio:

1. **Bündeln:** Presidio schneidet Texte in Stücke von 250 Zeichen und rechnet sie einzeln. Alle Stücke eines Textes auf einmal ans Modell geben.
2. **Halbe Genauigkeit, aber den letzten Schritt in 32 Bit.** Sonst runden hohe Sicherheiten auf genau 1,0, und dann gewinnt der Vorname
   gegen den ganzen Namen. Bei 18 von 2.099 Namen blieb so der Nachname lesbar.
3. **NVIDIA MPS**, damit mehrere Prozesse gleichzeitig rechnen: `nvidia-cuda-mps-control -d -multiuser-server` auf dem Server, den Container mit
   `--ipc=host` und `-v /tmp/nvidia-mps:/tmp/nvidia-mps` starten. **Ohne `-multiuser-server` lässt MPS nur einen Linux-Benutzer auf die Karte.**
   Ein Presidio-Image, das nicht als root läuft, kam neben den anderen Diensten gar nicht erst hoch. Mit dem Schalter ist es gleich schnell.

### Wie viele Leute gleichzeitig

Texte mit 2.000 Zeichen kommen in zufälligen Abständen, 12 Prozesse, das Einbetten ist nachrangig. Mittlere Dauer je Text / langsamster von 20:

| Texte je Sekunde | reicht rechnerisch für | allein | neben dem Alltag aller Dienste | neben vollem Einbetten |
|---|---|---|---|---|
| **40** | 480 Leute | 54 / 74 ms | 82 / 349 ms | 100 / 359 ms |
| 80 | 960 Leute | 56 / 78 ms | 196 / 595 ms | 299 / 996 ms |
| 120 | 1.440 Leute | 60 / 91 ms | – | – |

Gerechnet ist mit einer Nachricht pro Minute je Person und 5 Texten je Nachricht (Frage und Fundstellen). Wer andere Zahlen hat: Leute =
Texte je Sekunde × 60 / Texte je Nachricht / Nachrichten je Minute. Auf der CPU reicht es so gerechnet für rund 55 Leute.

- **4 Prozesse reichen bis etwa 20 Texte je Sekunde** (68 / 302 ms neben dem Alltag). Bei 40 stauen sie sich, dann dauert ein Text 1,8 Sekunden.
- **Das Einbetten muss nachrangig sein** (`MPS=nachrang`, macht `stack.sh`). Sonst dauert ein Text bei 40 je Sekunde über eine Sekunde.
- **OCR leidet darunter:** Neben 40 Texten je Sekunde braucht eine Seite rund 7 statt 2 Sekunden.

nobody-pii-de ist nur mit künstlichen Texten trainiert. Vor dem Einsatz auf eigenen Texten prüfen, dafür gibt es `server/pii_test.py`.

## Alles gleichzeitig

Gemessen mit allen sechs Diensten auf einer Karte, also mit Gemma und 4 Prozessen für Personendaten. Die Werte für die endgültige Einstellung ohne
Gemma stehen am Ende dieses Abschnitts. Eine Suche heißt: die Frage einbetten und 100 Kandidaten neu sortieren, ohne die
Datenbank. Es kommt im Schnitt eine Suche je Sekunde. In der Tabelle steht, wie lange die mittlere und die langsamste von 20 Suchen dauert:

| Was nebenher läuft | Dienste wechseln sich ab | **MPS und Vorrang** | dazu OCR, Sprache, Gemma, Personendaten nachrangig |
|---|---|---|---|
| nichts | 0,46 / 0,67 s | 0,44 / 0,57 s | 0,44 / 0,56 s |
| Alltag: jeder Dienst hat durchgehend eine Anfrage | 4,7 / 9,6 s | **0,7 / 1,3 s** | 0,7 / 1,3 s |
| Umzug, gedrosselt: 3 Einbettungen, 8 Seiten, 16 Dokumente zugleich | 5,7 / 7,9 s | **1,3 / 2,6 s** | 1,1 / 2,4 s |
| Umzug, volle Last: 24 Einbettungen, 48 Seiten, 64 Dokumente zugleich | 10,4 / 14,3 s | **3,5 / 5,4 s** | 1,0 / 2,2 s |
| nur Einbetten mit voller Last | 2,0 / 3,0 s | **1,0 / 1,7 s** | 0,9 / 1,7 s |

`stack.sh` startet mit der Einstellung aus der mittleren Spalte, dazu kommt ein nachrangiges Einbetten. Die drei Teile:

1. **MPS (`MPS=1`):** Ohne MPS wechseln sich die Dienste auf der Karte ab, und ein langer Rechenschritt hält alle anderen auf. Mit MPS rechnen sie
   gleichzeitig. Das allein bringt den Alltag auf 0,6 Sekunden. Dafür läuft auf dem
   Server `nvidia-cuda-mps-control -d -multiuser-server`.
2. **Vorrang im Embedding (`VORRANG=1`):** Suchfragen mit `"priority": -1` schicken, dann überholen sie die Texte aus einem Umzug. Das hilft
   nur, solange viel eingebettet wird: Die Suche dauert dann 1,0 statt 1,9 Sekunden. Vorrang ohne MPS bringt im Alltag nichts.
3. **Einbetten nachrangig (`MPS=nachrang` nur für das Embedding):** Der Dienst lässt allen anderen auf der Karte den Vortritt. Das hilft den
   Personendaten am meisten: 0,1 statt 1,5 Sekunden je Text neben einem Umzug. Das Einbetten selbst bleibt fast gleich schnell.

Was man dabei wissen muss:

- **Bei einem neuen Kunden erst OCR, dann einbetten.** Neben einem Umzug mit voller Last kam die OCR kaum voran.
- **`MPS=nachrang ./ocr.sh`** lässt einen Dienst allen anderen den Vortritt. Unter voller Last bekam er dann gar nichts mehr ab, Personendaten
  brauchten 13 Sekunden je Text. Nur für Dienste nehmen, auf die niemand wartet.
- Was bei einem Absturz passiert, steht unter [Im Betrieb](#im-betrieb).
- Jede Stufe lief 25 Sekunden, das sind 10 bis 33 Suchen. Die Mittelwerte sind belastbar, die langsamsten Suchen nur ungefähr. In der ersten Spalte
  gingen im Alltag und bei den Umzügen etwa ein Drittel bis die Hälfte der Suchen durch abgebrochene Verbindungen verloren, sie fällt also eher zu gut aus.

### Einbetten und suchen zugleich

Das regelt sich von selbst: Ist nichts los, bekommt das Einbetten die ganze Karte. Kommt eine Suche, überholt sie die wartenden Texte.
Gemessen mit der endgültigen Einstellung, 24 Anfragen zugleich, 15 bis 40 Sekunden je Zeile:

| Nebenher | Einbetten | 30 Mio. Textstücke | Suche, mittlere / langsamste von 20 | Personendaten |
|---|---|---|---|---|
| nichts | 103.000 Token/s | 15 Stunden | – | – |
| 1 Suche je Sekunde | 75.500 Token/s | 20 Stunden | 0,7 / 1,8 s | – |
| dazu 20 Texte mit Personendaten je Sekunde | 64.000 Token/s | 24 Stunden | 0,7 / 1,0 s | 74 / 263 ms |
| dazu 40 | 43.700 Token/s | 35 Stunden | 0,8 / 1,4 s | 100 / 359 ms |
| dazu 80 | 20.400 Token/s | 74 Stunden | 1,0 / 1,7 s | 299 / 996 ms |

Ein Alltag ohne Umzug, mit 3 Texten je Sekunde: Suche 0,6 / 0,7 s, Personendaten 0,1 / 0,3 s, eine Seite OCR 1,8 s.

### Wie viele Suchen je Sekunde

Nebenher läuft nichts, MPS und Vorrang sind an, 40 bis 60 Sekunden je Zeile:

| Suchen je Sekunde | Kandidaten | mittlere / langsamste von 20 | GPU |
|---|---|---|---|
| 1 | 100 | 0,48 / 1,2 s | 32 % |
| **2** | 100 | **0,59 / 1,8 s** | 64 % |
| 3 | 100 | 1,6 / 3,5 s | 89 % |
| 3 | 50 | 0,29 / 0,56 s | 49 % |

Bei 100 Kandidaten ist ab rund 3 Suchen je Sekunde Schluss. Mit 50 Kandidaten geht mehr, dafür steht die richtige Stelle bei umformulierten Fragen
nur noch in 56,3 statt 62,9 % der Fälle in den ersten 5.

Nachmessen: `VORRANG=1 python load_test.py meinlauf`, welche Daten es braucht, steht oben im Skript.

### Speicher

| Dienst | Anteil | Belegt, gemessen |
|---|---|---|
| Einbetten 4B | 0.12 | 12,9 GB |
| Reranker | 0.12 | 9,9 GB |
| OCR | 0.12 | 10,9 GB |
| Sprache zu Text | 0.12 | 7,5 GB |
| Gemma 4 | 0.27 | 25,2 GB |
| Personendaten, 4 Prozesse | – | 12,6 GB |
| **Summe nach dem Start / unter Last** | | **79 / 86 von 96 GB** |
| **Ohne Gemma, mit 12 Prozessen für Personendaten** | | **84 von 96 GB** |

- Die Dienste nacheinander starten. vLLM misst beim Start, wie viel frei ist, und zwei gleichzeitige Starts stören sich.
- Gemma mit 0.55 passt nur, wenn Reranker, OCR und Personendaten aus sind.

| Tempo im Stack, die anderen Dienste ruhen | |
|---|---|
| Einbetten | 105.000 Token/s |
| OCR, nur Text, 130 dpi | 3,0 Seiten/s |
| Gemma, geschrieben | 1.240 Token/s |
| Personendaten, 4 Prozesse | 141.000 Zeichen/s |
| Sprache zu Text | 1 Stunde Ton in 3,7 s |

## Im Betrieb

**Reihenfolge bei einem neuen Bestand:** Scans durch die OCR, dann einbetten (32 Texte je Anfrage, 24 Anfragen zugleich), dann den Index bauen.
Wechselt das Embedding-Modell oder die Zahl der Dimensionen, den neuen Bestand daneben aufbauen und erst am Ende umschalten.

**Abstürze**, ausprobiert mit laufenden Anfragen an alle Dienste:

| Was passiert | Folge für die anderen |
|---|---|
| Ein Dienst wird hart beendet (`kill -9`) | keine. Mit `--restart` war die OCR nach 43 Sekunden wieder da |
| Ein Prozess der Personendaten wird hart beendet | keine, gunicorn startet ihn neu |
| Ein fremder Prozess löst einen Rechenfehler auf der GPU aus | keine |
| **Der MPS-Server stirbt** | **Alle Dienste fallen aus und kommen nicht von allein zurück** |

Im letzten Fall beendet sich das Embedding mit Code 0, `--restart on-failure` greift also nicht. Reranker, OCR und Sprache hängen, und Presidio
antwortet mit Fehlern, während `/health` weiter „ok“ sagt. Deshalb gibt es `server/watchdog.sh`: Es schickt jedem Dienst alle 20 Sekunden eine echte
Anfrage und startet neu, wer zweimal nicht antwortet. Nach dem Absturz des MPS-Servers lief damit
nach 5 Minuten alles wieder: Embedding 45 s, Reranker 70 s, OCR 38 s, Sprache 54 s, Personendaten 36 s, nacheinander.

```bash
PII_NAME=gliner PII_PORT=5110 ./watchdog.sh     # am besten als systemd-Dienst
```

**Nicht gemessen:** wie schnell die Datenbank sucht, während sie Millionen neuer Texte aufnimmt, ein Lauf über mehrere Tage und der Ausfall der
ganzen Karte. Dafür braucht es einen Ausweichweg außerhalb dieser Karte.

## Wenn die Disk nicht reicht

Ein zweites großes Image passt auf die üblichen 100 GB nicht. Dann hilft eine zweite Disk mit einem eigenen Docker darauf:

- Der zweite `dockerd` braucht auch einen eigenen `containerd`. Teilt er sich den vorhandenen, landet das Image doch auf der vollen Disk.
- Start mit eigenem `--data-root`, `--exec-root`, `-H unix:///run/docker2.sock`, `--pidfile` und `--containerd`, dazu
  `--bridge=none --iptables=false --ip6tables=false`. Danach den ersten Docker einmal neu starten, der zweite nimmt ihm das Netz `docker0` weg.
- `DOCKER_HOST=unix:///run/docker2.sock MODELS=/mnt/temp/modelle ./stt.sh` startet dann den Dienst von dort.
