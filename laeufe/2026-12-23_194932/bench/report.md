# Vergleich Qwen3-Embedding-8B

Prozentwerte, ohne Vergleich zum Original (bf16).

## germandpr, 4096 Dimensionen (1025 Fragen, 2876 Dokumente)

| Variante | nDCG@10 | Differenz | Platz 1 | Top 10 | Kosinus zu bf16 (Mittel / schlechteste 1 %) | Fragen gegen bf16-Index |
|---|---|---|---|---|---|---|
| nvfp4-ds | 83.19 | - | 64.9 | 98.9 | - | - |

## germandpr, 1024 Dimensionen (1025 Fragen, 2876 Dokumente)

| Variante | nDCG@10 | Differenz | Platz 1 | Top 10 | Kosinus zu bf16 (Mittel / schlechteste 1 %) | Fragen gegen bf16-Index |
|---|---|---|---|---|---|---|
| nvfp4-ds | 82.58 | - | 64.1 | 98.4 | - | - |

## germanquad, 4096 Dimensionen (2204 Fragen, 474 Dokumente)

| Variante | nDCG@10 | Differenz | Platz 1 | Top 10 | Kosinus zu bf16 (Mittel / schlechteste 1 %) | Fragen gegen bf16-Index |
|---|---|---|---|---|---|---|
| nvfp4-ds | 96.97 | - | 93.6 | 99.7 | - | - |

## germanquad, 1024 Dimensionen (2204 Fragen, 474 Dokumente)

| Variante | nDCG@10 | Differenz | Platz 1 | Top 10 | Kosinus zu bf16 (Mittel / schlechteste 1 %) | Fragen gegen bf16-Index |
|---|---|---|---|---|---|---|
| nvfp4-ds | 96.74 | - | 93.1 | 99.6 | - | - |

## Tempo

Kurz = ca. 380 Token pro Text, lang = ca. 3180.

| Variante | Token/s kurz | Token/s lang | Einzelanfrage |
|---|---|---|---|
| nvfp4-ds | 70,210 | 59,691 | 13.8 ms |
