# Traffic Sign Classification
Deep Learning Projekt - Armor Ajdini, Robin Meier, Jan Steiner


---

## Projektübersicht

Dieses Projekt implementiert ein Convolutional Neural Network zur automatischen Klassifikation deutscher Verkehrsschilder anhand des German Traffic Sign Recognition Benchmark (GTSRB) Datensatzes. Das System erreicht eine Test-Genauigkeit von ca. 96% bei der Erkennung von 43 verschiedenen Verkehrsschildklassen.

### Technologie-Stack

| Bibliothek | Version | Verwendung |
|------------|---------|------------|
| TensorFlow | Latest | Deep Learning Framework |
| OpenCV | Latest | Bildverarbeitung |
| NumPy | Latest | Numerische Operationen |
| Scikit-learn | Latest | Train-Test-Split, Metriken |
| Matplotlib | Latest | Visualisierung (TkAgg Backend) |
| Seaborn | Latest | Confusion Matrix Visualisierung |
| KaggleHub | Latest | Automatischer Dataset-Download |

### Dataset: GTSRB

Der German Traffic Sign Recognition Benchmark umfasst etwa 50.000 Bilder von 43 verschiedenen Verkehrsschildtypen. Die Bildauflösung variiert zwischen 15×15 und 250×250 Pixel. Das Dataset ist unbalanciert, wobei häufige Klassen wie Geschwindigkeitsbegrenzungen deutlich mehr Samples aufweisen als seltene Warnschilder.

Herausforderungen umfassen unterschiedliche Lichtverhältnisse, wetterbedingte Variationen, perspektivische Verzerrungen und teilweise Verdeckungen.

---

## Experimentelle Entwicklung

Die finale Konfiguration wurde durch systematische Experimente zwischen Oktober und Dezember 2025 entwickelt.

### Experiment 1: Bildgrösse
**Datum:** 28. Oktober 2025

Um die optimale Eingabebildgrösse zu bestimmen, wurden verschiedene Auflösungen getestet. Das Ziel war eine Balance zwischen Genauigkeit und Recheneffizienz.

| Bildgrösse | Zeit/Epoche | Test Accuracy | Bemerkung |
|-----------|------------|---------------|-----------|
| 16×16 | 12s | 87.3% | Zahlen auf Schildern kaum lesbar |
| **32×32** | **18s** | **93.1%** | **Gute Balance** |
| 64×64 | 68s | 93.8% | Nur +0.7% für 4× Trainingszeit |
| 128×128 | 282s | 94.2% | Overfitting ab Epoche 3 |

Bei 16×16 waren Geschwindigkeitsbegrenzungen wie "30" vs "80" nicht unterscheidbar, während 32×32 alle relevanten Features erkennbar machte. Grössere Auflösungen brachten kaum Verbesserungen bei drastisch erhöhtem Rechenaufwand. Nach diesen Tests haben wir uns für 32×32 Pixel entschieden.


### Experiment 2: CNN-Architektur Tiefe
**Datum:** 03. November 2025

Es wurden verschiedene Architekturtiefen getestet, um zu prüfen ob tiefere Netze bessere Ergebnisse liefern.

**Getestete Architekturen:**
- A) Flach (1 Conv-Layer): Conv2D(32) → MaxPool → Dense(128)
- B) Standard (2 Conv-Layer): Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Dense(128)
- C) Tief (3 Conv-Layer): +Conv2D(128) → MaxPool
- D) Sehr tief (4 Conv-Layer): Doppelte Conv-Layer pro Stufe

| Architektur | Parameter | Zeit/Epoche | Val Accuracy | Bemerkung |
|-------------|-----------|------------|--------------|-----------|
| A (Flach) | ~85,000 | 15s | 91.3% | Zu simpel, lernt nicht genug Features |
| **B (Standard)** | **~180,000** | **38s** | **96.1%** | **Optimale Balance** |
| C (Tief) | ~420,000 | 72s | 96.4% | Nur +0.3%, Overfitting ab Epoche 8 |
| D (Sehr tief) | ~890,000 | 134s | 95.1% | Overfitting, Vanishing Gradients |

Architektur C zeigte starkes Overfitting (Train 98.2%, Val 96.4%), während Architektur D langsam konvergierte und instabile Gradienten in frühen Epocheen aufwies. Bei 32×32 Bildern werden Features nach 2 Conv+Pool Layern bereits stark komprimiert auf 6×6×64. Tiefere Netze überkomplizieren das Problem.

### Experiment 3: Anzahl Filter in Conv-Layern
**Datum:** 09. November 2025

Bei der 2-Layer CNN Architektur wurden verschiedene Filterkombinationen getestet.

| Filter Layer 1 | Filter Layer 2 | Parameter | Val Accuracy | Bemerkung |
|----------------|----------------|-----------|--------------|-----------|
| 16 | 32 | ~95,000 | 94.1% | Reicht nicht für komplexe Features |
| **32** | **64** | **~180,000** | **96.1%** | **Optimal** |
| 64 | 128 | ~680,000 | 96.3% | Overfitting, Val Loss oszilliert |
| 32 | 128 | ~340,000 | 95.8% | Asymmetrisch, kein Vorteil |

Die Kombination (16, 32) konnte ähnliche Schilder nicht ausreichend unterscheiden. Die Kombination (32, 64) folgt dem klassischen CNN-Pattern, Filter nach Pooling zu verdoppeln, und funktioniert hervorragend. Höhere Filterzahlen führten zu zu vielen Parametern für die Dataset-Grösse.

### Experiment 4: Dense Layer Grösse
**Datum:** 15. November 2025

Nach Flatten haben wir 6×6×64 = 2304 Features. Die optimale Grösse des Fully Connected Layers wurde getestet.

| Dense Units | Parameter | Val Accuracy | Overfitting | Bemerkung |
|-------------|-----------|--------------|-------------|-----------|
| 64 | ~160,000 | 94.8% | Minimal | Bottleneck, verliert Information |
| **128** | **~180,000** | **96.1%** | **Minimal** | **Sweet Spot** |
| 256 | ~230,000 | 96.2% | Moderat | Train: 97.8%, Val: 96.2% |
| 512 | ~340,000 | 95.9% | Stark | Train: 98.9%, Val: 95.9% |

64 Units komprimieren die 2304 Features zu stark, was zu Informationsverlust führt. 128 Units bieten gute Kompression ohne Verlust. Bei 512 Units zeigten die Loss Curves starke Divergenz zwischen Train und Val ab Epoche 6. Dense(128) bietet ausreichende Kapazität für 43 Klassen ohne Overfitting.

### Experiment 5: Dropout-Rate
**Datum:** 21. November 2025

Das initiale Modell zeigte starkes Overfitting mit 98% Training Accuracy aber nur 89% Validation Accuracy. Um dies zu beheben, wurde der Dropout nach dem Dense Layer systematisch getestet.

| Dropout Rate | Train Accuracy | Val Accuracy | Overfitting Gap |
|--------------|----------------|--------------|-----------------|
| 0.0 | 98.7% | 89.2% | 9.5% |
| 0.3 | 96.9% | 93.8% | 3.1% |
| **0.5** | **96.4%** | **95.8%** | **0.6%** |
| 0.7 | 94.1% | 93.6% | 0.5% (Underfitting) |

Dropout 0.5 zeigte die beste Generalisierung. Die Train- und Validation-Kurven verliefen ab Epoche 4 parallel, während niedrigere Raten weiterhin Overfitting zeigten und höhere Raten zu Underfitting führten. Ohne Dropout memorierte das Modell die Trainingsdaten statt zu generalisieren.

### Experiment 6: Batch Size
**Datum:** 25. November 2025

Die Batch-Grösse beeinflusst sowohl die Trainingsgeschwindigkeit als auch die Stabilität der Gradienten.

| Batch Size | Zeit/Epoche | Val Accuracy | Konvergenz-Verhalten |
|------------|------------|--------------|----------------------|
| 16 | 45s | 95.2% | Zittrige Loss Curve, hohe Varianz |
| **32** | **38s** | **96.1%** | **Smooth, stabil** |
| 64 | 35s | 95.5% | Zu glatt, lokales Minimum |
| 128 | 32s | 94.8% | Zu wenig Updates pro Epoche |

Bei Batch Size 16 sprang die Validation Loss zwischen 0.15 und 0.22, während Batch Size 32 eine smooth Kurve mit Stabilisierung bei etwa 0.14 zeigte. Grössere Batches führten zu zu glatten Gradienten und schienen in lokalen Minima gefangen zu sein. Batch Size 32 bietet den besten Kompromiss zwischen Geschwindigkeit, Stabilität und finaler Performance.

### Experiment 7: Anzahl Trainings-Epoches
**Datum:** 28. November 2025

Um die optimale Anzahl Epoches zu bestimmen, wurde das Modell über 20 Epoches trainiert und Train/Val Accuracy sowie Loss überwacht.

| Epoche | Train Acc | Val Acc | Val Loss | Bemerkung |
|-------|-----------|---------|----------|-----------|
| 1 | 71.2% | 68.9% | 1.21 | Steile Verbesserung |
| 3 | 88.4% | 86.1% | 0.52 | Rapider Fortschritt |
| 5 | 93.1% | 91.8% | 0.31 | - |
| 7 | 95.3% | 94.6% | 0.19 | Stabilisierung |
| **10** | **96.4%** | **95.9%** | **0.14** | **Optimal** |
| 12 | 96.8% | 96.0% | 0.14 | Kein Fortschritt mehr |
| 15 | 97.2% | 95.8% | 0.15 | Val Loss steigt leicht |
| 20 | 97.9% | 95.7% | 0.17 | Overfitting beginnt |

Ab Epoche 10 flacht die Val Loss Kurve ab und oszilliert. Ab Epoche 15 wächst der Gap zwischen Train und Val wieder, was auf beginnendes Overfitting hindeutet. Weitere Epoches verschwenden Rechenzeit ohne signifikante Verbesserung.

### Experiment 8: Evaluations-Metriken
**Datum:** 02. Dezember 2025

Verschiedene Metriken wurden berechnet, um zu bestimmen welche für Traffic Sign Recognition am sinnvollsten sind.

**Overall Accuracy: 96.1%**
Gibt einen guten Überblick, versteckt aber Klassenungleichgewicht.

**Per-Class Precision/Recall (Beispiele):**
- Class 0 (20 km/h): Precision 0.98, Recall 0.95, F1 0.96 (250 samples)
- Class 19 (Left curve): Precision 0.89, Recall 0.84, F1 0.86 (45 samples)
- Class 27 (Pedestrian): Precision 0.93, Recall 0.97, F1 0.95 (420 samples)

Seltene Klassen wie Class 19 haben niedrigere Scores, was das Class Imbalance Problem sichtbar macht.

**Top-3 Accuracy: 98.7%**
In realen Anwendungen könnte das System die Top-3 Predictions anzeigen, was fast perfekte Abdeckung bietet.

**Confusion Matrix - Häufigste Verwechslungen:**
- Klasse 1 (30 km/h) ↔ Klasse 2 (50 km/h): 23 Verwechslungen
- Klasse 5 (80 km/h) ↔ Klasse 3 (60 km/h): 18 Verwechslungen
- Klasse 9 (No passing) ↔ Klasse 10 (No passing >3.5t): 15 Verwechslungen

Verwechslungen treten bei visuell ähnlichen Schildern auf, vor allem bei Geschwindigkeitsbegrenzungen mit ähnlichen Ziffern.

**Entscheidung:** Overall Accuracy für Gesamtüberblick, Classification Report für Per-Class Performance und schwache Klassen, Confusion Matrix zur Identifikation systematischer Fehler.

### Experiment 9: Fehleranalyse
**Datum:** 04. Dezember 2025

50 falsch klassifizierte Bilder wurden manuell analysiert, um systematisch zu verstehen, wo und warum das System Fehler macht.

**Fehler-Kategorien:**

| Fehlertyp | Anzahl | Prozent | Beispiel |
|-----------|--------|---------|----------|
| Ähnliche Zahlen | 18 | 36% | 30 km/h als 80 km/h klassifiziert |
| Teilweise verdeckt | 12 | 24% | Schild durch Äste/Schatten verdeckt |
| Extreme Perspektive | 9 | 18% | Schild von sehr schrägem Winkel |
| Wetterbedingt | 6 | 12% | Nebel, Regen, Reflexionen |
| Seltene Klasse | 5 | 10% | Zu wenige Trainingsbeispiele |

**Detailanalyse Geschwindigkeitsbegrenzungen:**
Das Hauptproblem sind die 30, 50, 60, 80 km/h Schilder. Sie haben sehr ähnliches Layout (roter Kreis, weisser Hintergrund, Zahl) und bei 32×32 Auflösung sind die Ziffern schwer unterscheidbar. Die Verwechslung 30 → 80 passiert, weil beide runde Formen haben (0, 8, 3), und 50 → 60 weil die Digits 5 und 6 bei niedriger Auflösung ähnlich aussehen.

**Detailanalyse Seltene Klassen:**
Class 19 (Dangerous curve left) hat nur 180 Trainingsbilder versus 2010 für Class 2. Die Performance auf Class 19 zeigt Precision 0.89 und Recall 0.84, was bedeutet 16% werden übersehen. Das Class Imbalance im Dataset führt zu schlechterer Performance auf seltenen Klassen.

---

## Finale CNN-Architektur

Basierend auf allen Experimenten haben wir folgende Architektur entwickelt:

```
Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(32,32,3))
    MaxPooling2D((2,2))
    Conv2D(64, (3,3), activation='relu')
    MaxPooling2D((2,2))
    Flatten()
    Dense(128, activation='relu')
    Dropout(0.5)
    Dense(43, activation='softmax')
])
```

### Architektur-Begründung

**Convolutional Layers:**
- Layer 1 mit 32 Filtern (3×3 Kernel) ist ausreichend für erste Feature-Extraktion wie Kanten und Farben
- Layer 2 mit 64 Filtern lernt höhere Abstraktionen und kombiniert Features aus Layer 1
- 3×3 Kernel bietet kleinstes effektives Receptive Field bei minimalen Parametern
- ReLU Aktivierung löst Vanishing Gradient Problem und beschleunigt Konvergenz

**Pooling Layers:**
- MaxPooling (2×2) nach jeder Conv-Layer reduziert Dimensionen: 32×32 → 15×15 → 6×6
- Reduziert Parameter um Faktor 4 pro Pooling-Schritt
- MaxPooling bewahrt stärkste Features (wichtig für Kanten und Konturen)
- Verhindert Overfitting durch Translation Invariance

**Dense Layers:**
- Dense(128) komprimiert 2304 Features auf 128, genug für 43 Klassen
- Dropout(0.5) verhindert Co-Adaptation von Neuronen, simuliert Ensemble-Effekt
- Output Layer mit 43 Units (eine pro Klasse) und Softmax für Wahrscheinlichkeitsverteilung

**Warum diese Architektur funktioniert:**
Die Hierarchische Feature-Extraktion (Layer 1: einfache Features, Layer 2: komplexe Features, Dense: Kombination zu Predictions) ist optimal für 32×32 Bilder. Mit nur ca. 180.000 Parametern verhindert die Architektur Overfitting bei der Dataset-Grösse. Die Regularisierung durch Dropout und MaxPooling sorgt für gute Generalisierung.

### Datenvorverarbeitung

**Normalisierung:** Alle Bilder werden durch Division mit 255.0 in den [0, 1] Bereich normalisiert. Dies beschleunigt die Konvergenz und vermeidet "Exploding Gradients" bei grossen RGB-Werten (0-255).

**Train-Test-Split:** 80/20 Split mit random_state=42 für Reproduzierbarkeit. 20% (~10.000 Bilder) sind ausreichend für robuste Evaluation, während 80% (~40.000 Bilder) genug Trainingsdaten bieten.

### Training-Konfiguration

**Optimizer:** Adam wurde gewählt, da er adaptive Learning Rates pro Parameter verwendet und Momentum mit RMSprop kombiniert. Adam ist robust gegenüber Hyperparameter-Wahl und konvergiert schneller als SGD (10 vs 30+ Epoches) bei besserer finaler Accuracy (96% vs 92%).

**Loss Function:** Sparse Categorical Crossentropy, da Labels integer-kodiert sind (0-42) statt One-Hot. Dies spart Speicher und ist mathematisch äquivalent.

---

## Erwartete Ergebnisse

**Performance-Metriken:**
- Test Accuracy: ca. 96% (±1%)
- Training Time: 5-7 Minuten (CPU), 1-2 Minuten (GPU)
- Top-3 Accuracy: ca. 99%

**Typische Fehlerquellen:**
Verwechslungen bei Geschwindigkeitsbegrenzungen mit ähnlichen Zahlen, Vorfahrt-Schildern mit ähnlichen Formen, und seltenen Schildern mit wenigen Trainingsbeispielen. Stark verdeckte oder verrauschte Bilder sowie extreme Wetterbedingungen bleiben problematisch.

---

## Fazit

Das Projekt verlief insgesamt sehr gut, auch wenn es stellenweise komplizierter war als anfangs gedacht. Der GTSRB-Datensatz hat sich als ausgezeichnete Wahl erwiesen, gross genug für aussagekräftige Ergebnisse, aber nicht so überwältigend dass die Experimente Tage gedauert hätten. Die klare Struktur mit 43 Klassen hat das Debugging deutlich vereinfacht.
Besonders positiv war, dass wir relativ wenig grössere Probleme hatten. Die meisten Experimente liefen beim ersten oder zweiten Versuch durch, und wenn etwas nicht funktionierte, war der Grund meist schnell gefunden. Das systematische Vorgehen mit einem Experiment nach dem anderen hat sich bewährt, so konnten wir jede Entscheidung nachvollziehbar begründen.
Am Ende haben wir mit 96% Accuracy ein Ergebnis erreicht, mit dem wir sehr zufrieden sind. Es zeigt, dass man nicht immer riesige, komplexe Modelle braucht, manchmal reicht eine gut durchdachte, einfache Architektur völlig aus.