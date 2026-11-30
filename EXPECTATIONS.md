# Projekt 2 – Erwartungen

## Aufgabenstellung

In diesem Projekt wird erneut *Abductive Commonsense
Reasoning* (ART) untersucht.

Das Modell erhält zwei Beobachtungen sowie zwei mögliche
Hypothesen. Ziel ist es, die plausiblere Hypothese auszuwählen.

Im Gegensatz zu Projekt 1 werden Transformer-Architekturen
sowie ein Large Language Model untersucht.

## Evaluationsmetrik

Als primäre Evaluationsmetrik wird die Accuracy
(Genauigkeit) auf dem Testdatensatz verwendet.

Da jeweils zwei Hypothesen zur Auswahl stehen, erreicht
ein zufällig entscheidendes Modell erwartungsgemäss
ungefähr 50 % Accuracy.

## Modell 1: Randomly Initialized Transformer – BERT-Small

**Erwartete Test-Accuracy: 60 %**

Durch Self-Attention kann das Modell Beziehungen zwischen
den Beobachtungen und Hypothesen berücksichtigen.

Da sämtliche Modellgewichte zufällig initialisiert werden,
muss das Modell sprachliche Zusammenhänge ausschliesslich
anhand des begrenzten Trainingsdatensatzes lernen.

Dies könnte die Leistungsfähigkeit gegenüber
vortrainierten Modellen einschränken.

## Modell 2: Pretrained Transformer – BERT-Small

**Erwartete Test-Accuracy: 70 %**

Durch das Pretraining verfügt das Modell bereits über
sprachliche Repräsentationen. Trotz identischer Architektur
wird deshalb eine höhere Accuracy als beim zufällig
initialisierten Transformer erwartet.

Durch Fine-Tuning werden die vorhandenen Gewichte
gezielt an die ART-Aufgabe angepasst.

## Modell 3: Large Language Model – Qwen3-8B

**Erwartete Test-Accuracy: 80 - 85 %**

Aufgrund der Modellgrösse, des umfangreichen Pretrainings
und der Reasoning-Fähigkeiten wird die höchste Accuracy
erwartet.

Da keine Modellgewichte angepasst werden, hängt die
Leistung unter anderem von der Qualität der verwendeten
Prompts ab.

## Hypothese

Die Hypothese lautet, dass das Pretraining bei identischer
Transformer-Architektur zu einer deutlichen Verbesserung
der Accuracy führt.

Für das Large Language Model wird aufgrund seines
umfangreichen sprachlichen Vorwissens und seiner
Reasoning-Fähigkeiten die höchste Accuracy erwartet.

Diese Erwartungen wurden vor dem Modelltraining festgelegt.
Die angegebenen Werte sind Schätzungen und keine
experimentell gemessenen Ergebnisse.