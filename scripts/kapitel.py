"""Bindet alle Kapitel aus kapitel/ automatisch ein (läuft vor jedem Rendern).

Erzeugt _kapitel.qmd mit einer include-Zeile pro Datei kapitel/NN-name.qmd,
sortiert nach Dateiname. Dateien, die nicht mit einer Zahl beginnen
(z. B. _entwurf.qmd), werden ignoriert.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ZIEL = ROOT / "_kapitel.qmd"

kapitel = sorted(p for p in (ROOT / "kapitel").glob("*.qmd") if re.match(r"^\d", p.name))
inhalt = "<!-- Automatisch erzeugt von scripts/kapitel.py – nicht bearbeiten. -->\n\n" + "".join(
    f"{{{{< include kapitel/{p.name} >}}}}\n\n" for p in kapitel
)

# nur schreiben, wenn sich etwas geändert hat (sonst rendert die Vorschau endlos neu)
if not ZIEL.exists() or ZIEL.read_text(encoding="utf-8") != inhalt:
    ZIEL.write_text(inhalt, encoding="utf-8")

# ---------------------------------------------------------------------------
# OJS-Platzhalter in index.qmd
# Quarto sucht {ojs}-Blöcke (für Zeilennummern in Fehlermeldungen) nur in
# index.qmd, nicht in den eingebundenen Kapiteln, und warnt sonst bei jedem Block
# „OJS block count mismatch“. Deshalb steht im YAML-Kopf von index.qmd pro
# {ojs}-Block der Kapitel eine Platzhalter-Zeile (wird nicht ausgeführt).
# ---------------------------------------------------------------------------
OJS_BLOCK = re.compile(r"^[\t ]*```+\s*\{ojs( *[ ,].*)?\}\s*$", re.MULTILINE)
anzahl = sum(len(OJS_BLOCK.findall(p.read_text(encoding="utf-8"))) for p in kapitel)

INDEX = ROOT / "index.qmd"
index = INDEX.read_text(encoding="utf-8")
platzhalter = "ojs-platzhalter: |\n" + "  ```{ojs}\n" * anzahl if anzahl else 'ojs-platzhalter: ""\n'
muster = re.compile(r"^ojs-platzhalter:.*\n(?:[ \t]+.*\n)*", re.MULTILINE)
if muster.search(index):
    neu = muster.sub(lambda _: platzhalter, index, count=1)
else:
    kommentar = "# Platzhalter für OJS-Blöcke in den Kapiteln – pflegt scripts/kapitel.py automatisch\n"
    ende = index.index("\n---", 3) + 1
    neu = index[:ende] + kommentar + platzhalter + index[ende:]
if neu != index:
    INDEX.write_text(neu, encoding="utf-8")
