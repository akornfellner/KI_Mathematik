"""Grafiken für die Folien und das Handout (werden beim Rendern erzeugt)."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

from plotstil import GRAU, HELLGRAU, PRIMAER, SEKUNDAER, TEXT


def _knoten(ax, x, y, text, farbe=PRIMAER, r=0.42, textfarbe="white", groesse=15):
    ax.add_patch(Circle((x, y), r, facecolor=farbe, edgecolor="white", linewidth=2, zorder=3))
    ax.text(x, y, text, ha="center", va="center", color=textfarbe, fontsize=groesse, zorder=4)


def _pfeil(ax, start, ende, farbe=GRAU, r=0.42, **kwargs):
    (x0, y0), (x1, y1) = start, ende
    d = np.hypot(x1 - x0, y1 - y0)
    dx, dy = (x1 - x0) / d, (y1 - y0) / d
    ax.add_patch(
        FancyArrowPatch(
            (x0 + dx * r, y0 + dy * r),
            (x1 - dx * r, y1 - dy * r),
            arrowstyle="-|>",
            mutation_scale=16,
            color=farbe,
            linewidth=2,
            zorder=2,
            **kwargs,
        )
    )


def netz_ausschnitt(zahlen: bool = False):
    """Ausgabeneuron o mit zwei Eingängen h1, h2 – für das Kettenregel-Beispiel."""
    if zahlen:
        h1, h2, w1, w2, b, o, t = "0{,}4", "0{,}6", "0{,}5", "0{,}3", "0", "0{,}5939", "1"
    else:
        h1, h2, w1, w2, b, o, t = "$h_1$", "$h_2$", "$w_1$", "$w_2$", "$b$", "$o$", "$t$"

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    p_h1, p_h2, p_o = (0.6, 2.4), (0.6, 0.4), (4.2, 1.4)

    _pfeil(ax, p_h1, p_o)
    _pfeil(ax, p_h2, p_o)
    _knoten(ax, *p_h1, "$h_1$", farbe=SEKUNDAER)
    _knoten(ax, *p_h2, "$h_2$", farbe=SEKUNDAER)
    _knoten(ax, *p_o, "$o$", r=0.5)

    ax.text(2.35, 2.25, f"$w_1 = {w1}$" if zahlen else w1, ha="center", fontsize=15)
    ax.text(2.35, 0.35, f"$w_2 = {w2}$" if zahlen else w2, ha="center", fontsize=15)
    ax.text(4.2, 0.55, f"$b = {b}$" if zahlen else f"Bias {b}", ha="center", va="top", fontsize=14)

    if zahlen:
        ax.text(0.0, 2.4, f"${h1}$", ha="right", va="center", fontsize=15)
        ax.text(0.0, 0.4, f"${h2}$", ha="right", va="center", fontsize=15)
        ax.text(4.85, 1.4, f"$o = {o}$", ha="left", va="center", fontsize=15, color=PRIMAER)
        ax.text(4.85, 0.85, f"Sollwert $t = {t}$", ha="left", va="center", fontsize=14, color=GRAU)
    else:
        ax.text(4.85, 1.4, "$o = \\sigma(w_1 h_1 + w_2 h_2 + b)$", ha="left", va="center", fontsize=14)
        ax.text(4.85, 0.85, f"Sollwert {t}", ha="left", va="center", fontsize=14, color=GRAU)

    ax.set_xlim(-0.8, 8.6)
    ax.set_ylim(-0.3, 3.0)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig


def wortvektoren():
    """Vereinfachte 2D-Darstellung: König − Mann + Frau ≈ Königin."""
    punkte = {
        "Mann": (1.0, 1.0),
        "Frau": (1.6, 3.0),
        "König": (4.2, 1.6),
        "Königin": (4.8, 3.6),
    }
    fig, ax = plt.subplots(figsize=(7, 4.4))

    def pfeil(a, b, farbe, stil="-"):
        ax.annotate(
            "",
            xy=punkte[b],
            xytext=punkte[a],
            arrowprops=dict(arrowstyle="-|>", color=farbe, lw=2.2, linestyle=stil, mutation_scale=16),
        )

    pfeil("Mann", "Frau", SEKUNDAER)
    pfeil("König", "Königin", SEKUNDAER, "--")
    pfeil("Mann", "König", GRAU)
    pfeil("Frau", "Königin", GRAU, "--")

    for name, (x, y) in punkte.items():
        ax.scatter(x, y, s=90, color=PRIMAER, zorder=3, edgecolor="white", linewidth=1.5)
        ax.text(x + 0.12, y + 0.12, name, fontsize=14)

    ax.text(0.55, 2.15, "„weiblich“", color=SEKUNDAER, fontsize=12, rotation=70)
    ax.text(2.5, 1.0, "„königlich“", color=GRAU, fontsize=12, rotation=8)

    ax.set_xlim(0, 6)
    ax.set_ylim(0, 4.4)
    ax.set_xlabel("Dimension 1")
    ax.set_ylabel("Dimension 2")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("König − Mann + Frau ≈ Königin", fontsize=14)
    return fig


def agent_schleife():
    """Der Arbeitszyklus eines KI-Agenten."""
    schritte = [
        ("Verstehen", "Ziel klären,\nRückfragen stellen"),
        ("Kontext", "Dateien lesen,\nrecherchieren"),
        ("Planen", "Schritte\nfestlegen"),
        ("Handeln", "Dateien schreiben,\nBefehle ausführen"),
        ("Prüfen", "kompilieren,\nnachrechnen"),
    ]
    n = len(schritte)
    fig, ax = plt.subplots(figsize=(9, 6.6))
    R, r = 2.2, 0.8
    winkel = [np.pi / 2 - 2 * np.pi * i / n for i in range(n)]
    pos = [(R * np.cos(w), R * np.sin(w)) for w in winkel]

    for i in range(n):
        ax.add_patch(
            FancyArrowPatch(
                pos[i],
                pos[(i + 1) % n],
                connectionstyle="arc3,rad=-0.28",
                arrowstyle="-|>",
                mutation_scale=20,
                color=GRAU,
                linewidth=2,
                shrinkA=40,
                shrinkB=40,
                zorder=1,
            )
        )

    for (titel, detail), (x, y), w in zip(schritte, pos, winkel):
        ax.add_patch(Circle((x, y), r, facecolor=PRIMAER, edgecolor="white", linewidth=3, zorder=2))
        ax.text(x, y, titel, ha="center", va="center", color="white", fontsize=11.5, weight="bold", zorder=3)
        cx, cy = np.cos(w), np.sin(w)
        ha = "center" if abs(cx) < 0.3 else ("left" if cx > 0 else "right")
        va = "bottom" if cy > 0.9 else ("center" if abs(cy) < 0.9 else "top")
        ax.text(
            x + cx * (r + 0.18),
            y + cy * (r + 0.18),
            detail,
            ha=ha,
            va=va,
            fontsize=11,
            color=TEXT,
            linespacing=1.3,
        )

    ax.add_patch(
        FancyBboxPatch(
            (-1.15, -0.42), 2.3, 0.84, boxstyle="round,pad=0.08", facecolor=HELLGRAU, edgecolor="none", zorder=0
        )
    )
    ax.text(0, 0.1, "Mensch", ha="center", va="center", fontsize=13, weight="bold")
    ax.text(0, -0.2, "gibt Ziel vor & prüft", ha="center", va="center", fontsize=10, color=GRAU)

    ax.set_xlim(-5.2, 5.2)
    ax.set_ylim(-3.3, 3.9)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig


def attention():
    """Attention-Gewichte (vereinfachte Beispielwerte) für „Das ist mein Lieblingslied von Queen.“

    Jede Zeile zeigt, wie stark ein Wort auf die vorigen Wörter „achtet“ (Softmax über die Zeile).
    Wie in GPT-Modellen sieht jedes Wort nur sich selbst und die Wörter davor.
    """
    from matplotlib.colors import LinearSegmentedColormap

    woerter = ["Das", "ist", "mein", "Lieblings-\nlied", "von", "Queen"]
    n = len(woerter)
    # Bewertungen q_i · k_j (ausgedacht, aber plausibel); Softmax macht daraus Gewichte
    scores = np.array(
        [
            [2.0, 0, 0, 0, 0, 0],
            [1.2, 1.5, 0, 0, 0, 0],
            [0.3, 0.8, 1.6, 0, 0, 0],
            [0.2, 0.4, 1.8, 1.5, 0, 0],
            [0.1, 0.2, 0.4, 1.9, 1.0, 0],
            [0.0, 0.2, 0.6, 3.0, 1.2, 1.5],
        ]
    )
    maske = np.tril(np.ones((n, n), dtype=bool))
    z = np.where(maske, scores, -np.inf)
    gewichte = np.exp(z - z.max(axis=1, keepdims=True))
    gewichte /= gewichte.sum(axis=1, keepdims=True)

    cmap = LinearSegmentedColormap.from_list("attention", [HELLGRAU, PRIMAER])
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    werte = np.ma.masked_where(~maske, gewichte)
    ax.imshow(werte, cmap=cmap, vmin=0, vmax=1)

    for i in range(n):
        for j in range(i + 1):
            g = gewichte[i, j]
            farbe = "white" if g > 0.45 else TEXT
            ax.text(j, i, f"{g:.2f}".replace(".", ","), ha="center", va="center", fontsize=11, color=farbe)

    # Zeile „Queen“ hervorheben
    ax.add_patch(
        FancyBboxPatch(
            (-0.5, n - 1.5), n, 1, boxstyle="square,pad=0", fill=False, edgecolor=SEKUNDAER, linewidth=2.5
        )
    )

    ax.set_xticks(range(n), woerter, fontsize=11)
    ax.set_yticks(range(n), [w.replace("-\n", "") for w in woerter], fontsize=11)
    ax.xaxis.tick_top()
    ax.set_xlabel("… achtet auf dieses Wort (Key)", labelpad=10)
    ax.xaxis.set_label_position("top")
    ax.set_ylabel("Dieses Wort (Query) …")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return fig


_WOERTER = ["blau", "grün", "rot", "schwarz", "gelb", "lila", "Elefant"]
_LOGITS = np.array([3.0, 2.2, 1.9, 1.2, 0.9, 0.4, -2.5])


def _komma(x, stellen=2):
    return f"{x:.{stellen}f}".replace(".", ",")


def zufallsskala(temperaturen=(0.5, 1.5), zufallszahl=0.70):
    """Sampling des nächsten Wortes: Ein Balken von 0 bis 1 wird in Abschnitte geteilt,
    deren Längen die Softmax-Wahrscheinlichkeiten sind. Die Zufallszahl zeigt wie ein Pfeil
    auf das gewählte Wort – je Temperatur ein Balken."""
    n = len(temperaturen)
    fig, achsen = plt.subplots(n, 1, figsize=(12, 2.4 * n + 0.2), squeeze=False)
    for ax, T in zip(achsen[:, 0], temperaturen):
        z = _LOGITS / T
        p = np.exp(z - z.max())
        p /= p.sum()
        grenzen = np.concatenate([[0], np.cumsum(p)])
        gewaehlt = int(np.searchsorted(grenzen, zufallszahl, side="right") - 1)

        hoehe = 0.8
        for i, (wort, links, breite) in enumerate(zip(_WOERTER, grenzen[:-1], p)):
            farbe = PRIMAER if i % 2 == 0 else SEKUNDAER
            textfarbe = "white" if i % 2 == 0 else TEXT
            ax.add_patch(plt.Rectangle((links, -hoehe / 2), breite, hoehe, facecolor=farbe, edgecolor="none"))
            mitte = links + breite / 2
            if breite >= 0.025 + 0.011 * len(wort):  # Wort passt in den Abschnitt
                ax.text(mitte, 0.08, wort, ha="center", va="center", fontsize=13, color=textfarbe,
                        weight="bold" if i == gewaehlt else "normal")
                ax.text(mitte, -0.22, f"{breite * 100:.0f} %", ha="center", va="center", fontsize=10,
                        color=textfarbe)
            elif breite >= 0.015:  # schmaler Abschnitt: Wort darüber
                ax.text(mitte, hoehe / 2 + 0.08, wort, ha="center", va="bottom", fontsize=10, color=GRAU)

        # gewählten Abschnitt umranden, ganzen Balken einrahmen
        ax.add_patch(plt.Rectangle((grenzen[gewaehlt], -hoehe / 2), p[gewaehlt], hoehe, facecolor="none",
                                   edgecolor=TEXT, linewidth=3, zorder=4))
        ax.add_patch(plt.Rectangle((0, -hoehe / 2), 1, hoehe, facecolor="none", edgecolor=TEXT, linewidth=1.2,
                                   zorder=3))

        # Pfeil der Zufallszahl
        ax.annotate("", xy=(zufallszahl, -hoehe / 2 - 0.03), xytext=(zufallszahl, -1.25),
                    arrowprops=dict(arrowstyle="-|>", color=TEXT, lw=2.2, mutation_scale=18))
        ax.text(zufallszahl, -1.32, f"Zufallszahl {_komma(zufallszahl)}", ha="center", va="top", fontsize=12)

        # Beschriftung 0 und 1 an den Enden
        ax.text(0, -hoehe / 2 - 0.12, "0", ha="center", va="top", fontsize=12)
        ax.text(1, -hoehe / 2 - 0.12, "1", ha="center", va="top", fontsize=12)

        ax.text(-0.02, 0, f"$T = {_komma(T, 1).replace(',', '{,}')}$", ha="right", va="center", fontsize=14)
        ax.text(1.02, 0, f"→ „{_WOERTER[gewaehlt]}“", ha="left", va="center", fontsize=14, color=PRIMAER,
                weight="bold")

        ax.set_xlim(0, 1)
        ax.set_ylim(-1.85, 0.75)
        ax.axis("off")
    fig.tight_layout(h_pad=1.0)
    return fig


def ausgabe_matrix():
    """Vom Vektor des letzten Tokens zu den Wahrscheinlichkeiten:
    W_U · h = z (Logits, eine Zeile pro Token im Vokabular), danach Softmax."""
    n_w, d = len(_WOERTER), 6
    rng = np.random.default_rng(3)
    W = rng.normal(size=(n_w, d))
    h = rng.normal(size=d)
    p = np.exp(_LOGITS - _LOGITS.max())
    p /= p.sum()

    fig, ax = plt.subplots(figsize=(13, 6.2))
    c = 0.5  # Zellengröße
    top = 0.0
    hl = 0  # hervorgehobene Zeile: „blau“

    def zelle(x, y, wert, farbe_pos=PRIMAER, rahmen=None):
        staerke = min(abs(wert) / 2, 1)
        ax.add_patch(plt.Rectangle((x, y), c, c, facecolor=farbe_pos, alpha=0.15 + 0.6 * staerke,
                                   edgecolor="none"))
        ax.add_patch(plt.Rectangle((x, y), c, c, facecolor="none", edgecolor="white", linewidth=1.5))

    def zeilen_y(i):
        return top - (i + 1) * c

    # --- Matrix W_U ---
    x0 = 1.6
    for i in range(n_w):
        for j in range(d):
            zelle(x0 + j * c, zeilen_y(i), W[i, j])
        ax.text(x0 - 0.15, zeilen_y(i) + c / 2, _WOERTER[i], ha="right", va="center", fontsize=13,
                weight="bold" if i == hl else "normal")
    ax.text(x0 - 0.15, zeilen_y(n_w) + c / 2 + 0.05, "⋮", ha="right", va="center", fontsize=16, color=GRAU)
    ax.text(x0 + d * c / 2, zeilen_y(n_w) + c / 2 + 0.05, "⋮", ha="center", va="center", fontsize=16,
            color=GRAU)
    ax.add_patch(plt.Rectangle((x0, zeilen_y(hl)), d * c, c, facecolor="none", edgecolor=SEKUNDAER,
                               linewidth=3, zorder=5))
    ax.text(x0 + d * c / 2, top + 0.35, "$W_U$", ha="center", va="bottom", fontsize=17)
    ax.text(x0 + d * c / 2, top + 0.12, "eine Zeile pro Token", ha="center", va="bottom", fontsize=11, color=GRAU)

    # --- Mal-Zeichen und Vektor h ---
    ax.text(x0 + d * c + 0.4, zeilen_y(3) + c / 2, "$\\cdot$", ha="center", va="center", fontsize=40)
    xh = x0 + d * c + 0.8
    y_h0 = zeilen_y(0) - 0.0
    for j in range(d):
        zelle(xh, top - (j + 1) * c - 0.25, h[j])
    ax.add_patch(plt.Rectangle((xh, top - d * c - 0.25), c, d * c, facecolor="none", edgecolor=SEKUNDAER,
                               linewidth=3, zorder=5))
    ax.text(xh + c / 2, top + 0.35, "$\\vec h$", ha="center", va="bottom", fontsize=17)
    ax.text(xh + c / 2, top - d * c - 0.4, "Vektor von\n„ist“ nach der\nletzten Schicht", ha="center",
            va="top", fontsize=11, color=GRAU)

    # --- Gleichheitszeichen und Logits z ---
    ax.text(xh + c + 0.45, zeilen_y(3) + c / 2, "$=$", ha="center", va="center", fontsize=22)
    xz = xh + c + 0.9
    breite_z = 1.0
    for i in range(n_w):
        ax.add_patch(plt.Rectangle((xz, zeilen_y(i)), breite_z, c, facecolor=HELLGRAU, edgecolor="white",
                                   linewidth=1.5))
        ax.text(xz + breite_z / 2, zeilen_y(i) + c / 2, _komma(_LOGITS[i], 1).replace("-", "−"), ha="center",
                va="center", fontsize=13)
    ax.text(xz + breite_z / 2, zeilen_y(n_w) + c / 2 + 0.05, "⋮", ha="center", va="center", fontsize=16,
            color=GRAU)
    ax.add_patch(plt.Rectangle((xz, zeilen_y(hl)), breite_z, c, facecolor="none", edgecolor=SEKUNDAER,
                               linewidth=3, zorder=5))
    ax.text(xz + breite_z / 2, top + 0.35, "$\\vec z$", ha="center", va="bottom", fontsize=17)
    ax.text(xz + breite_z / 2, top + 0.12, "Logits", ha="center", va="bottom", fontsize=11, color=GRAU)

    # --- Softmax-Pfeil und Wahrscheinlichkeiten ---
    xa0, xa1 = xz + breite_z + 0.2, xz + breite_z + 1.9
    ya = zeilen_y(3) + c / 2
    ax.annotate("", xy=(xa1, ya), xytext=(xa0, ya),
                arrowprops=dict(arrowstyle="-|>", color=TEXT, lw=2, mutation_scale=18))
    ax.text((xa0 + xa1) / 2, ya + 0.15, "Softmax", ha="center", va="bottom", fontsize=13)
    ax.text((xa0 + xa1) / 2, ya - 0.15, "mit Temperatur $T$", ha="center", va="top", fontsize=11, color=GRAU)

    xp = xa1 + 0.25
    breite_p = 1.3
    for i in range(n_w):
        ax.add_patch(plt.Rectangle((xp, zeilen_y(i)), breite_p, c, facecolor=PRIMAER, alpha=0.15 + 0.85 * p[i] / p.max(),
                                   edgecolor="white", linewidth=1.5))
        ax.text(xp + breite_p / 2, zeilen_y(i) + c / 2, f"{p[i] * 100:.1f} %".replace(".", ","), ha="center",
                va="center", fontsize=13, color="white" if p[i] > 0.3 else TEXT)
    ax.text(xp + breite_p / 2, zeilen_y(n_w) + c / 2 + 0.05, "⋮", ha="center", va="center", fontsize=16,
            color=GRAU)
    ax.text(xp + breite_p / 2, top + 0.35, "$\\vec p$", ha="center", va="bottom", fontsize=17)
    ax.text(xp + breite_p / 2, top + 0.12, "Wahrscheinlichkeiten", ha="center", va="bottom", fontsize=11,
            color=GRAU)
    ax.text(xp + breite_p / 2, zeilen_y(n_w) - 0.35, "Summe $= 1$", ha="center", va="top", fontsize=11,
            color=GRAU)

    # Erklärung der hervorgehobenen Zeile
    ax.text(x0 - 1.4, zeilen_y(n_w) - 1.0,
            "Jede Zeile von $W_U$ ist ein „Wortvektor“.  "
            "Bewertung von „blau“ $=$ Skalarprodukt aus Zeile „blau“ und $\\vec h$ $= 3{,}0$",
            ha="left", va="top", fontsize=12, color=TEXT)

    ax.set_xlim(x0 - 1.5, xp + breite_p + 0.8)
    ax.set_ylim(zeilen_y(n_w) - 1.5, top + 0.9)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig


def multi_head():
    """Multi-Head Attention: Die Ergebnisse der Heads werden zu einem langen Spaltenvektor
    aneinandergehängt und mit W_O multipliziert (wie q = W_Q · x). Jeder Eintrag des Ergebnisses
    ist ein Skalarprodukt einer Zeile von W_O mit diesem Vektor und enthält damit Anteile
    aller Heads – die Heads werden „vermischt“."""
    import matplotlib.colors as mcolors

    hintergrund = mpl_hintergrund()
    hell = tuple(0.45 * a + 0.55 * b for a, b in zip(mcolors.to_rgb(PRIMAER), mcolors.to_rgb(hintergrund)))
    farben = [PRIMAER, SEKUNDAER, hell]
    namen = ["Head 1", "Head 2", "Head 96"]
    k = 4  # Zellen pro Head (stehen für 128 Einträge)
    n = len(farben) * k
    c = 0.42  # Zellengröße
    lucke = 0.14  # Abstand zwischen den Blöcken der Heads
    rng = np.random.default_rng(7)
    W = rng.normal(size=(n, n))
    hl = 2  # hervorgehobene Zeile / hervorgehobener Eintrag

    def rand(x, y, b, h, farbe=TEXT, lw=2.5):
        ax.add_patch(plt.Rectangle((x, y), b, h, facecolor="none", edgecolor=farbe, linewidth=lw, zorder=5))

    def zelle(x, y, farbe, alpha=1.0, b=c):
        ax.add_patch(plt.Rectangle((x, y), b, c, facecolor=farbe, alpha=alpha, edgecolor="none"))
        ax.add_patch(plt.Rectangle((x, y), b, c, facecolor="none", edgecolor=hintergrund, linewidth=1.2))

    def versatz(i):  # Abstand der i-ten Zelle vom Anfang (mit Lücken zwischen den Heads)
        return i * c + (i // k) * lucke

    laenge = versatz(n - 1) + c
    oben = laenge / 2

    def y_zeile(i):  # y-Position der i-ten Zelle im zusammengehängten Vektor (von oben)
        return oben - versatz(i) - c

    h_z = laenge / n  # Zeilenhöhe von W_O und Ergebnis (Zeilen gehören zu keinem Head, daher ohne Lücken)

    def y_gleich(i):
        return oben - (i + 1) * h_z

    fig, ax = plt.subplots(figsize=(11, 6.2))

    # --- Matrix W_O: die Spaltenblöcke gehören zu den Heads ---
    x_w = 0.0
    for i in range(n):
        for j in range(n):
            ax.add_patch(plt.Rectangle((x_w + versatz(j), y_gleich(i)), c, h_z, facecolor=farben[j // k],
                                       alpha=0.12 + 0.6 * min(abs(W[i, j]) / 2, 1), edgecolor="none"))
            ax.add_patch(plt.Rectangle((x_w + versatz(j), y_gleich(i)), c, h_z, facecolor="none",
                                       edgecolor=hintergrund, linewidth=1.2))
    rand(x_w, y_gleich(hl), laenge, h_z)
    ax.text(x_w + laenge / 2, oben + 0.15, "$W_O$", ha="center", va="bottom", fontsize=24)
    ax.text(x_w + laenge / 2, -oben - 0.2, "12288 × 12288, gelernt", ha="center", va="top", fontsize=14,
            color=GRAU)

    # --- Mal-Zeichen und aneinandergehängter Spaltenvektor ---
    ax.add_patch(Circle((laenge + 0.4, 0), 0.07, color=TEXT))
    x_v = laenge + 0.8
    for i in range(n):
        zelle(x_v, y_zeile(i), farben[i // k])
    rand(x_v, -oben, c, laenge, lw=2)
    for h, name in enumerate(namen):
        y_m = y_zeile(h * k + k - 1) + k * c / 2
        ax.plot([x_v + c + 0.12] * 2, [y_m - k * c / 2 + 0.04, y_m + k * c / 2 - 0.04], color=GRAU, lw=1.5)
        ax.text(x_v + c + 0.25, y_m, name, ha="left", va="center", fontsize=15)
    ax.text(x_v + c + 0.25, (y_zeile(2 * k - 1) + y_zeile(2 * k)) / 2 + c / 2, "⋮", ha="left", va="center",
            fontsize=15, color=GRAU)
    ax.text(x_v + c / 2, oben + 0.15, "aneinander-\ngehängt", ha="center", va="bottom", fontsize=15)
    ax.text(x_v + c / 2, -oben - 0.2, "$96 \\cdot 128 = 12288$", ha="center", va="top", fontsize=14,
            color=GRAU)

    # --- Ergebnis: jeder Eintrag enthält Anteile aller Heads ---
    x_g = x_v + c + 2.0
    ax.text(x_g, 0, "$=$", ha="center", va="center", fontsize=26)
    x_e = x_g + 0.45
    b_e = 2.5 * c  # breitere Zellen, damit die Anteile gut sichtbar sind
    for i in range(n):
        anteile = np.array([np.abs(W[i, h * k:(h + 1) * k]).sum() for h in range(len(farben))])
        anteile /= anteile.sum()
        x = x_e
        for farbe, a in zip(farben, anteile):
            ax.add_patch(plt.Rectangle((x, y_gleich(i)), a * b_e, h_z, facecolor=farbe, edgecolor="none"))
            x += a * b_e
        ax.add_patch(plt.Rectangle((x_e, y_gleich(i)), b_e, h_z, facecolor="none", edgecolor=hintergrund,
                                   linewidth=1.5))
    rand(x_e, y_gleich(hl), b_e, h_z)
    ax.text(x_e + b_e / 2, oben + 0.15, "vermischt", ha="center", va="bottom", fontsize=17, weight="bold")
    ax.text(x_e + b_e + 0.25, y_gleich(hl) + h_z / 2,
            "jeder Eintrag\nenthält Anteile\naller Heads", ha="left", va="center", fontsize=14, color=GRAU)

    ax.set_xlim(-0.3, x_e + b_e + 2.6)
    ax.set_ylim(-oben - 0.8, oben + 1.1)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig


def feedforward():
    """Eine Transformer-Schicht von der Seite: Token-Vektoren → Attention → Vektoren →
    Feedforward-Netz (MLP) → Vektoren. Das Feedforward-Netz ist hervorgehoben; es wird auf jedes
    Token einzeln (mit denselben Gewichten) angewendet. Kanten: positive Gewichte PRIMAER,
    negative SEKUNDAER."""
    hintergrund = mpl_hintergrund()
    woerter = ["Das", "ist", "mein", "Lieblings-\nlied", "von", "Queen"]
    m = 8  # Zellen pro Vektor (stehen für 12288 Einträge)
    c = 0.3  # Zellengröße
    dx = 0.42  # Abstand der Token-Spalten
    oben = m * c / 2
    rng = np.random.default_rng(3)

    fig, ax = plt.subplots(figsize=(13, 5.6))

    def vektoren(x0, worte=False):
        for j in range(len(woerter)):
            x = x0 + j * dx
            for i in range(m):
                ax.add_patch(plt.Rectangle((x, oben - (i + 1) * c), c, c, facecolor=GRAU,
                                           alpha=0.2 + 0.6 * rng.random(), edgecolor=hintergrund, linewidth=1.2))
            ax.add_patch(plt.Rectangle((x, -oben), c, 2 * oben, facecolor="none", edgecolor=TEXT, linewidth=1.2))
            if worte:
                ax.text(x + c / 2, oben + 0.2, woerter[j].replace("-\n", ""), ha="left", va="bottom",
                        fontsize=13, rotation=45, rotation_mode="anchor")
        return x0 + (len(woerter) - 1) * dx + c

    def pfeil(x0, x1):
        ax.add_patch(FancyArrowPatch((x0, 0), (x1, 0), arrowstyle="-|>", mutation_scale=18, color=GRAU,
                                     linewidth=2))

    # --- Vektoren vor der Schicht ---
    x_ende = vektoren(0.0, worte=True)

    # --- Attention (blass, schon bekannt) ---
    a0, a1 = x_ende + 0.5, x_ende + 2.3
    pfeil(x_ende + 0.05, a0 - 0.05)
    ax.add_patch(FancyBboxPatch((a0, -oben - 0.3), a1 - a0, 2 * oben + 0.6, boxstyle="round,pad=0.05",
                                facecolor=HELLGRAU, edgecolor=GRAU, linewidth=1.5, alpha=0.6))
    ys = np.linspace(-oben + 0.2, oben - 0.2, len(woerter))
    for y0 in ys:
        for y1 in ys:
            ax.plot([a0 + 0.2, a1 - 0.2], [y0, y1], color=GRAU, alpha=0.35, lw=1)
    ax.text((a0 + a1) / 2, oben + 0.5, "Attention", ha="center", va="bottom", fontsize=17, color=GRAU)
    ax.text((a0 + a1) / 2, -oben - 0.5, "Wörter tauschen\nInformation aus", ha="center", va="top",
            fontsize=13, color=GRAU)
    pfeil(a1 + 0.05, a1 + 0.45)

    # --- Vektoren nach der Attention ---
    x2 = a1 + 0.5
    x_ende = vektoren(x2)

    # --- Feedforward-Netz (hervorgehoben) ---
    f0 = x_ende + 0.5
    pfeil(x_ende + 0.05, f0 - 0.05)
    x_ein, x_ver, x_aus = f0 + 0.45, f0 + 2.2, f0 + 3.95
    f1 = x_aus + 0.45
    n_ver = 16
    y_ein = oben - (np.arange(m) + 0.5) * c
    y_ver = np.linspace(2.0, -2.0, n_ver)
    ax.add_patch(FancyBboxPatch((f0, -2.35), f1 - f0, 4.7, boxstyle="round,pad=0.05", facecolor="none",
                                edgecolor=PRIMAER, linewidth=2.5))
    for xa, ya, xb, yb in [(x_ein, y_ein, x_ver, y_ver), (x_ver, y_ver, x_aus, y_ein)]:
        w = rng.normal(size=(len(ya), len(yb)))
        for i, y0 in enumerate(ya):
            for k, y1 in enumerate(yb):
                ax.plot([xa, xb], [y0, y1], color=PRIMAER if w[i, k] > 0 else SEKUNDAER,
                        alpha=min(0.12 + 0.3 * abs(w[i, k]), 0.9), lw=0.9, zorder=1)
    for x, ys_ in [(x_ein, y_ein), (x_ver, y_ver), (x_aus, y_ein)]:
        for y in ys_:
            ax.add_patch(Circle((x, y), 0.09, facecolor=TEXT, edgecolor=hintergrund, linewidth=1, zorder=3))
    ax.text((f0 + f1) / 2, 2.5, "Feedforward-Netz", ha="center", va="bottom", fontsize=19,
            weight="bold", color=PRIMAER)
    ax.text((f0 + f1) / 2, -2.5, "jedes Wort für sich,\nmit denselben Gewichten", ha="center", va="top",
            fontsize=13)
    ax.text(x_ein, -oben - 0.15, "12288", ha="center", va="top", fontsize=10, color=GRAU)
    ax.text(x_ver + 0.25, -2.05, "49152", ha="left", va="center", fontsize=10, color=GRAU)
    ax.text(x_aus, -oben - 0.15, "12288", ha="center", va="top", fontsize=10, color=GRAU)
    pfeil(f1 + 0.05, f1 + 0.45)

    # --- Vektoren nach der Schicht, dann weiter ---
    x_ende = vektoren(f1 + 0.5)
    ax.text(x_ende + 0.3, 0, "…", ha="left", va="center", fontsize=26, color=GRAU)
    ax.text(x_ende + 0.3, -0.6, "nächste\nSchicht", ha="left", va="top", fontsize=12, color=GRAU)

    ax.set_xlim(-0.2, x_ende + 1.9)
    ax.set_ylim(-3.4, 3.4)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig


def mpl_hintergrund():
    """Hintergrundfarbe der Grafik (für Zellränder und Farbmischungen)."""
    import matplotlib as mpl

    farbe = mpl.rcParams["axes.facecolor"]
    return "#191919" if farbe == "none" else farbe


def training(alpha, t=0.8, schritte=30):
    """Gradient Descent am Beispielnetz (x = (0,6; 0,4), W1, w = (0,7; −0,5), Sigmoid, Bias 0).

    Gibt pro Schritt die Ausgabe o und den Fehler L = (t − o)² zurück.
    Dieselbe Rechnung steckt (in JavaScript) in der interaktiven Folie „Lernrate ausprobieren“.
    """

    def sigmoid(z):
        return 1 / (1 + np.exp(-z))

    x = np.array([0.6, 0.4])
    W = np.array([[0.8, -0.2], [0.4, 0.9]])
    w = np.array([0.7, -0.5])
    o_verlauf, l_verlauf = [], []
    for _ in range(schritte + 1):
        h = sigmoid(W @ x)
        o = sigmoid(w @ h)
        o_verlauf.append(o)
        l_verlauf.append((t - o) ** 2)
        d = -2 * (t - o) * o * (1 - o)  # dL/dz am Ausgang
        dh = d * w * h * (1 - h)  # zurück in die versteckte Schicht (mit den alten w)
        w = w - alpha * d * h
        W = W - alpha * np.outer(dh, x)
    return np.array(o_verlauf), np.array(l_verlauf)


def lernrate_verlauf(alphas=(0.1, 5, 20, 60), t=0.8, schritte=30):
    """Statische Fassung der interaktiven Lernraten-Folie (fürs Handout)."""
    fig, (ax_o, ax_l) = plt.subplots(1, 2, figsize=(10, 3.8))
    farben = [GRAU, SEKUNDAER, PRIMAER, TEXT]
    stile = ["-", "-", "-", "--"]
    k = np.arange(schritte + 1)
    for alpha, farbe, stil in zip(alphas, farben, stile):
        o, l = training(alpha, t, schritte)
        label = f"$\\alpha = {_komma(alpha, 1 if alpha < 1 else 0)}$".replace(",", "{,}")
        ax_o.plot(k, o, color=farbe, linestyle=stil, lw=2.2, label=label)
        ax_l.plot(k, l, color=farbe, linestyle=stil, lw=2.2, label=label)

    ax_o.axhline(t, color=GRAU, lw=1.2, linestyle=":")
    ax_o.text(schritte, t - 0.015, f"Ziel $t = {_komma(t, 1)}$".replace(",", "{,}"), ha="right", va="top",
              color=GRAU, fontsize=11)
    ax_o.set_title("Ausgabe $o$")
    ax_o.set_ylim(0.5, 1.02)
    ax_l.set_title("Fehler $L = (t-o)^2$")
    ax_l.set_ylim(0, None)
    for ax in (ax_o, ax_l):
        ax.set_xlabel("Schritt")
        ax.yaxis.set_major_formatter(lambda v, _: _komma(v, 2))
    ax_l.legend(loc="upper right", fontsize=11)
    fig.tight_layout()
    return fig
