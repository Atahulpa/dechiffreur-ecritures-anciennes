"""Fabrique des exemples réels : aligne les transcriptions d'archives avec les signes détectés.

Une transcription dit QUELS signes se suivent, pas OÙ. Le détecteur dit où. Un alignement
de séquences relie les deux ; on ne garde que les correspondances solides.
"""
import argparse, collections, csv, glob, json, math, os

import numpy as np
from PIL import Image

from cuneiforme import CV, ICI, LecteurCuneiforme, annotations, ranger

D = f"{ICI}/donnees/cdli_plus"


def transcriptions(classes):
    """(tablette, segment) -> lignes d'indices de classe (-1 : signe cassé ou inconnu)."""
    ind, T = {c: i for i, c in enumerate(classes)}, collections.defaultdict(lambda: collections.defaultdict(list))
    for f in glob.glob(f"{CV}/transliterations/*saa*.csv"):
        with open(f, encoding="utf8") as h:
            for l in csv.DictReader(h):
                k = ind.get(int(l["mzl_label"]), -1) if l["status"] != "0" else -1
                T[l["tablet_CDLI"], os.path.basename(f)[17:22], l["segm_idx"]][int(l["line_idx"])].append(k)
    return T


def aligner(S, trou=-.7):
    """S[i, j] : affinité boîte i / signe j. Renvoie le score et les paires alignées."""
    n, m = S.shape
    S = S.tolist()                       # listes Python : dix fois plus rapide que numpy case à case
    M = [[trou * j for j in range(m + 1)]] + [[trou * i] + [0.] * m for i in range(1, n + 1)]
    P = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        h, c, s, p = M[i - 1], M[i], S[i - 1], P[i]
        for j in range(1, m + 1):
            v, d, g = h[j - 1] + s[j - 1], h[j] + trou, c[j - 1] + trou
            if v >= d and v >= g: c[j] = v
            elif d >= g: c[j] = d; p[j] = 1
            else: c[j] = g; p[j] = 2
    i, j, out = n, m, []
    while i and j:
        if P[i][j] == 0: out.append((i - 1, j - 1)); i -= 1; j -= 1
        elif P[i][j] == 1: i -= 1
        else: j -= 1
    return M[n][m], out[::-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--appareil", default="mps"); a = ap.parse_args()
    L = LecteurCuneiforme(a.appareil); T = transcriptions(L.classes); N = len(L.classes)
    interdites = set(annotations("test"))
    out, vus, lignes_ok, lignes_tot = [], 0, 0, 0
    for f in sorted(glob.glob(f"{CV}/segments/*saa*.csv")):
        col = os.path.basename(f)[16:21]
        with open(f, encoding="utf8") as h:
            segs = [l for l in csv.DictReader(h) if l["assigned"] == "True"]
        for s in segs:
            t = s["tablet_CDLI"]; cle = (t, col, s["segm_idx"]); chemin = f"{D}/{t}.jpg"
            if t in interdites or cle not in T or not os.path.exists(chemin):
                continue
            x0, y0, x1, y1 = json.loads(s["bbox"])
            try:
                g = np.asarray(Image.open(chemin).convert("L"))
            except OSError:
                continue
            if x1 > g.shape[1] + 5 or y1 > g.shape[0] + 5:
                continue
            g = g[max(0, y0):y1, max(0, x0):x1]
            B = L.detecter(g)
            if len(B) < 8:
                continue
            lig = ranger([tuple(map(float, b)) for b in B]); plat = [b for l in lig for b in l]
            lp = L.classer(g, plat).numpy(); debut = np.cumsum([0] + [len(l) for l in lig])
            tr = [l for _, l in sorted(T[cle].items()) if sum(k >= 0 for k in l) >= 4]
            if not tr:
                continue
            # affinité : probabilité du signe comparée au hasard, bornée
            aff = np.clip((lp + math.log(N)) / math.log(N), -.8, 1.)
            C, A = np.zeros((len(lig), len(tr))), {}
            for i in range(len(lig)):
                for j, q in enumerate(tr):
                    S = np.stack([aff[debut[i]:debut[i + 1], k] if k >= 0 else np.full(len(lig[i]), -.1) for k in q], 1)
                    v, p = aligner(S)
                    p = [(b, c) for b, c in p if q[c] >= 0]
                    A[i, j] = p, S; C[i, j] = max(0, v / max(len(q), len(lig[i])) + .05)
            _, pl = aligner(C, 0.)
            vus += 1; lignes_tot += len(tr)
            if vus % 50 == 0:
                print(f"{vus} faces, {len(out)} signes", flush=True)
            for i, j in pl:
                p, S = A[i, j]
                if len(p) < 4 or C[i, j] < .22:
                    continue
                lignes_ok += 1
                ok = {b: S[b, c] for b, c in p}
                for b, c in p:      # le signe et ses voisins doivent concorder
                    autour = [ok.get(b + d, -.8) for d in (-2, -1, 1, 2) if 0 <= b + d < len(lig[i])]
                    if ok[b] > -.35 and np.mean(sorted(autour)[-3:]) > .3:
                        z = lig[i][b]
                        out.append((t, L.classes[tr[j][c]], [round(z[0] + max(0, x0)), round(z[1] + max(0, y0)),
                                                              round(z[2] + max(0, x0)), round(z[3] + max(0, y0))], round(float(lp[debut[i] + b, tr[j][c]]), 2)))
    json.dump(out, open(f"{ICI}/donnees/pseudo.json", "w"))
    c = collections.Counter(x[1] for x in out)
    print(f"{vus} faces, {lignes_ok}/{lignes_tot} lignes alignées, {len(out)} signes, {len(c)} classes")


if __name__ == "__main__":
    main()
