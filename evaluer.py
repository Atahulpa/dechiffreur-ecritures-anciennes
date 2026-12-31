"""Mesure la chaîne complète sur des inscriptions synthétiques (image -> texte).

    .venv/bin/python evaluer.py --n 25
"""
import argparse

import numpy as np
from PIL import Image

from dechiffrer import Dechiffreur
from lexique import LEXIQUE
from rendu import encre, habiller
from signes import CODES, canoniser, glyphe, hauteur_cadrat

H = hauteur_cadrat()
PLAT = {c for c in CODES if glyphe(c).shape[0] < .55 * H}


def distance(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prec, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prec, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prec + (x != y))
    return d[-1]


def composer(codes, al):
    """Range les signes plats par cadrats empilés, comme le ferait un scribe."""
    out, i = [], 0
    while i < len(codes):
        if i + 1 < len(codes) and codes[i] in PLAT and codes[i + 1] in PLAT \
                and al.random() < .7:
            out.append(f"{codes[i]}:{codes[i + 1]}")
            i += 2
        else:
            out.append(codes[i])
            i += 1
    return "-".join(out)


def phrase(al, lexique=True):
    if not lexique:
        utiles = sorted({c for e in LEXIQUE for c in e[0]})
        codes = [str(al.choice(utiles)) for _ in range(10)]
        return composer(codes, al), codes, None
    mots = [LEXIQUE[al.integers(len(LEXIQUE))] for _ in range(4)]
    mdc, codes = [], []
    for m in mots:
        t = composer(list(m[0]), al)
        mdc.append(f"<-{t}->" if m[3] == "r" else t)
        codes += m[0]
    return "-".join(mdc), codes, [m[1] for m in mots]


CAS = {
    "papier propre": dict(style="papier", bruit=0),
    "papyrus usé": dict(style="papyrus", bruit=1),
    "pierre usée": dict(style="pierre", bruit=.8),
    "signes pleins, papyrus": dict(style="papyrus", bruit=1, plein=True),
    "clair sur fond sombre": dict(style="nuit", bruit=.5),
    "incliné de 2°": dict(style="papyrus", bruit=.7, angle=2),
    "lu de droite à gauche": dict(style="papyrus", bruit=.7, miroir=True),
    "petite image (H=45 px)": dict(style="papier", bruit=.2, H=45),
    "signes au hasard": dict(style="papyrus", bruit=.7, lexique=False),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--modele")
    ap.add_argument("--graine", type=int, default=7)
    ap.add_argument("--cas", nargs="*", default=list(CAS), choices=list(CAS))
    a = ap.parse_args()
    lecteur = Dechiffreur(a.modele)
    print(f"{'cas':26s} signes justes  avant lexique  mots justes  sens correct")
    for nom in a.cas:
        kw = dict(CAS[nom])
        lex, plein = kw.pop("lexique", True), kw.pop("plein", False)
        miroir, taille = kw.pop("miroir", False), kw.pop("H", 110)
        al = np.random.default_rng(a.graine)
        err = brut = tot = sens = err_m = tot_m = 0
        for _ in range(a.n):
            mdc, vrai, mots = phrase(al, lex)
            img = habiller(encre(mdc, H=taille, plein=plein)[0], alea=al, **kw)
            if miroir:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
            r = lecteur.lire(img)
            vrai = canoniser(vrai)
            err += distance(vrai, r.codes)
            brut += distance(vrai, canoniser([s.code for s in r.signes]))
            tot += len(vrai)
            if mots:
                err_m += distance(mots, [m.translit for m in r.mots])
                tot_m += len(mots)
            sens += r.droite_a_gauche == miroir
        print(f"{nom:26s} {1 - err / tot:12.1%} {1 - brut / tot:14.1%} "
              f"{f'{1 - err_m / tot_m:.1%}' if tot_m else '—':>12s} {sens:8d}/{a.n}",
              flush=True)


if __name__ == "__main__":
    main()
