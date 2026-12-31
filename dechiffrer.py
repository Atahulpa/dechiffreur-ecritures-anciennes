"""Déchiffre une image de hiéroglyphes : signes -> translittération -> français.

    .venv/bin/python dechiffrer.py photo.png --annoter sortie.png
    .venv/bin/python dechiffrer.py --mdc "V30-X1:O1"      # sans image
"""
import argparse
import math
import os
import re
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from lexique import LEXIQUE, LEXIQUE_OUVERT
from signes import (CODES, DETERMINATIFS, EQUIVALENCES, INDICE, REJET, UNICODE,
                    canoniser, translitterer)

COUT_SIGNE = 0.4     # pénalité par signe : évite de trop découper
HAUTEUR = 110        # hauteur de travail des signes, en pixels
MAX_FUSION = 4       # un signe compte au plus 4 morceaux voisins


# --- 1. Extraction de l'encre -------------------------------------------------
def _flou(a, s):
    """Flou gaussien large, calculé sur une image réduite (bien plus rapide)."""
    q = int(s // 5)
    if q < 2:
        return ndimage.gaussian_filter(a, s)
    h, w = a.shape
    petit = Image.fromarray(a.astype(np.float32)).resize(
        (max(1, round(w / q)), max(1, round(h / q))), Image.BOX)
    petit = ndimage.gaussian_filter(np.asarray(petit), s / q)
    return np.asarray(Image.fromarray(petit).resize((w, h), Image.BILINEAR))


def extraire_encre(img, H=None):
    """Image quelconque -> (encre douce [0,1], masque binaire). Gère clair/sombre.

    H : hauteur des signes si elle est connue, pour suivre le fond de plus près.
    """
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img)
    g = np.asarray(img.convert("L"), np.float32)
    d = g - np.median(g)
    if np.percentile(np.abs(d), 99.9) < 12:   # image unie : rien d'écrit
        return np.zeros_like(g), np.zeros(g.shape, bool)
    ecart = np.percentile(np.abs(d), 99.5)
    hors = np.abs(d) < .35 * ecart           # pixels de fond probables
    for s in (max(8, min(g.shape) / 6), .16 * H if H else None):
        if s is None:
            break
        poids = hors.astype(np.float32)
        large = _flou(g * hors, 4 * s) / (_flou(poids, 4 * s) + 1e-3)
        fond = (_flou(g * hors, s) + .02 * large) / (_flou(poids, s) + .02)
        d = g - fond
        hors = np.abs(d) < .3 * np.percentile(np.abs(d), 99)
    signe = -1 if np.mean(d ** 3) < 0 else 1  # l'encre est la minorité contrastée
    e = ndimage.gaussian_filter(d * signe, .7)
    bruit = 1.4826 * np.median(np.abs(e - np.median(e)))
    if np.percentile(e, 99.9) < 5 * bruit:
        return np.zeros_like(e), np.zeros(e.shape, bool)   # du grain, pas des traits
    fort = np.percentile(e, 99)
    haut, bas = max(4 * bruit, .45 * fort), max(2.7 * bruit, .25 * fort)
    etiq, n = ndimage.label(e > bas, np.ones((3, 3)))
    garde = np.zeros(n + 1, bool)
    garde[np.unique(etiq[e > haut])] = True   # hystérésis : trait faible relié à un fort
    garde[0] = False
    masque = garde[etiq]
    niveau = np.percentile(e[masque], 70) if masque.any() else 1
    return np.clip(e / niveau, 0, 1) * ndimage.binary_dilation(masque), masque


# --- 2. Segmentation guidée par le classifieur ---------------------------------
@dataclass
class Signe:
    boite: tuple                  # x0, y0, x1, y1
    probas: np.ndarray            # sur les 1071 signes + rejet
    cartouche: int = -1
    ligne: int = 0
    lu: str = ""                  # code retenu après le décodage

    @property
    def code(self):
        return CODES[int(self.probas[:REJET].argmax())]


class Ligne:
    def __init__(self, encre, etiq, boites, H, cartouche):
        self.encre, self.etiq, self.boites, self.H = encre, etiq, boites, H
        self.cartouche = cartouche    # morceau -> n° de cartouche (-1 : dehors)
        self.cand, self.memo = {}, {}

    def boite(self, ids):
        b = np.array([self.boites[i] for i in ids])
        return b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()

    def couper(self, ids, axe):
        """Regroupe les morceaux dont les projections se recouvrent sur un axe."""
        ids = sorted(ids, key=lambda i: self.boites[i][axe])
        blocs, fin = [], -1e9
        for i in ids:
            a, b = self.boites[i][axe], self.boites[i][axe + 2]
            if a >= fin - .03 * self.H:
                blocs.append([])
            blocs[-1].append(i)
            fin = max(fin, b)
        return [tuple(sorted(b)) for b in blocs]

    def enfants(self, ids):
        for axe in (1, 0):
            blocs = self.couper(ids, axe)
            if len(blocs) > 1:
                return blocs
        if 1 < len(ids) <= 8:     # imbriqués sans ligne de coupe : ordre horizontal
            return [(i,) for i in sorted(ids, key=lambda i: self.boites[i][0])]
        return []

    def possible(self, ids):
        if len({self.cartouche[i] for i in ids}) > 1:
            return False
        x0, y0, x1, y1 = self.boite(ids)
        return x1 - x0 <= 2.7 * self.H and y1 - y0 <= 1.4 * self.H

    def explorer(self, blocs):
        """Liste tous les découpages plausibles, à classer en un seul lot."""
        for i in range(len(blocs)):
            for j in range(i + 1, min(len(blocs), i + MAX_FUSION) + 1):
                ids = tuple(sorted(sum(blocs[i:j], ())))
                if self.possible(ids):
                    self.cand.setdefault(ids, None)
            if len(blocs[i]) > 1:
                self.explorer(self.enfants(blocs[i]))

    def imagette(self, ids):
        x0, y0, x1, y1 = self.boite(ids)
        m = np.isin(self.etiq[y0:y1, x0:x1], ids)
        return self.encre[y0:y1, x0:x1] * ndimage.binary_dilation(m, iterations=2)

    def resoudre(self, blocs):
        """Meilleur découpage d'une suite de blocs (programmation dynamique)."""
        cle = tuple(blocs)
        if cle in self.memo:
            return self.memo[cle]
        best = [(0.0, [])] + [(-1e9, [])] * len(blocs)
        for j in range(1, len(blocs) + 1):
            for i in range(max(0, j - MAX_FUSION), j):
                ids, options = tuple(sorted(sum(blocs[i:j], ()))), []
                p = self.cand.get(ids)
                if p is not None:
                    q = np.sort(p[:-1])[::-1]
                    options.append((math.log(q[:3].sum() + 1e-6)
                                    + .3 * math.log(q[0] + 1e-6) - COUT_SIGNE,
                                    [Signe(self.boite(ids), p)]))
                if j == i + 1 and len(blocs[i]) > 1:
                    options.append(self.resoudre(self.enfants(blocs[i])))
                for s, sig in options:
                    if best[i][0] + s > best[j][0]:
                        best[j] = (best[i][0] + s, best[i][1] + sig)
        self.memo[cle] = best[-1]
        return best[-1]


def trouver_cartouches(masque):
    """Repère et efface les cadres allongés qui entourent plusieurs signes."""
    etiq, n = ndimage.label(masque, np.ones((3, 3)))
    boites, masque = [], masque.copy()
    objets = ndimage.find_objects(etiq)
    for i, z in enumerate(objets, 1):
        h, w = z[0].stop - z[0].start, z[1].stop - z[1].start
        if h < 20 or w < 1.1 * h:
            continue
        propre = etiq[z] == i
        interieur = ndimage.binary_fill_holes(propre) & ~propre
        if interieur.sum() < .6 * h * w:
            continue
        dedans = [k for k in np.unique(etiq[z][interieur]) if k and k != i
                  and objets[k - 1][0].stop - objets[k - 1][0].start > .25 * h]
        if len(dedans) >= 2:
            masque[z] &= ~propre
            boites.append((z[1].start, z[0].start, z[1].stop, z[0].stop))
    return masque, sorted(boites)


def _hauteur(hs, ls):
    """Hauteur de cadrat ; un texte réduit à des signes plats se juge à la largeur."""
    H = float(np.percentile(hs, 90))
    l = float(np.median(ls))
    return l / 1.2 if l > 2.5 * H else H


def hauteur_signes(masque):
    """Hauteur typique d'un signe haut, en pixels (cartouches exclus)."""
    sans, cart = trouver_cartouches(masque)
    hs, ls = [], []
    for y0, y1 in bandes(sans, cart):
        etiq, n = ndimage.label(sans[y0:y1].any(0))
        for (z,) in ndimage.find_objects(etiq):
            ys = np.flatnonzero(sans[y0:y1, z].any(1))
            hs.append(ys[-1] - ys[0] + 1)
            ls.append(z.stop - z.start)
    return _hauteur(hs, ls) if hs else 0.0


def bandes(masque, cartouches):
    """Découpe la page en lignes horizontales."""
    prof = masque.any(1)
    for _, y0, _, y1 in cartouches:
        prof[y0:y1] = True
    etiq, n = ndimage.label(prof)
    b = [[z[0].start, z[0].stop] for z in ndimage.find_objects(etiq)]
    if not b:
        return []
    H = max(y1 - y0 for y0, y1 in b)
    lignes = [b[0]]
    for y0, y1 in b[1:]:          # une bande trop basse appartient à sa voisine
        prec = lignes[-1]
        if min(prec[1] - prec[0], y1 - y0) < .55 * H and y1 - prec[0] < 1.35 * H:
            prec[1] = y1
        else:
            lignes.append([y0, y1])
    return [tuple(l) for l in lignes if l[1] - l[0] > .15 * H]


# --- 3. Décodage : classifieur + lexique (Viterbi) ------------------------------
@dataclass
class Mot:
    codes: list
    translit: str
    francais: str
    type: str
    cartouche: int = -1


def _canoniques():
    m = np.arange(len(CODES))
    for c, eq in EQUIVALENCES.items():
        if len(eq) == 1:
            m[INDICE[c]] = INDICE[eq[0]]
    return m


_CANON = _canoniques()
# Lexique rangé en arbre de préfixes : on ne suit que les signes plausibles.
_ARBRE = {}


def _ajouter(codes, tr, fr, typ, cout):
    n = _ARBRE
    for c in codes:
        n = n.setdefault(INDICE[c], {})
    if "mot" not in n or n["mot"][-1] < cout:
        n["mot"] = (tr, fr, typ, cout)


for _e in LEXIQUE:
    _ajouter(*_e, 0.0)
for _e in LEXIQUE_OUVERT:
    _ajouter(*_e)


def _mots_depuis(L, cart, i):
    """Mots du lexique compatibles avec les signes vus à partir de la position i."""
    pile = [(_ARBRE, i, 0.0, ())]
    while pile:
        n, j, sc, ids = pile.pop()
        if "mot" in n and ids:
            yield j, sc, ids, n["mot"]
        if j < len(cart) and cart[j] == cart[i]:
            for k in np.flatnonzero(L[j] > -7):
                if k in n:
                    pile.append((n[k], j + 1, sc + L[j, k], ids + (int(k),)))


_DETERM = np.array([INDICE[c] for c in DETERMINATIFS])


def etendre(signes):
    """Signes segmentés -> positions canoniques [(probas, cartouche, signe source)]."""
    pos = []
    for s in signes:
        eq = EQUIVALENCES.get(s.code, [s.code])
        if len(eq) > 1:
            for c in eq:
                p = np.zeros(len(CODES))
                p[INDICE[c]] = s.probas.max()
                pos.append((p, s.cartouche, s))
        else:
            p = np.bincount(_CANON, weights=s.probas[:REJET], minlength=len(CODES))
            pos.append((p, s.cartouche, s))
    return pos


def decoder(pos):
    """Suite de mots la plus probable. Le lexique corrige les signes ambigus."""
    n = len(pos)
    if not n:
        return 0.0, []
    L = np.log(np.stack([p for p, _, _ in pos]) + 1e-6)
    cart = [c for _, c, _ in pos]
    best = [(0.0, None, None)] + [(-1e9, None, None)] * n
    arrivee = [[] for _ in range(n + 1)]
    for i in range(n):
        for j, sc, ids, mot in _mots_depuis(L, cart, i):
            arrivee[j].append((i, sc, ids, mot))
    for j in range(1, n + 1):
        top = int(L[j - 1].argmax())
        opts = [(best[j - 1][0] + L[j - 1, top] - 5, j - 1,
                 Mot([CODES[top]], "", "", "?", cart[j - 1]))]
        k = _DETERM[L[j - 1, _DETERM].argmax()]
        if j > 1 and cart[j - 1] == cart[j - 2]:    # déterminatif muet en fin de mot
            opts.append((best[j - 1][0] + L[j - 1, k] - 2.5, j - 1,
                         Mot([CODES[k]], "", "", "det", cart[j - 1])))
        for i, sc, ids, (tr, fr, typ, bonus) in arrivee[j]:
            cout = bonus - 1.5
            if typ == "r":
                cout += 1.5 if cart[j - 1] >= 0 else -1.5
            elif typ == "s":
                cout -= .7
            opts.append((best[i][0] + sc + cout, i,
                         Mot([CODES[c] for c in ids], tr, fr, typ, cart[j - 1])))
        best[j] = max(opts, key=lambda o: o[0])
    mots, j = [], n
    while j:
        _, i, mot = best[j]
        for (_, _, s), c in zip(pos[i:j], mot.codes):
            s.lu = s.lu or c
        mots.insert(0, mot)
        j = i
    return best[n][0], _regrouper(mots)


def _regrouper(mots):
    """Rattache les déterminatifs et fusionne les signes inconnus consécutifs."""
    out = []
    for m in mots:
        if m.type == "det" and out:
            out[-1].codes += m.codes
        elif m.type == "?" and out and out[-1].type == "?" \
                and out[-1].cartouche == m.cartouche:
            out[-1].codes += m.codes
        else:
            out.append(m)
    for m in out:
        if m.type in ("?", "det"):
            m.type, m.translit = "?", translitterer(m.codes) or "—"
            m.francais = "(hors lexique)"
    return out


# --- 4. Assemblage ----------------------------------------------------------------
@dataclass
class Lecture:
    signes: list = field(default_factory=list)
    mots: list = field(default_factory=list)
    droite_a_gauche: bool = False
    score: float = -1e9
    largeur: int = 0

    @property
    def codes(self):
        return [c for m in self.mots for c in m.codes]

    def _joindre(self, champ, sep):
        out, dans = [], -1
        for m in self.mots:
            t = getattr(m, champ)
            if m.cartouche != dans:
                if dans >= 0:
                    out[-1] += "⟩"
                if m.cartouche >= 0:
                    t = "⟨" + t
                dans = m.cartouche
            out.append(t)
        return sep.join(out) + ("⟩" if dans >= 0 else "")

    @property
    def translitteration(self):
        return self._joindre("translit", " ").replace(" =", "=")

    @property
    def traduction(self):
        return self._joindre("francais", " · ")


def modele_par_defaut():
    """Le modèle affiné sur de vrais reliefs s'il existe, sinon le synthétique."""
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "modeles")
    r = os.path.join(d, "hieroglyphes_reel.pt")
    return r if os.path.exists(r) else os.path.join(d, "hieroglyphes.pt")


class Dechiffreur:
    def __init__(self, modele=None):
        import torch
        from entrainer import APPAREIL, Reseau, cadrer
        modele = modele or modele_par_defaut()
        self.torch, self.appareil, self.cadrer = torch, APPAREIL, cadrer
        self.net = Reseau().to(APPAREIL)
        self.net.load_state_dict(torch.load(modele, map_location=APPAREIL,
                                            weights_only=True))
        self.net.eval()

    def classer(self, imagettes, H):
        t, out = self.torch, []
        for k in range(0, len(imagettes), 256):
            lot = imagettes[k:k + 256]
            x = t.tensor(np.stack([self.cadrer(a, 64) for a in lot]))[:, None]
            s = t.tensor([[math.log(a.shape[0] / H), math.log(a.shape[1] / H), 1.] if H else [0.] * 3
                          for a in lot], dtype=t.float32)
            with t.no_grad():
                p = self.net(x.to(self.appareil), s.to(self.appareil)).softmax(1)
            out.append(p.cpu().numpy())
        return np.concatenate(out)

    def _segmenter(self, encre, masque):
        """Découpe l'image en signes, de gauche à droite."""
        signes, score = [], 0.0
        sans, cartouches = trouver_cartouches(masque)
        for nl, (y0, y1) in enumerate(bandes(sans, cartouches)):
            etiq, n = ndimage.label(ndimage.binary_fill_holes(
                ndimage.binary_closing(np.pad(sans[y0:y1], 3), iterations=2)[3:-3, 3:-3]
                | sans[y0:y1]), np.ones((3, 3)))
            boites = {i: (z[1].start, z[0].start, z[1].stop, z[0].stop)
                      for i, z in enumerate(ndimage.find_objects(etiq), 1)}
            Hb = max((b[3] - b[1] for b in boites.values()), default=0)
            aires = np.bincount(etiq.ravel(), minlength=n + 1)
            boites = {i: b for i, b in boites.items() if aires[i] > .0012 * Hb ** 2
                      and max(b[2] - b[0], b[3] - b[1]) > .04 * Hb}
            if not boites:
                continue
            # une tache est nettement plus pâle que l'écriture qui l'entoure
            m = sans[y0:y1]
            force = {i: encre[y0:y1][m & (etiq == i)].mean() for i in boites}
            seuil = .62 * np.median(list(force.values()))
            boites = {i: b for i, b in boites.items() if force[i] > seuil}
            ou = {i: next((k for k, c in enumerate(cartouches)
                           if c[0] < (b[0] + b[2]) / 2 < c[2]
                           and c[1] < y0 + (b[1] + b[3]) / 2 < c[3]), -1)
                  for i, b in boites.items()}
            L = Ligne(encre[y0:y1], etiq, boites, 1.0, ou)
            blocs = L.couper(tuple(boites), 0)
            bs = [L.boite(b) for b in blocs]
            L.H = _hauteur([b[3] - b[1] for b in bs], [b[2] - b[0] for b in bs])
            blocs = L.couper(tuple(boites), 0)
            L.explorer(blocs)
            cles = list(L.cand)
            if not cles:
                continue
            for c, p in zip(cles, self.classer([L.imagette(c) for c in cles], L.H)):
                L.cand[c] = p
            sc, sig = L.resoudre(blocs)
            score += sc
            sig = [s for s in sig if s.probas[:-1].max() > .35 or
                   (s.boite[2] - s.boite[0]) * (s.boite[3] - s.boite[1]) > .02 * L.H ** 2]
            for s in sig:
                x0, b0, x1, b1 = s.boite
                s.boite, s.ligne = (x0, b0 + y0, x1, b1 + y0), nl
                cx, cy = (x0 + x1) / 2, (s.boite[1] + s.boite[3]) / 2
                s.cartouche = next((k for k, c in enumerate(cartouches)
                                    if c[0] < cx < c[2] and c[1] < cy < c[3]), -1)
            signes += sig
        return signes, score

    def _sens(self, encre, masque):
        signes, score = self._segmenter(encre, masque)
        sc, mots = decoder(etendre(signes))
        return Lecture(signes, mots, False, score + sc, encre.shape[1])

    def lire_boites(self, img, boites, sens="auto"):
        """Lit des signes encadrés à la main (photos de reliefs difficiles)."""
        from affiner_reel import encre_reelle
        from cuneiforme import ranger
        g = np.asarray(img.convert("L"), np.float32)
        lignes = ranger([tuple(map(float, b)) for b in boites])
        essais = []
        for miroir in [m for m in (False, True) if sens in ("auto", "dg" if m else "gd")]:
            for clair in (False, True):
                E, B = [], [(b, k) for k, l in enumerate(lignes) for b in (l[::-1] if miroir else l)]
                for (x0, y0, x1, y1), _ in B:
                    v = g[max(0, int(y0)):int(y1) + 1, max(0, int(x0)):int(x1) + 1]
                    e = encre_reelle(255 - v if clair else v)
                    E.append(e[:, ::-1] if miroir else e)
                P = self.classer(E, None)
                sig = [Signe(tuple(round(v) for v in b), p, -1, k) for (b, k), p in zip(B, P)]
                sc, mots = decoder(etendre(sig))
                conf = float(np.log(P[:, :-1].max(1) + 1e-6).sum())
                essais.append(Lecture(sig, mots, miroir, conf + .3 * sc, g.shape[1]))
        return max(essais, key=lambda r: r.score)

    def lire(self, img, sens="auto"):
        """sens : « gd » (gauche à droite), « dg », ou « auto » (le plus probable)."""
        if isinstance(img, (str, os.PathLike)):
            img = Image.open(img)
        if max(img.size) > 3500:
            k = 3500 / max(img.size)
            img = img.resize((round(img.width * k), round(img.height * k)))
            return self._remettre(self.lire(img, sens), 1 / k)
        # Ramène les signes à une hauteur standard, puis réextrait l'encre.
        H = hauteur_signes(extraire_encre(img)[1])
        k = min(HAUTEUR / H, 12000 / max(img.size), 6) if H else 1
        if not .8 < k < 1.25:
            img = img.convert("RGB").resize(
                (round(img.width * k), round(img.height * k)), Image.LANCZOS)
            H *= k
        else:
            k = 1
        encre, masque = extraire_encre(img, H)
        lectures = []
        if sens in ("auto", "gd"):
            lectures.append(self._sens(encre, masque))
        if sens in ("auto", "dg"):
            r = self._sens(encre[:, ::-1], masque[:, ::-1])
            r.droite_a_gauche, W = True, encre.shape[1]
            for s in r.signes:
                x0, y0, x1, y1 = s.boite
                s.boite = (W - x1, y0, W - x0, y1)
            lectures.append(r)
        return self._remettre(max(lectures, key=lambda r: r.score), 1 / k)

    @staticmethod
    def _remettre(lecture, k):
        for s in lecture.signes:
            s.boite = tuple(round(v * k) for v in s.boite)
        return lecture


def lire_mdc(texte):
    """Déchiffre directement une suite de codes Gardiner."""
    pos, cart, k = [], -1, -1
    for j in re.findall(r"<|>|[A-Za-z]+\d+[A-Z]?", texte):
        if j == "<":
            k += 1
            cart = k
        elif j == ">":
            cart = -1
        else:
            for c in canoniser([j]):
                if c not in INDICE:
                    raise SystemExit(f"Signe inconnu : {c}")
                p = np.zeros(len(CODES) + 1)
                p[INDICE[c]] = 1
                pos.append(Signe((0, 0, 0, 0), p, cart))
    sc, mots = decoder(etendre(pos))
    return Lecture(pos, mots, score=sc)


def annoter(img, lecture, chemin):
    """Dessine les boîtes et codes reconnus sur l'image."""
    im = img.convert("RGB")
    d = ImageDraw.Draw(im)
    t = max(11, min(22, im.height // 14))
    police = ImageFont.load_default(t)
    for s in lecture.signes:
        sur = s.probas.max() > .6
        coul = (0, 110, 90) if sur else (200, 60, 20)
        d.rectangle(s.boite, outline=coul, width=2)
        d.text((s.boite[0] + 1, max(0, s.boite[1] - t - 2)), s.lu or s.code,
               fill=coul, font=police)
    im.save(chemin)


def afficher(r):
    print("Sens         :", "droite → gauche" if r.droite_a_gauche else "gauche → droite")
    print("Signes       :", " ".join(UNICODE[c] for c in r.codes))
    print("Gardiner     :", "-".join(r.codes))
    print("Translitt.   :", r.translitteration)
    print("Mot à mot    :", r.traduction)
    douteux = [f"{s.lu or s.code} ({s.probas.max():.0%})" for s in r.signes
               if s.probas.max() < .6]
    if douteux:
        print("À vérifier   :", ", ".join(douteux))


def main():
    ap = argparse.ArgumentParser(description="Déchiffreur de hiéroglyphes")
    ap.add_argument("image", nargs="?")
    ap.add_argument("--mdc", help="codes Gardiner au lieu d'une image")
    ap.add_argument("--sens", choices=["auto", "gd", "dg"], default="auto")
    ap.add_argument("--annoter", metavar="PNG", help="enregistre l'image annotée")
    ap.add_argument("--modele")
    a = ap.parse_args()
    if a.mdc:
        return afficher(lire_mdc(a.mdc))
    if not a.image:
        ap.error("donne une image ou --mdc")
    img = Image.open(a.image)
    r = Dechiffreur(a.modele).lire(img, a.sens)
    if not r.signes:
        raise SystemExit("Aucun signe détecté dans cette image.")
    afficher(r)
    if a.annoter:
        annoter(img, r, a.annoter)
        print("Annotée      :", a.annoter)


if __name__ == "__main__":
    main()
