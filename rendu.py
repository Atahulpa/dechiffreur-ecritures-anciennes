"""Dessine une inscription à partir du Manuel de Codage (MdC).

« - » signe suivant, « : » superposition, « * » juxtaposition dans un cadrat,
« < … > » cartouche. Exemple : "S34-I10:X1:N16-<-Q3:X1-V28->"
"""
import re

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from signes import glyphe, hauteur_cadrat, silhouette


def _redim(a, h, w):
    im = Image.fromarray(np.uint8(np.clip(a, 0, 1) * 255))
    im = im.resize((max(2, round(w)), max(2, round(h))), Image.LANCZOS)
    return np.asarray(im, dtype=np.float32) / 255


def groupe(texte, H, plein=False):
    """Un cadrat : renvoie [(code, x, y, w, h)], largeur, hauteur."""
    rangs = []
    for rang in texte.split(":"):
        r = []
        for code in rang.split("*"):
            g = silhouette(code) if plein else glyphe(code)
            e = min(H / hauteur_cadrat(), H * 1.0 / g.shape[0])
            r.append([code, g.shape[1] * e, g.shape[0] * e])
        rangs.append(r)
    esp = 0.09 * H
    hs = [max(s[2] for s in r) for r in rangs]
    dispo = H - esp * (len(rangs) - 1)
    k = min(1.0, dispo / sum(hs))
    ws = [sum(s[1] * k for s in r) + esp * (len(r) - 1) for r in rangs]
    L, boites = max(ws), []
    y = (H - sum(h * k for h in hs) - esp * (len(rangs) - 1)) / 2
    if len(rangs) == 1:
        y = (H - hs[0] * k) / 2
    for r, h, w in zip(rangs, hs, ws):
        x = (L - w) / 2
        for code, sw, sh in r:
            boites.append((code, x, y + (h - sh) * k / 2, sw * k, sh * k))
            x += sw * k + esp
        y += h * k + esp
    return boites, L


def encre(mdc, H=110, plein=False, marge=0.35):
    """Carte d'encre [0,1] de l'inscription + liste des codes dans l'ordre."""
    jetons = [j for j in re.split(r"-|\s+", mdc) if j]
    pos, codes, cartouches, x, debut = [], [], [], marge * H, None
    m = marge * H
    for j in jetons:
        if j == "<":
            debut = x
            x += 0.28 * H
        elif j == ">":
            cartouches.append((debut, x + 0.10 * H))
            x += 0.45 * H
        else:
            boites, L = groupe(j, H, plein)
            for code, bx, by, bw, bh in boites:
                pos.append((code, x + bx, m + by, bw, bh))
                codes.append(code)
            x += L + 0.14 * H
    img = np.zeros((round(H + 2 * m), round(x + m)), np.float32)
    for code, bx, by, bw, bh in pos:
        g = _redim(silhouette(code) if plein else glyphe(code), bh, bw)
        yy, xx = round(by), round(bx)
        zone = img[yy:yy + g.shape[0], xx:xx + g.shape[1]]
        np.maximum(zone, g[:zone.shape[0], :zone.shape[1]], out=zone)
    if cartouches:
        im = Image.fromarray(np.uint8(img * 255))
        d = ImageDraw.Draw(im)
        e = max(2, round(0.035 * H))
        for a, b in cartouches:
            y0, y1 = m - 0.17 * H, m + 1.17 * H
            d.rounded_rectangle([a, y0, b, y1], radius=0.4 * H, outline=255, width=e)
            d.rectangle([b - e / 2, y0 + 0.1 * H, b + e, y1 - 0.1 * H], fill=255)
        img = np.asarray(im, dtype=np.float32) / 255
    return img, codes


def habiller(ink, style="papyrus", bruit=1.0, angle=0.0, alea=None):
    """Transforme la carte d'encre en image « réaliste » (papyrus, pierre, papier)."""
    alea = alea or np.random.default_rng(0)
    if angle:
        ink = np.clip(ndimage.rotate(ink, angle, reshape=True, order=1), 0, 1)
    fond, trait = {"papyrus": ((222, 196, 148), (58, 36, 24)),
                   "pierre": ((186, 172, 150), (104, 90, 74)),
                   "papier": ((255, 255, 255), (0, 0, 0)),
                   "nuit": ((28, 34, 60), (226, 190, 96))}[style]
    h, w = ink.shape
    grain = ndimage.gaussian_filter(alea.normal(size=(h, w)), 1.0) * 22 * bruit
    tache = ndimage.gaussian_filter(alea.normal(size=(h, w)), 25)
    tache *= 16 * bruit / (tache.std() + 1e-6) if bruit else 0
    if bruit:  # usure : l'encre s'efface par endroits
        usure = ndimage.gaussian_filter(alea.normal(size=(h, w)), 2.0)
        usure /= usure.std()
        ink = ink * np.clip(1.6 - 0.35 * bruit * np.maximum(usure, 0), 0.25, 1)
    rgb = np.stack([f + (t - f) * ink + grain + tache for f, t in zip(fond, trait)], -1)
    return Image.fromarray(np.uint8(np.clip(rgb, 0, 255)))
