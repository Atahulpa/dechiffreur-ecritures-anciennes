"""Entraîne le classifieur de signes sur des images synthétiques dégradées à la volée.

    .venv/bin/python entrainer.py --minutes 5
"""
import argparse
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from lexique import LEXIQUE
from rendu import encre
from signes import CODES, INDICE, REJET, glyphe, hauteur_cadrat, silhouette

APPAREIL = "mps" if torch.backends.mps.is_available() else (
    "cuda" if torch.cuda.is_available() else "cpu")
COURANTS = sorted({INDICE[c] for e in LEXIQUE for c in e[0]})


def cadrer(a, n=96):
    """Centre une carte d'encre dans un carré n x n en gardant ses proportions."""
    k = 0.875 * n / max(a.shape)
    h, w = max(1, round(a.shape[0] * k)), max(1, round(a.shape[1] * k))
    im = Image.fromarray(np.uint8(np.clip(a, 0, 1) * 255)).resize((w, h), Image.LANCZOS)
    out = np.zeros((n, n), np.float32)
    y, x = (n - h) // 2, (n - w) // 2
    out[y:y + h, x:x + w] = np.asarray(im, np.float32) / 255
    return out


def groupes_rejet(n, graine):
    """Images contenant 2 à 4 signes : exemples de « ce n'est pas UN signe »."""
    al = np.random.default_rng(graine)
    imgs, tailles = [], []
    for _ in range(n):
        c = [CODES[al.choice(COURANTS) if al.random() < .6 else al.integers(len(CODES))]
             for _ in range(al.integers(2, 5))]
        mdc = c[0] + "".join(al.choice(["-", ":", "*"]) + x for x in c[1:])
        a, _ = encre(mdc, H=70, plein=al.random() < .3)
        ys, xs = np.nonzero(a > .2)
        a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        imgs.append(cadrer(a))
        tailles.append([a.shape[0] / 70, a.shape[1] / 70])
    return np.stack(imgs), np.array(tailles, np.float32)


def fragments_rejet():
    """Morceaux isolés des signes composés, sauf ceux qui ressemblent à un signe entier."""
    from scipy import ndimage
    flou = lambda a: ndimage.gaussian_filter(a, 3).ravel()
    norme = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-6)
    ref = norme(np.stack([flou(cadrer(silhouette(c))) for c in CODES]))
    H, imgs, tailles = hauteur_cadrat(), [], []
    for c in CODES:
        g = glyphe(c)
        etiq, n = ndimage.label(ndimage.binary_fill_holes(g > .3), np.ones((3, 3)))
        if n < 2:
            continue
        for i, z in enumerate(ndimage.find_objects(etiq), 1):
            m = etiq[z] == i
            if m.sum() < 60 or (ref @ norme(flou(cadrer(m.astype(np.float32))))).max() > .93:
                continue
            imgs.append(cadrer(g[z] * m))
            tailles.append([m.shape[0] / H, m.shape[1] / H])
    return np.stack(imgs), np.array(tailles, np.float32)


class Donnees:
    def __init__(self, n_rejet=3000, graine=0):
        H, self.n = hauteur_cadrat(), len(CODES)
        t = lambda a: torch.tensor(np.asarray(a), device=APPAREIL, dtype=torch.float32)
        self.trait = t([cadrer(glyphe(c)) for c in CODES])
        self.plein = t([cadrer(silhouette(c)) for c in CODES])
        self.taille = t([[glyphe(c).shape[0] / H, glyphe(c).shape[1] / H] for c in CODES])
        r, s = groupes_rejet(n_rejet, graine)
        fr, fs = fragments_rejet()
        k = max(1, n_rejet // (2 * len(fr)))
        self.rejet = t(np.concatenate([r] + [fr] * k))
        self.taille_rejet = t(np.concatenate([s] + [fs] * k))
        self.courants = torch.tensor(COURANTS, device=APPAREIL)

    def lot(self, n, p_rejet=0.08, p_courant=0.4, p_plein=0.3, reel=None, p_relief=0.):
        d, al = APPAREIL, lambda *s: torch.rand(*s, device=APPAREIL)
        y = torch.randint(self.n, (n,), device=d)
        c = self.courants[torch.randint(len(self.courants), (n,), device=d)]
        y = torch.where(al(n) < p_courant, c, y)
        x = torch.where((al(n) < p_plein)[:, None, None], self.plein[y], self.trait[y])
        s = self.taille[y]
        if p_relief:   # signe gravé : seules les ombres des bords se voient
            i = torch.where(al(n) < p_relief)[0]
            v = F.avg_pool2d(self.plein[y[i]][:, None], 3, 1, 1)
            ang, dist = al(len(i)) * 2 * math.pi, .04 + .07 * al(len(i))
            un = torch.eye(2, 3, device=d).repeat(len(i), 1, 1)
            un[:, 0, 2], un[:, 1, 2] = ang.cos() * dist, ang.sin() * dist
            dec = F.grid_sample(v, F.affine_grid(un, v.shape, align_corners=False), align_corners=False)
            ombre = (v - dec).clamp(0, 1) + al(len(i), 1, 1, 1) * .5 * (dec - v).clamp(0, 1)
            fin = al(len(i), 1, 1, 1) * .5 * self.trait[y[i]][:, None] + al(len(i), 1, 1, 1) * .25 * v
            x = x.index_copy(0, i, torch.maximum(ombre, fin)[:, 0].clamp(0, 1))
        rej, j = al(n) < p_rejet, torch.randint(len(self.rejet), (n,), device=d)
        x = torch.where(rej[:, None, None], self.rejet[j], x)[:, None]
        s = torch.where(rej[:, None], self.taille_rejet[j], s)
        y = torch.where(rej, torch.full_like(y, self.n), y)
        nr = len(reel[1]) if reel else 0
        if nr:   # vraies vignettes : elles subissent les mêmes déformations
            x = torch.cat([reel[0][:, None], x[nr:]])
            y = torch.cat([reel[1], y[nr:]])
        # géométrie : rotation, cisaillement, échelle, déformation élastique
        a = (al(n) - .5) * .3
        e = 1 + (al(n, 2) - .5) * .24
        m = torch.stack([torch.stack([a.cos() * e[:, 0], -a.sin() + (al(n) - .5) * .2], 1),
                         torch.stack([a.sin(), a.cos() * e[:, 1]], 1)], 1)
        m = torch.cat([m, (al(n, 2, 1) - .5) * .1], 2)
        g = F.affine_grid(m, (n, 1, 64, 64), align_corners=False)
        el = F.interpolate(torch.randn(n, 2, 5, 5, device=d), size=(64, 64),
                           mode="bilinear", align_corners=False)
        g = g + (el * .035 * al(n, 1, 1, 1)).permute(0, 2, 3, 1)
        x = F.grid_sample(x, g, align_corners=False)
        # épaisseur du trait, flou, basse résolution, usure, bruit
        k = al(n, 1, 1, 1)
        x = torch.where(k < .35, F.max_pool2d(x, 3, 1, 1), x)
        x = torch.where(al(n, 1, 1, 1) < .3, F.avg_pool2d(x, 3, 1, 1), x)
        bas = F.interpolate(F.interpolate(x, size=28, mode="area"), size=64, mode="bilinear")
        x = torch.where(al(n, 1, 1, 1) < .2, bas, x)
        us = F.interpolate(torch.randn(n, 1, 12, 12, device=d), size=64, mode="bilinear")
        x = x * (1.2 - .8 * al(n, 1, 1, 1) * us.clamp(min=0)).clamp(.1, 1)
        x = x * (.5 + .5 * al(n, 1, 1, 1)) + torch.randn_like(x) * .12 * al(n, 1, 1, 1)
        s = torch.log(s * (.5 + .65 * al(n, 1)) * (.93 + .14 * al(n, 2)))
        connue = (al(n, 1) > .2).float()  # taille relative parfois inconnue
        connue[:nr] = 0
        return x.clamp(0, 1), torch.cat([s * connue, connue], 1), y


class Bloc(nn.Module):
    def __init__(self, a, b, pas):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(a, b, 3, pas, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(),
            nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b))
        self.r = nn.Identity() if a == b and pas == 1 else nn.Sequential(
            nn.Conv2d(a, b, 1, pas, bias=False), nn.BatchNorm2d(b))

    def forward(self, x):
        return F.relu(self.f(x) + self.r(x))


class Reseau(nn.Module):
    """Petit ResNet ; la taille relative du signe est une entrée (pastille ≠ soleil)."""

    def __init__(self, n=len(CODES)):
        super().__init__()
        self.corps = nn.Sequential(
            nn.Conv2d(1, 24, 5, 2, 2, bias=False), nn.BatchNorm2d(24), nn.ReLU(),
            Bloc(24, 32, 1), Bloc(32, 64, 2), Bloc(64, 64, 1),
            Bloc(64, 128, 2), Bloc(128, 128, 1), Bloc(128, 256, 2))
        self.taille = nn.Sequential(nn.Linear(3, 32), nn.ReLU())
        self.tete = nn.Linear(256 * 4 + 32, n + 1)

    def forward(self, x, s):
        z = F.adaptive_avg_pool2d(self.corps(x), 2).flatten(1)
        return self.tete(torch.cat([z, self.taille(s)], 1))


@torch.no_grad()
def evaluer(net, don, lots=20, **kw):
    net.eval()
    t1 = t5 = n = 0
    for _ in range(lots):
        x, s, y = don.lot(512, **kw)
        p = net(x, s).topk(5, 1).indices
        t1 += (p[:, 0] == y).sum().item()
        t5 += (p == y[:, None]).any(1).sum().item()
        n += len(y)
    net.train()
    return t1 / n, t5 / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=5)
    ap.add_argument("--sortie", default="modeles/hieroglyphes.pt")
    a = ap.parse_args()
    torch.manual_seed(0)
    don, net = Donnees(), Reseau().to(APPAREIL)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=.02)
    debut, pas = time.time(), 0
    while (f := (time.time() - debut) / (60 * a.minutes)) < 1:
        for g in opt.param_groups:  # montée courte puis cosinus, calés sur le temps
            g["lr"] = 2e-3 * min(1, f / .04 + .05) * (.5 + .5 * math.cos(math.pi * f)) + 1e-6
        x, s, y = don.lot(256, p_relief=.3)
        perte = F.cross_entropy(net(x, s), y, label_smoothing=.05)
        opt.zero_grad()
        perte.backward()
        opt.step()
        pas += 1
        if pas % 10 == 0:  # sans synchronisation, le GPU prend du retard sur l'horloge
            perte.item()
        if pas % 300 == 0:
            print(f"{f:4.0%} pas {pas} perte {perte.item():.3f}", flush=True)
    torch.save(net.state_dict(), a.sortie)
    torch.manual_seed(12345)
    val = Donnees(n_rejet=800, graine=999)  # dégradations et groupes jamais vus
    for nom, kw in {
        "1071 signes, trait": dict(p_rejet=0, p_courant=0, p_plein=0),
        "1071 signes, silhouette": dict(p_rejet=0, p_courant=0, p_plein=1),
        "signes du lexique, trait": dict(p_rejet=0, p_courant=1, p_plein=0),
        "signes du lexique, silhouette": dict(p_rejet=0, p_courant=1, p_plein=1),
        "rejet (groupes et fragments)": dict(p_rejet=1)}.items():
        t1, t5 = evaluer(net, val, **kw)
        print(f"{nom:30s} top-1 {t1:.1%}  top-5 {t5:.1%}")


if __name__ == "__main__":
    main()
