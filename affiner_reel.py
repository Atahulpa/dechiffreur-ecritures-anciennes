"""Affine le modèle synthétique avec de vrais reliefs (pyramide d'Ounas), mêlés au synthétique.

La planche 41 sert à choisir le modèle ; la planche 7 (test) n'est jamais apprise.
"""
import argparse, glob, math, os, time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from entrainer import APPAREIL, Donnees, Reseau, cadrer, evaluer
from signes import CODES, INDICE, REJET, canoniser

BASE = "donnees/unas_depot/Dataset"


def encre_reelle(g):
    """Vignette grise d'un relief -> carte d'encre rognée (creux sombres = encre)."""
    d = np.median(g) - g
    d = np.clip(d / (np.percentile(d, 97) + 1e-3), 0, 1)
    ys, xs = np.nonzero(d > .4)
    return d[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def charger(motif, planches):
    X, Y = [], []
    for f in sorted(glob.glob(f"{BASE}/{motif}.png")):
        nom = os.path.basename(f)[:-4]
        code = nom.split("_")[1]
        if nom[:2] in planches and code in INDICE:
            g = np.asarray(Image.open(f).convert("L"), np.float32)
            X.append(cadrer(encre_reelle(g)[:, ::-1]))   # Ounas se lit de droite à gauche
            Y.append(INDICE[code])
    return torch.tensor(np.stack(X), device=APPAREIL), torch.tensor(Y, device=APPAREIL)


CANON = torch.tensor([INDICE[canoniser([c])[0]] for c in CODES] + [REJET], device=APPAREIL)


@torch.no_grad()
def mesurer(net, X, Y):
    net.eval()
    x = F.interpolate(X[:, None], size=64, mode="area")
    p = CANON[net(x, torch.zeros(len(x), 3, device=APPAREIL))[:, :REJET].topk(5, 1).indices]
    net.train()
    ok = p == CANON[Y][:, None]
    return ok[:, 0].float().mean().item(), ok.any(1).float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=4)
    a = ap.parse_args()
    torch.manual_seed(1)
    X, Y = charger("train/*/*", {"03", "05", "09", "20", "21", "22", "23", "39"})
    V, T = charger("train/*/*", {"41"}), charger("test/*", {"07"})
    poids = 1 / torch.bincount(Y, minlength=REJET + 1)[Y].float().sqrt()
    don, net = Donnees(), Reseau().to(APPAREIL)
    net.load_state_dict(torch.load("modeles/hieroglyphes.pt", map_location=APPAREIL, weights_only=True))
    print("avant  planche 7 : top-1 %.1f%% top-5 %.1f%%" % tuple(100 * v for v in mesurer(net, *T)))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=.02)
    t0, pas, meilleur = time.time(), 0, (0, None)
    while (f := (time.time() - t0) / (60 * a.minutes)) < 1:
        for g in opt.param_groups:
            g["lr"] = 1e-3 * (.5 + .5 * math.cos(math.pi * f)) + 1e-6
        i = torch.multinomial(poids, 90, replacement=True)
        x, s, y = don.lot(256, reel=(X[i], Y[i]), p_relief=.5)
        perte = F.cross_entropy(net(x, s), y, label_smoothing=.05)
        opt.zero_grad(); perte.backward(); opt.step()
        pas += 1
        if pas % 10 == 0:
            perte.item()
        if pas % 150 == 0:
            v = mesurer(net, *V)
            print(f"{f:4.0%} pas {pas} perte {perte.item():.2f} planche 41 : {v[0]:.1%}", flush=True)
            if v[0] >= meilleur[0]:
                meilleur = (v[0], {k: w.detach().clone() for k, w in net.state_dict().items()})
    net.load_state_dict(meilleur[1])
    print("après  planche 7 : top-1 %.1f%% top-5 %.1f%%" % tuple(100 * v for v in mesurer(net, *T)))
    print("synthétique      : top-1 %.1f%%" % (100 * evaluer(net, don, lots=6, p_rejet=0)[0]))
    torch.save(net.state_dict(), "modeles/hieroglyphes_reel.pt")


if __name__ == "__main__":
    main()
