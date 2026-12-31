"""Cunéiforme sur photo de tablette : détection des signes, classification, lecture."""
import collections, csv, functools, json, math, os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

ICI = os.path.dirname(os.path.abspath(__file__))
CV = os.path.join(ICI, "donnees/compvis")
POLICE = os.path.join(ICI, "polices/NotoSansCuneiform-Regular.ttf")
HS = 32        # hauteur standard d'un signe pour le détecteur


# --- Tables ------------------------------------------------------------------------
@functools.lru_cache(None)
def table_mzl():
    """n° MZL (Borger) -> (caractères Unicode, nom du signe)."""
    freq = collections.Counter(open(f"{ICI}/donnees/akkadien/train.ak", encoding="utf8").read())
    t = {}
    for l in csv.DictReader(open(f"{CV}/cunei_mzl.csv", encoding="utf8")):
        s = "".join(chr(int(l[f"codepoint_{i}"][2:], 16)) for i in range(3)
                    if (l.get(f"codepoint_{i}") or "").startswith("U+"))
        if not s:
            continue
        n = int(l["MesZL"])
        # parmi les variantes, la forme la plus courante du corpus akkadien
        rang = min(freq[c] for c in s) if len(s) == 1 else 0
        if n not in t or rang > t[n][2]:
            t[n] = (s, l["Sign Name"], rang)
    return {n: v[:2] for n, v in t.items()}


def annotations(part):
    """tablette -> [(segment, mzl, boîte)]"""
    d = collections.defaultdict(list)
    for l in csv.DictReader(open(f"{CV}/annotations/bbox_annotations_{part}_full.csv")):
        if os.path.exists(photo(l["tablet_CDLI"])):
            d[l["tablet_CDLI"]].append((int(l["segm_idx"]), int(l["mzl_label"]), json.loads(l["bbox"])))
    return d


def photo(t):
    return f"{ICI}/donnees/cdli/{t}.jpg"


# --- Images --------------------------------------------------------------------------
def contraste(g, s):
    """Retire l'éclairage : contraste local centré réduit, borné à [-1, 1]."""
    g = g.astype(np.float32)
    m = ndimage.uniform_filter(g, int(6 * s) | 1)
    v = np.maximum(ndimage.uniform_filter((g - m) ** 2, int(6 * s) | 1), 0)
    return np.clip((g - m) / (np.sqrt(v) + 6) / 2.5, -1, 1)


def vignette(c, b, n=72, marge=.12):
    """Découpe une boîte dans l'image de contraste, proportions gardées."""
    x0, y0, x1, y1 = b
    m = marge * max(y1 - y0, 8)
    cote = max(x1 - x0, y1 - y0) + 2 * m
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    im = Image.fromarray(np.uint8(127.5 + 127.5 * c)) if isinstance(c, np.ndarray) else c
    k = n / cote
    v = im.crop([round(cx - cote / 2), round(cy - cote / 2), round(cx + cote / 2), round(cy + cote / 2)])
    a = np.array(v.resize((n, n), Image.BILINEAR), np.float32) / 127.5 - 1
    # hors de la boîte : neutre, pour ne pas lire le signe voisin
    dy, dx = int(max(0, n / 2 - ((y1 - y0) / 2 + m) * k)), int(max(0, n / 2 - ((x1 - x0) / 2 + m) * k))
    if dy: a[:dy] = a[n - dy:] = 0
    if dx: a[:, :dx] = a[:, n - dx:] = 0
    return a


@functools.lru_cache(None)
def glyphe(s, em=120):
    f = ImageFont.truetype(POLICE, em)
    x0, y0, x1, y1 = f.getbbox(s)
    im = Image.new("L", (x1 - x0 + 8, y1 - y0 + 8))
    ImageDraw.Draw(im).text((4 - x0, 4 - y0), s, font=f, fill=255)
    return np.asarray(im, np.float32) / 255


# --- Réseaux --------------------------------------------------------------------------
def cbr(a, b, pas=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, pas, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU())


class Classifieur(nn.Module):
    def __init__(self, n):
        super().__init__()
        from entrainer import Bloc
        self.corps = nn.Sequential(cbr(1, 24, 2), Bloc(24, 32, 1), Bloc(32, 64, 2), Bloc(64, 64, 1),
                                   Bloc(64, 128, 2), Bloc(128, 128, 1), Bloc(128, 256, 2))
        self.tete = nn.Sequential(nn.Dropout(.4), nn.Linear(256 * 4 + 2, n))

    def forward(self, x, r):
        return self.tete(torch.cat([F.adaptive_avg_pool2d(self.corps(x), 2).flatten(1), r], 1))


class Detecteur(nn.Module):
    """Carte des centres de signes (pas de 4 px) + taille des boîtes."""

    def __init__(self, k=24):
        super().__init__()
        self.a = nn.Sequential(cbr(1, k, 2), cbr(k, 2 * k, 2), cbr(2 * k, 2 * k))
        self.b = nn.Sequential(cbr(2 * k, 4 * k, 2), cbr(4 * k, 4 * k))
        self.c = nn.Sequential(cbr(4 * k, 6 * k, 2), cbr(6 * k, 6 * k), cbr(6 * k, 4 * k))
        self.d = cbr(4 * k, 2 * k)
        self.s = nn.Sequential(cbr(2 * k, 2 * k), nn.Conv2d(2 * k, 5, 1))
        nn.init.constant_(self.s[-1].bias, 0)
        self.s[-1].bias.data[0] = -3

    def forward(self, x):
        a = self.a(x); b = self.b(a)
        c = F.interpolate(self.c(b), size=b.shape[2:], mode="bilinear")
        return self.s(a + F.interpolate(self.d(b + c), size=a.shape[2:], mode="bilinear"))


def extraire(o, seuil=.3, maxi=1500):
    """Sortie du détecteur (5, h, w) -> [(x0, y0, x1, y1, score)], boîtes sans doublon."""
    p = o[0].sigmoid()
    pic = (p == F.max_pool2d(p[None], 3, 1, 1)[0]) & (p > seuil)
    ys, xs = pic.nonzero(as_tuple=True)
    q, o = p[ys, xs], o[:, ys, xs]
    w, h = (o[1].clamp(-3, 3).exp() * HS).numpy(), (o[2].clamp(-3, 3).exp() * HS).numpy()
    cx, cy = ((xs + .5 + o[3]) * 4).numpy(), ((ys + .5 + o[4]) * 4).numpy()
    B = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, q.numpy()], 1)
    B, gard = B[B[:, 4].argsort()[::-1]][:maxi], []
    for b in B:
        if all(iou(b, g) < .35 for g in gard):
            gard.append(b)
    return gard


def iou(a, b):
    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-6)


# --- Lecture ----------------------------------------------------------------------------
def ranger(boites):
    """Boîtes -> lignes de lecture (haut → bas, gauche → droite), même un peu inclinées."""
    lignes = []
    for b in sorted(boites, key=lambda b: b[0]):
        cy, h = (b[1] + b[3]) / 2, b[3] - b[1]
        best = None
        for l in lignes:
            d = l[-1]
            dy, dx = abs((d[1] + d[3]) / 2 - cy), b[0] - d[2]
            if dy < .45 * max(h, d[3] - d[1]) and -.6 * h < dx < 6 * h and (best is None or dy < best[0]):
                best = (dy, l)
        best[1].append(b) if best else lignes.append([b])
    return sorted(lignes, key=lambda l: np.mean([(b[1] + b[3]) / 2 for b in l]))


class LecteurCuneiforme:
    def __init__(self, appareil="cpu"):
        k = torch.load(f"{ICI}/modeles/cuneiforme.pt", map_location="cpu", weights_only=True)
        self.app, self.classes, self.big = appareil, k["classes"], k["bigramme"]
        self.cla = Classifieur(len(self.classes)); self.cla.load_state_dict(k["classifieur"])
        self.det = Detecteur(); self.det.load_state_dict(k["detecteur"])
        self.cla.eval().to(appareil); self.det.eval().to(appareil)
        self.t = {int(n): tuple(v) for n, v in k["table"].items()} if "table" in k else table_mzl()

    @torch.no_grad()
    def detecter(self, g, hauteur=None, seuil=.3):
        """Trouve les signes ; l'échelle est ajustée sur la taille des signes trouvés."""
        H, W = g.shape
        def passe(k, q):
            r = Image.fromarray(g).resize((max(32, round(W * k)), max(32, round(H * k))), Image.BOX if k < 1 else Image.BILINEAR)
            c = contraste(np.asarray(r), HS)
            c = np.pad(c, ((0, -c.shape[0] % 16), (0, -c.shape[1] % 16)))
            o = self.det(torch.tensor(c)[None, None].to(self.app))[0].cpu()
            return [np.r_[b[:4] / k, b[4]] for b in extraire(o, q)]
        if not hauteur:
            essais = []
            for h in {round(max(H, W) / d) for d in (12, 22, 40, 70)}:
                if h < 10:
                    continue
                B = passe(HS / h, .4)
                if B:   # cohérent si la taille prédite égale la taille supposée
                    m = np.median([b[3] - b[1] for b in B])
                    essais.append((sum(b[4] for b in B) * math.exp(-2 * abs(math.log(m / h))), m))
            if not essais:
                return []
            hauteur = max(essais)[1]
        return passe(min(HS / hauteur, 6000 / max(H, W)), seuil)

    @torch.no_grad()
    def classer(self, g, boites):
        """Log-probabilités (n, classes) pour chaque boîte."""
        h = np.median([b[3] - b[1] for b in boites])
        k = min(1, 72 / h)
        r = np.asarray(Image.fromarray(g).resize((round(g.shape[1] * k), round(g.shape[0] * k)), Image.BOX))
        im = Image.fromarray(np.uint8(127.5 + 127.5 * contraste(r, h * k)))
        X = torch.tensor(np.stack([vignette(im, [v * k for v in b[:4]]) for b in boites]))[:, None]
        R = torch.tensor([[math.log((b[2] - b[0]) / h), math.log((b[3] - b[1]) / h)] for b in boites], dtype=torch.float32)
        # même taille qu'à l'entraînement (64 px), moyenne de quelques recadrages
        somme = 0
        for e, dx, dy in ((1, 0, 0), (.9, 0, 0), (1.1, 0, 0), (1, .07, .04), (1, -.07, -.04)):
            m = torch.tensor([[e, 0, dx], [0, e, dy]], dtype=torch.float32)
            p = []
            for i in range(0, len(X), 256):
                x = X[i:i + 256]
                x = F.grid_sample(x, F.affine_grid(m.expand(len(x), 2, 3), (len(x), 1, 64, 64), align_corners=False),
                                  align_corners=False)
                p.append(self.cla(x.to(self.app), R[i:i + 256].to(self.app)).softmax(1).cpu())
            somme = somme + torch.cat(p)
        return (somme / 5 + 1e-7).log()

    def viterbi(self, lp, poids=.35):
        """Relit la ligne avec les enchaînements de signes attestés dans les archives."""
        s, dos = lp[0].clone(), []
        for e in lp[1:]:
            m, i = (s[:, None] + poids * self.big).max(0)
            dos.append(i); s = m + e
        c = [int(s.argmax())]
        for i in reversed(dos):
            c.append(int(i[c[-1]]))
        return c[::-1]

    def lire(self, img, boites=None, contexte=True):
        g = np.asarray(img.convert("L"))
        if boites is None:
            boites = self.detecter(g)
        if not len(boites):
            return []
        lignes = ranger([tuple(map(float, b)) for b in boites])
        plat = [b for l in lignes for b in l]
        lp, out, i = self.classer(g, plat), [], 0
        for l in lignes:
            e = lp[i:i + len(l)]; i += len(l)
            c = self.viterbi(e) if contexte else e.argmax(1).tolist()
            out.append([dict(boite=[round(v) for v in b[:4]], mzl=self.classes[k],
                             signe=self.t[self.classes[k]][0], nom=self.t[self.classes[k]][1],
                             confiance=round(float(q[k].exp()), 3),
                             autres=[self.t[self.classes[j]][0] for j in q.topk(5).indices.tolist() if j != k][:4])
                        for b, k, q in zip(l, c, e)])
        return out
