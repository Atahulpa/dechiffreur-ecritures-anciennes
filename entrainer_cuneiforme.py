"""Entraîne détecteur et classifieur cunéiformes ; mesure sur des tablettes jamais vues."""
import argparse, collections, csv, glob, json, math, os, random, time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

from cuneiforme import *

D = "mps" if torch.backends.mps.is_available() else "cpu"


def corpus_mzl(exclues):
    """Suites de signes (n° MZL) des archives d'Assyrie, hors tablettes de test."""
    L = collections.defaultdict(list)
    for f in glob.glob(f"{CV}/transliterations/*.csv"):
        for l in csv.DictReader(open(f)):
            if l["tablet_CDLI"] not in exclues:
                L[f, l["segm_idx"], l["line_idx"]].append(int(l["mzl_label"]))
    return list(L.values())


def charger(part):
    out = {}
    for t, A in annotations(part).items():
        g = np.asarray(Image.open(photo(t)).convert("L"))
        if max(b[2] for _, _, b in A) <= g.shape[1] + 5 and max(b[3] for _, _, b in A) <= g.shape[0] + 5:
            out[t] = (g, [a for a in A if a[2][2] - a[2][0] > 4 and a[2][3] - a[2][1] > 4])
    return out


def relief(m, al):
    """Fausse photo d'argile : un signe imprimé en creux, éclairé de biais."""
    p = ndimage.gaussian_filter(m, al.uniform(.6, 2))
    a = al.uniform(-2.6, -.5)
    e = math.cos(a) * ndimage.sobel(p, 1) + math.sin(a) * ndimage.sobel(p, 0)
    e = e / (np.abs(e).max() + 1e-6) - al.uniform(0, .5) * p
    e += ndimage.gaussian_filter(al.normal(size=m.shape), 1.5) * al.uniform(.1, .6)
    return np.clip(e, -1, 1)


def synthese(classes, n, al):
    t, X, R, Y = table_mzl(), [], [], []
    href = np.median([glyphe(t[c][0]).shape[0] for c in classes])
    for i, c in enumerate(classes):
        g = glyphe(t[c][0])
        for j in range(n):
            q = np.pad(g, 6)
            e = relief(q, al) if j % 3 else .9 - 1.8 * q
            X.append(vignette(e, (4, 4, q.shape[1] - 4, q.shape[0] - 4)))
            R.append([math.log(g.shape[1] / href), math.log(g.shape[0] / href)]); Y.append(i)
    return X, R, Y


def reels(tab, classes):
    ind, X, R, Y = {c: i for i, c in enumerate(classes)}, [], [], []
    for g, A in tab.values():
        A = [a for a in A if a[1] in ind]
        h = np.median([b[3] - b[1] for _, _, b in A]); k = min(1, 72 / h)
        r = np.asarray(Image.fromarray(g).resize((round(g.shape[1] * k), round(g.shape[0] * k)), Image.BOX))
        im = Image.fromarray(np.uint8(127.5 + 127.5 * contraste(r, h * k)))
        for _, c, b in A:
            X.append(vignette(im, [v * k for v in b])); Y.append(ind[c])
            R.append([math.log((b[2] - b[0]) / h), math.log((b[3] - b[1]) / h)])
    return X, R, Y


def alignes(classes, exclues):
    """Signes placés par aligner_tablettes.py (transcriptions d'archives)."""
    f = f"{ICI}/donnees/pseudo.json"
    if not os.path.exists(f):
        return [], [], []
    G = collections.defaultdict(list)
    for t, c, b, _ in json.load(open(f)):
        if t not in exclues:
            G[t].append((0, c, b))
    X, R, Y = [], [], []
    for t, A in G.items():
        g = np.asarray(Image.open(f"{ICI}/donnees/cdli_plus/{t}.jpg").convert("L"))
        x, r, y = reels({t: (g, A)}, classes)
        X += x; R += r; Y += y
    return X, R, Y


def tens(X, R, Y):
    return (torch.tensor(np.stack(X), device=D)[:, None], torch.tensor(R, device=D, dtype=torch.float32),
            torch.tensor(Y, device=D))


def augmenter(x, r):
    n, al = len(x), lambda *s: torch.rand(*s, device=D)
    a, e = (al(n) - .5) * .3, 1 + (al(n, 2) - .5) * .4
    m = torch.stack([torch.stack([a.cos() * e[:, 0], -a.sin() + (al(n) - .5) * .25], 1),
                     torch.stack([a.sin(), a.cos() * e[:, 1]], 1)], 1)
    g = F.affine_grid(torch.cat([m, (al(n, 2, 1) - .5) * .22], 2), (n, 1, 64, 64), align_corners=False)
    el = F.interpolate(torch.randn(n, 2, 5, 5, device=D), size=(64, 64), mode="bilinear")
    x = F.grid_sample(x, g + (el * .04 * al(n, 1, 1, 1)).permute(0, 2, 3, 1), align_corners=False)
    x = torch.where(al(n, 1, 1, 1) < .3, F.avg_pool2d(x, 3, 1, 1), x)
    x = x * (.5 + al(n, 1, 1, 1)) + (al(n, 1, 1, 1) - .5) * .4 + torch.randn_like(x) * .2 * al(n, 1, 1, 1)
    trou = F.interpolate((al(n, 1, 6, 6) < .06).float(), size=64)   # éclats d'argile
    return x * (1 - trou), r + torch.randn_like(r) * .12


def cosinus(opt, lr, f):
    for g in opt.param_groups:
        g["lr"] = lr * min(1, f / .05 + .05) * (.5 + .5 * math.cos(math.pi * min(f, 1))) + 1e-6


def entrainer_classifieur(train, test, classes, minutes):
    al = np.random.default_rng(0)
    A, P = reels(train, classes), alignes(classes, set(test))
    print(len(P[2]), "signes alignés automatiquement", flush=True)
    Xr, Rr, Yr = tens(*(a + p for a, p in zip(A, P))); Xs, Rs, Ys = tens(*synthese(classes, 18, al))
    Xt, Rt, Yt = tens(*reels(test, classes))
    print(f"{len(classes)} classes, {len(Yr)} signes réels, {len(Yt)} de test", flush=True)
    poids = 1 / torch.bincount(Yr, minlength=len(classes))[Yr].float().sqrt()
    net = Classifieur(len(classes)).to(D)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=.05)
    t0, pas = time.time(), 0
    while (f := (time.time() - t0) / 60 / minutes) < 1:
        cosinus(opt, 2e-3, f)
        ns = round(256 * (.6 - .4 * f))      # d'abord la police, puis surtout l'argile
        i, j = torch.multinomial(poids, 256 - ns, True), torch.randint(len(Ys), (ns,), device=D)
        x, r = augmenter(torch.cat([Xr[i], Xs[j]]), torch.cat([Rr[i], Rs[j]]))
        perte = F.cross_entropy(net(x, r), torch.cat([Yr[i], Ys[j]]), label_smoothing=.1)
        opt.zero_grad(); perte.backward(); opt.step(); pas += 1
        if pas % 10 == 0: perte.item()
        if pas % 400 == 0: print(f"  classifieur {f:.0%} perte {perte.item():.2f}", flush=True)
    net.eval()
    with torch.no_grad():
        p = torch.cat([net(F.interpolate(Xt[i:i + 256], size=64, mode="bilinear"), Rt[i:i + 256]).topk(5, 1).indices
                       for i in range(0, len(Xt), 256)]) == Yt[:, None]
    print(f"classifieur, tablettes jamais vues : top-1 {p[:, 0].float().mean():.1%} top-5 {p.any(1).float().mean():.1%}", flush=True)
    return net


def entrainer_detecteur(train, minutes):
    P = []
    for g, A in train.values():
        h = np.median([a[2][3] - a[2][1] for a in A])
        for s in {a[0] for a in A}:
            B = np.array([a[2] for a in A if a[0] == s], np.float32)
            if len(B) >= 15:
                P.append((g, B, h))
    al, C = np.random.default_rng(0), 256
    yy, xx = np.mgrid[:C // 4, :C // 4].astype(np.float32)

    def exemple():
        g, B, h = P[al.integers(len(P))]
        k = HS / h * math.exp(al.uniform(-.35, .35)); c = C / k
        b = B[al.integers(len(B))]
        x0 = (b[0] + b[2]) / 2 - al.uniform(.15, .85) * c; y0 = (b[1] + b[3]) / 2 - al.uniform(.15, .85) * c
        v = Image.fromarray(g).crop([round(x0), round(y0), round(x0 + c), round(y0 + c)]).resize((C, C), Image.BILINEAR if k > 1 else Image.BOX)
        x = contraste(np.asarray(v), HS)
        heat, reg, m = np.zeros((C // 4,) * 2, np.float32), np.zeros((4, C // 4, C // 4), np.float32), np.zeros((C // 4,) * 2, np.float32)
        # hors de la zone annotée on ne sait pas : on ignore
        q = (np.array([B[:, 0].min(), B[:, 1].min(), B[:, 2].max(), B[:, 3].max()]) - [x0, y0, x0, y0]) * k / 4
        zone = ((xx >= q[0]) & (xx <= q[2]) & (yy >= q[1]) & (yy <= q[3])).astype(np.float32)
        for b in (B - [x0, y0, x0, y0]) * k:
            cx, cy, w, hh = (b[0] + b[2]) / 8, (b[1] + b[3]) / 8, b[2] - b[0], b[3] - b[1]
            if not (0 <= cx < C // 4 and 0 <= cy < C // 4): continue
            i, j = int(cx), int(cy)
            heat = np.maximum(heat, np.exp(-((xx - i) ** 2 / (2 * (w / 26) ** 2 + .3) + (yy - j) ** 2 / (2 * (hh / 26) ** 2 + .3))))
            for dj in (-1, 0, 1):
                for di in (-1, 0, 1):
                    if 0 <= i + di < C // 4 and 0 <= j + dj < C // 4:
                        reg[:, j + dj, i + di] = math.log(w / HS), math.log(hh / HS), cx - i - di - .5, cy - j - dj - .5
                        m[j + dj, i + di] = 1
        return [z.astype(np.float32) for z in (x, heat, reg, m, zone)]

    from concurrent.futures import ThreadPoolExecutor
    net = Detecteur().to(D); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=.02)
    t0, pas = time.time(), 0
    lot = lambda _: [np.stack(z) for z in zip(*[exemple() for _ in range(24)])]
    with ThreadPoolExecutor(3) as ex:
        file = collections.deque(ex.submit(lot, 0) for _ in range(6))
        while (f := (time.time() - t0) / 60 / minutes) < 1:
            cosinus(opt, 2e-3, f)
            x, heat, reg, m, zone = (torch.tensor(z, device=D) for z in file.popleft().result()); file.append(ex.submit(lot, 0))
            o = net((x * (.6 + .8 * torch.rand(len(x), 1, 1, device=D)) + torch.randn_like(x) * .08)[:, None])
            p = o[:, 0].sigmoid().clamp(1e-4, 1 - 1e-4); pos = (heat > .99).float()
            foc = -(pos * (1 - p) ** 2 * p.log() + (1 - pos) * zone * (1 - heat) ** 4 * p ** 2 * (1 - p).log()).sum() / pos.sum().clamp(min=1)
            perte = foc + ((o[:, 1:] - reg).abs() * m[:, None]).sum() / m.sum().clamp(min=1)
            opt.zero_grad(); perte.backward(); opt.step(); pas += 1
            if pas % 10 == 0: perte.item()
            if pas % 200 == 0: print(f"  détecteur {f:.0%} pas {pas} perte {perte.item():.2f}", flush=True)
    return net.eval()


def mesurer(test):
    """Chaîne complète sur les photos de test, sans aucune aide."""
    L = LecteurCuneiforme(D); tp = npred = nvrai = juste = juste_sc = 0; g1 = g2 = ng = 0
    for g, A in test.values():
        img = Image.fromarray(g)
        for s in {a[0] for a in A}:
            V = [a for a in A if a[0] == s and a[1] in L.classes]
            if len(V) < 15: continue
            H = np.array([a[2] for a in V]); x0, y0 = H[:, :2].min(0); x1, y1 = H[:, 2:].max(0)
            m = 15; cad = [int(max(0, x0 - m)), int(max(0, y0 - m)), int(x1 + m), int(y1 + m)]
            v = [(c, [b[0] - cad[0], b[1] - cad[1], b[2] - cad[0], b[3] - cad[1]]) for _, c, b in V]
            im = img.crop(cad)
            for ctx in (0, 1):   # boîtes données : apport du contexte
                R = {tuple(z["boite"]): z["mzl"] for l in L.lire(im, [b for _, b in v], bool(ctx)) for z in l}
                n = sum(R.get(tuple(b)) == c for c, b in v)
                if ctx: g2 += n
                else: g1 += n
            ng += len(v)
            P = [z for l in L.lire(im) for z in l]; pris = set()
            for z in P:
                k = max(range(len(v)), key=lambda i: iou(z["boite"], v[i][1]))
                if k not in pris and iou(z["boite"], v[k][1]) >= .5:
                    pris.add(k); tp += 1; juste += z["mzl"] == v[k][0]
            npred += len(P); nvrai += len(v)
    print(f"boîtes données     : {g1 / ng:.1%} sans contexte, {g2 / ng:.1%} avec")
    print(f"détection (IoU .5) : rappel {tp / nvrai:.1%}, précision {tp / npred:.1%}")
    print(f"photo brute        : {juste / nvrai:.1%} des signes trouvés ET bien lus", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classifieur", type=float, default=5, help="minutes (0 : garder l'existant)")
    ap.add_argument("--detecteur", type=float, default=5, help="minutes (0 : garder l'existant)")
    ap.add_argument("--mesure", action="store_true")
    a = ap.parse_args(); torch.manual_seed(0)
    test = charger("test")
    if a.mesure: return mesurer(test)
    train = charger("train"); print(len(train), "tablettes d'entraînement,", len(test), "de test", flush=True)
    suites = corpus_mzl(set(test)); freq = collections.Counter(c for s in suites for c in s)
    vus = {x[1] for _, A in train.values() for x in A}; t = table_mzl()
    from fontTools.ttLib import TTFont
    dispo = TTFont(POLICE).getBestCmap()
    classes = sorted(c for c in t if (c in vus or freq[c] >= 40) and all(ord(z) in dispo for z in t[c][0]))
    ind = {c: i for i, c in enumerate(classes)}; N = len(classes)
    B = np.zeros((N, N)); U = np.ones(N)
    for s in suites:
        for p, q in zip(s, s[1:]):
            if p in ind and q in ind: B[ind[p], ind[q]] += 1
        for q in s:
            if q in ind: U[ind[q]] += 1
    U /= U.sum(); n = B.sum(1, keepdims=True)
    big = np.log((B + 20 * U) / (n + 20)).astype(np.float32)
    cpu = lambda m: {k: v.cpu() for k, v in m.state_dict().items()}
    k = torch.load("modeles/cuneiforme.pt", weights_only=True) if os.path.exists("modeles/cuneiforme.pt") else {}
    if a.classifieur:
        k |= dict(classes=classes, table={c: list(t[c]) for c in classes}, bigramme=torch.tensor(big),
                  classifieur=cpu(entrainer_classifieur(train, test, classes, a.classifieur)))
        torch.save(k, "modeles/cuneiforme.pt")
    if a.detecteur:
        k["detecteur"] = cpu(entrainer_detecteur(train, a.detecteur))
        torch.save(k, "modeles/cuneiforme.pt")
    mesurer(test)


if __name__ == "__main__":
    main()
