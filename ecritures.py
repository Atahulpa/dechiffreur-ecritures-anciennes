"""Autres écritures anciennes : ougaritique, vieux-perse, linéaire B, phénicien.

Une seule police par écriture : ces lecteurs visent le texte imprimé ou dessiné.
    .venv/bin/python ecritures.py            # entraîne les quatre
"""
import argparse, math, os, time, unicodedata

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

ICI = os.path.dirname(os.path.abspath(__file__))
UGA = dict(zip("ALPA BETA GAMLA KHA DELTA HO WO ZETA HOTA TET YOD KAF SHIN LAMDA MEM DHAL NUN ZU SAMKA AIN PU SADE QOPA RASHA THANNA GHAIN TO I U SSU".split(),
               "ʾa b g ḫ d h w z ḥ ṭ y k š l m ḏ n ẓ s ʿ p ṣ q r ṯ ġ t ʾi ʾu s₂".split()))
PHE = dict(zip("ALF BET GAML DELT HE WAU ZAI HET TET YOD KAF LAMD MEM NUN SEMK AIN PE SADE QOF ROSH SHIN TAU".split(),
               "ʾ b g d h w z ḥ ṭ y k l m n s ʿ p ṣ q r š t".split()))
ECRITURES = {
    "ougaritique": dict(police="Ugaritic", plage=(0x10380, 0x1039F), rtl=False, joint="", mots={
        "mlk": "roi", "bʿl": "Baal", "ʾil": "El, dieu", "bn": "fils", "bt": "maison / fille", "ym": "mer, jour",
        "ʿnt": "Anat", "ʾum": "mère", "ʾab": "père", "ksp": "argent", "ḫrṣ": "or", "ʾarṣ": "terre", "mt": "Mot, la mort",
        "ʾugrt": "Ougarit", "spr": "scribe, document", "ʾalp": "bœuf", "yn": "vin", "mlkt": "reine", "ʾaṯrt": "Athirat"}),
    "vieux-perse": dict(police="OldPersian", plage=(0x103A0, 0x103D5), rtl=False, joint="-", mots={
        "xa-sha-a-ya-tha-i-ya": "roi", "da-a-ra-ya-va-u-sha": "Darius", "xa-sha-ya-a-ra-sha-a": "Xerxès",
        "ba-ga": "dieu", "a-u-ra-ma-za-da-a": "Ahura Mazda", "pa-a-ra-sa": "Perse", "va-za-ra-ka": "grand",
        "a-da-ma": "je, moi", "ka-u-ru-u-sha": "Cyrus", "pa-u-ca": "fils", "vi-i-sha-ta-a-sa-pa": "Hystaspès",
        "ha-xa-a-ma-na-i-sha-i-ya": "Achéménide", "da-ha-ya-a-u-sha": "pays", "ba-a-ba-i-ru-u-sha": "Babylone"}),
    "linéaire B": dict(police="LinearB", plage=(0x10000, 0x100FF), plus="𐄀𐄁", rtl=False, joint="-", mots={
        "ko-no-so": "Cnossos", "pu-ro": "Pylos", "a-mi-ni-so": "Amnisos", "pa-i-to": "Phaistos", "wa-na-ka": "roi (wanax)",
        "ti-ri-po": "trépied", "i-qo": "cheval", "do-e-ro": "serviteur", "do-e-ra": "servante", "ku-ru-so": "or",
        "ka-ko": "bronze", "di-we": "à Zeus", "po-se-da-o-ne": "à Poséidon", "a-ta-na-po-ti-ni-ja": "maîtresse Athéna",
        "i-je-re-ja": "prêtresse", "ka-ke-u": "forgeron", "to-so": "tant, total", "qa-si-re-u": "chef (basileus)"}),
    "phénicien": dict(police="Phoenician", plage=(0x10900, 0x1091F), rtl=True, joint="", mots={
        "mlk": "roi", "bʿl": "Baal, seigneur", "bn": "fils", "ʾl": "El, dieu", "bt": "maison / fille", "ʾdn": "seigneur",
        "ṣr": "Tyr", "ṣdn": "Sidon", "gbl": "Byblos", "ʿštrt": "Astarté", "ʾš": "homme / qui", "ʾrn": "sarcophage",
        "mlqrt": "Melqart", "ʾḥrm": "Ahirom", "lbnn": "Liban", "tnt": "Tanit", "ʾrṣ": "terre", "z": "ce, cette"}),
}


def valeur(car):
    n = unicodedata.name(car, "")
    if "DIVIDER" in n or "SEPARATOR" in n:
        return " "
    if "NUMBER" in n:
        return "[" + n.split("NUMBER ")[1].lower() + "]"
    d = n.split()[-1]
    if n.startswith("UGARITIC"):
        return UGA.get(d, d.lower())
    if n.startswith("PHOENICIAN"):
        return PHE.get(d, d.lower())
    if "SYLLABLE" in n or "SYMBOL" in n or "OLD PERSIAN SIGN" in n:
        v = n.split("SIGN ")[-1].lower() if "PERSIAN" in n else d.lower()
        return v if len(v) < 5 else "[" + v + "]"
    return "[" + n.split("IDEOGRAM ")[-1].lower() + "]"


def translitterer(texte, ecriture):
    """Texte Unicode -> [(mot translittéré, sens ou None)]"""
    e, mots, cour = ECRITURES[ecriture], [], []
    for c in texte + " ":
        v = valeur(c) if not c.isspace() else " "
        if v == " ":
            if cour:
                m = e["joint"].join(cour)
                mots.append((m, e["mots"].get(m)))
            cour = []
        else:
            cour.append(v)
    return mots


def signes(ecriture):
    from fontTools.ttLib import TTFont
    e = ECRITURES[ecriture]
    return [chr(c) for c in sorted(TTFont(chemin(ecriture)).getBestCmap()) if e["plage"][0] <= c <= e["plage"][1] or chr(c) in e.get("plus", "")]


def chemin(ecriture):
    return f"{ICI}/polices/NotoSans{ECRITURES[ecriture]['police']}-Regular.ttf"


def dessiner(texte, ecriture, em=110, marge=30, espace=6):
    """Carte d'encre d'une ligne de texte (sert aux tests et aux exemples)."""
    f, x, img = ImageFont.truetype(chemin(ecriture), em), marge, Image.new("L", (len(texte) * em * 3 + 99, em * 3))
    d = ImageDraw.Draw(img)
    for c in texte[::-1] if ECRITURES[ecriture]["rtl"] else texte:
        d.text((x, em // 2), c, font=f, fill=255)
        x += f.getlength(c) + espace
    a = np.asarray(img, np.float32) / 255
    ys, xs = np.nonzero(a > .2)
    return np.pad(a[ys.min():ys.max() + 1, xs.min():xs.max() + 1], marge)


def entrainer(ecriture, minutes):
    import torch
    import torch.nn.functional as F
    from entrainer import APPAREIL, Donnees, Reseau, cadrer
    al, S = np.random.default_rng(0), signes(ecriture)
    f = ImageFont.truetype(chemin(ecriture), 160)

    def raster(t):
        im = Image.new("L", (160 * 3 * len(t), 480)); d = ImageDraw.Draw(im); x = 60
        for c in t:
            d.text((x, 100), c, font=f, fill=255); x += f.getlength(c) + 9
        a = np.asarray(im, np.float32) / 255; ys, xs = np.nonzero(a > .2)
        return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    G = [raster(c) for c in S]
    H = float(np.percentile([g.shape[0] for g in G], 90))
    rej = [raster("".join(al.choice(S, al.integers(2, 4)))) for _ in range(900)]
    # morceaux de signes : à rejeter sauf s'ils ressemblent à un signe entier
    flou = lambda a: (lambda v: v / np.linalg.norm(v))(ndimage.gaussian_filter(cadrer(a), 3).ravel())
    ref = np.stack([flou(g) for g in G]); mor = []
    for g in G:
        lab, n = ndimage.label(g > .3, np.ones((3, 3)))
        for _ in range(4 if n > 1 else 0):
            m = np.isin(lab, al.choice(n, al.integers(1, n), replace=False) + 1)
            ys, xs = np.nonzero(m); q = (g * m)[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            if (ref @ flou(q)).max() < .93: mor.append(q)
    rej += mor * max(1, 600 // max(1, len(mor)))
    t = lambda a: torch.tensor(np.asarray(a, np.float32), device=APPAREIL)
    don = Donnees.__new__(Donnees); don.n = len(S)
    don.trait = don.plein = t([cadrer(g) for g in G]); don.taille = t([[g.shape[0] / H, g.shape[1] / H] for g in G])
    don.rejet = t([cadrer(g) for g in rej]); don.taille_rejet = t([[g.shape[0] / H, g.shape[1] / H] for g in rej])
    don.courants = torch.arange(len(S), device=APPAREIL)
    net = Reseau(len(S)).to(APPAREIL); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=.02)
    t0, pas = time.time(), 0
    while (k := (time.time() - t0) / 60 / minutes) < 1:
        for g in opt.param_groups: g["lr"] = 2e-3 * (.5 + .5 * math.cos(math.pi * k)) + 1e-6
        x, s, y = don.lot(256, p_rejet=.25)
        p = F.cross_entropy(net(x, s), y, label_smoothing=.05); opt.zero_grad(); p.backward(); opt.step(); pas += 1
        if pas % 10 == 0: p.item()
    net.eval()
    with torch.no_grad():
        x, s, y = don.lot(2000, p_rejet=0); acc = (net(x, s)[:, :-1].argmax(1) == y).float().mean().item()
    print(f"{ecriture:12s} {len(S)} signes, {pas} pas, synthétique {acc:.1%}", flush=True)
    return dict(signes="".join(S), poids={k: v.cpu() for k, v in net.state_dict().items()})


class LecteurEcriture:
    """Réutilise la segmentation des hiéroglyphes avec un autre réseau."""

    def __init__(self, ecriture):
        import torch
        import dechiffrer as D
        from entrainer import APPAREIL, Reseau, cadrer
        k = torch.load(f"{ICI}/modeles/ecritures.pt", map_location="cpu", weights_only=True)[ecriture]
        self.nom, self.S, self.D = ecriture, list(k["signes"]), D
        self.o = D.Dechiffreur.__new__(D.Dechiffreur)
        self.o.torch, self.o.appareil, self.o.cadrer = torch, APPAREIL, cadrer
        self.o.net = Reseau(len(self.S)).to(APPAREIL); self.o.net.load_state_dict(k["poids"]); self.o.net.eval()

    def lire(self, img):
        D = self.D
        H = D.hauteur_signes(D.extraire_encre(img)[1])
        if not H: return []
        k = min(D.HAUTEUR / H, 12000 / max(img.size), 6)
        im = img.convert("RGB").resize((round(img.width * k), round(img.height * k)), Image.LANCZOS)
        sig, _ = self.o._segmenter(*D.extraire_encre(im, D.HAUTEUR))
        rtl = ECRITURES[self.nom]["rtl"]
        sig.sort(key=lambda s: (s.ligne, -s.boite[2] if rtl else s.boite[0]))
        return [dict(signe=self.S[int(s.probas[:-1].argmax())], confiance=round(float(s.probas[:-1].max()), 3),
                     boite=[round(v / k) for v in s.boite], ligne=s.ligne,
                     autres=[self.S[i] for i in s.probas[:-1].argsort()[::-1][1:4]]) for s in sig]


if __name__ == "__main__":
    import torch
    ap = argparse.ArgumentParser(); ap.add_argument("--minutes", type=float, default=1.5); ap.add_argument("--seulement", choices=list(ECRITURES)); a = ap.parse_args()
    torch.manual_seed(0)
    f = f"{ICI}/modeles/ecritures.pt"
    k = torch.load(f, weights_only=True) if a.seulement else {}
    k |= {e: entrainer(e, a.minutes) for e in ([a.seulement] if a.seulement else ECRITURES)}
    torch.save(k, f)
