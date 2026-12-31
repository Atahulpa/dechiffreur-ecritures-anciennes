"""Catalogue des signes : code Gardiner <-> Unicode <-> image, valeurs phonétiques."""
import functools
import os
import re
import unicodedata

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

ICI = os.path.dirname(os.path.abspath(__file__))
POLICE = os.path.join(ICI, "polices/NotoSansEgyptianHieroglyphs-Regular.ttf")
EM = 200  # taille de rastérisation


def _catalogue():
    cat = {}
    for cp in range(0x13000, 0x1342F):
        nom = unicodedata.name(chr(cp), "")
        m = re.fullmatch(r"EGYPTIAN HIEROGLYPH ([A-Z]+?)(\d+)([A-Z]?)", nom)
        if m:
            fam = "Aa" if m[1] == "AA" else m[1]
            cat[f"{fam}{int(m[2])}{m[3]}"] = chr(cp)
    return cat


UNICODE = _catalogue()          # "A1" -> caractère
CODES = list(UNICODE)           # indice de classe -> code
INDICE = {c: i for i, c in enumerate(CODES)}
REJET = len(CODES)              # classe supplémentaire : « ce n'est pas UN signe »


@functools.lru_cache(maxsize=None)
def _police():
    return ImageFont.truetype(POLICE, EM)


@functools.lru_cache(maxsize=None)
def glyphe(code):
    """Image du signe (encre = 1.0), rognée au plus juste, à l'échelle EM."""
    im = Image.new("L", (EM * 4, EM * 3), 0)
    ImageDraw.Draw(im).text((EM, EM), UNICODE[code], font=_police(), fill=255)
    a = np.asarray(im, dtype=np.float32) / 255
    ys, xs = np.nonzero(a > 0.2)
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


@functools.lru_cache(maxsize=None)
def silhouette(code):
    """Version pleine du signe (relief en creux, ombre chinoise)."""
    g = glyphe(code)
    return np.maximum(g, ndimage.binary_fill_holes(g > 0.4).astype(np.float32))


@functools.lru_cache(maxsize=None)
def hauteur_cadrat():
    """Hauteur d'un signe haut standard (le roseau M17) = 1 cadrat."""
    return glyphe("M17").shape[0]


# --- Valeurs phonétiques ----------------------------------------------------
UNILITERES = dict(
    G1="ꜣ", M17="ỉ", Z4="y", D36="ꜥ", G43="w", Z7="w", D58="b", Q3="p", I9="f",
    G17="m", Aa15="m", Aa13="m", N35="n", S3="n", D21="r", E23="l", O4="h",
    V28="ḥ", Aa1="ḫ", F32="ẖ", S29="s", O34="s", N37="š", N29="q", V31="k",
    W11="g", X1="t", V13="ṯ", D46="d", I10="ḏ")

PLURILITERES = dict(
    U1="mꜣ", U2="mꜣ", U6="mr", U7="mr", N36="mr", V30="nb", W24="nw", D28="kꜣ",
    G29="bꜣ", G40="pꜣ", G39="sꜣ", Y5="mn", F31="ms", O1="pr", D4="ỉr", G36="wr",
    V4="wꜣ", M8="šꜣ", M12="ḫꜣ", E34="wn", U28="ḏꜣ", T22="sn", G5="ḥr", D2="ḥr",
    N41="ḥm", U36="ḥm", V20="mḏ", W25="ỉn", M18="ỉy", D33="ẖn", M16="ḥꜣ",
    N28="ḫꜥ", F30="šd", N40="šm", V6="šs", V7="šn", U30="tꜣ", N16="tꜣ", G47="ṯꜣ",
    U33="tỉ", X8="dỉ", D37="dỉ", N26="ḏw", R11="ḏd", O29="ꜥꜣ", G35="ꜥq", F34="ỉb",
    K1="ỉn", F40="ꜣw", U23="ꜣb", V22="mḥ", W14="ḥs", W19="mỉ", T3="ḥḏ", M3="ḫt",
    T28="ẖr", M23="sw", G14="mwt", S34="ꜥnḫ", F35="nfr", R8="nṯr", R4="ḥtp",
    L1="ḫpr", P8="ḫrw", F12="wsr", S40="wꜣs", S38="ḥqꜣ", M26="šmꜥ", F21="sḏm",
    U21="stp", V29="wꜣḥ", M13="wꜣḏ", G25="ꜣḫ", F36="smꜣ", F39="ỉmꜣḫ", Aa11="mꜣꜥ",
    N14="sbꜣ", O28="ỉwn", F25="wḥm", T12="rwḏ", S42="sḫm", U22="mnḫ", P6="ꜥḥꜥ",
    S12="nbw", N11="ỉꜥḥ", M4="rnp", D45="ḏsr", D60="wꜥb", F4="ḥꜣt", Y3="sš")

DETERMINATIFS = dict(
    A1="homme", A2="parole, pensée", A40="dieu", B1="femme", A30="adoration",
    D54="mouvement", N5="soleil, temps", O49="ville", N25="pays étranger",
    Y1="abstraction", Z2="pluriel", Z1="idéogramme", G37="petit, mauvais",
    D40="force", N23="terrain", H8="déesse", G7="divinité", O24="pyramide",
    M2="plante", E13="chat", E1="bétail", N2="nuit", N1="ciel")

# Signes Unicode qui ne sont que des regroupements ou variantes d'autres signes.
EQUIVALENCES = {
    "M17A": ["M17", "M17"], "Z2A": ["Z2"], "Z2B": ["Z2"], "Z2C": ["Z2"],
    "Z2D": ["Z2"], "Z3": ["Z2"], "Z3A": ["Z2"], "Z3B": ["Z2"], "Aa13": ["Aa15"],
    "U7": ["U6"], "O29A": ["O29"], "U2": ["U1"], "N37A": ["N37"], "N38": ["N37"],
    "V31A": ["V31"], "N35A": ["N35", "N35", "N35"], "V30A": ["V30"],
    "N18": ["N16"], "N17": ["N16"], "Z15B": ["Z2"], "Z15": ["Z1"]}


def canoniser(codes):
    """Ramène une suite de codes à une écriture canonique comparable."""
    sortie = []
    for c in codes:
        sortie += EQUIVALENCES.get(c, [c])
    return sortie


def translitterer(codes):
    """Translittération approchée d'une suite hors lexique.

    Absorbe les compléments phonétiques (nfr + f + r se lit « nfr ») et laisse
    tomber les déterminatifs, qui ne se prononcent pas.
    """
    out, i = "", 0
    while i < len(codes):
        c = codes[i]
        if c in PLURILITERES:
            v = PLURILITERES[c]
            out += v
            i += 1
            for k in range(len(v) - 1, 0, -1):
                suite = "".join(UNILITERES.get(x, "?") for x in codes[i:i + k])
                if suite == v[-k:]:
                    i += k
                    break
        else:
            if c in UNILITERES:
                out += UNILITERES[c]
            elif c not in DETERMINATIFS:
                out += f"[{c}]"
            i += 1
    return out
