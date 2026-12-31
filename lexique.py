"""Petit lexique moyen-égyptien : (écriture MdC, translittération, français, type).

Types : n = nom/adjectif, v = verbe, p = particule/préposition, s = pronom suffixe,
d = divinité, r = roi ou reine, l = lieu, f = formule.
Une même entrée peut avoir plusieurs graphies, séparées par « | ».
"""
from signes import UNICODE, canoniser

_BRUT = """
M23-X1-R4-X8 | M23-X1-X8-R4 | M23-X1-R4-X1-Q3-X8 ; ḥtp-dỉ-nsw ; offrande que donne le roi ; f
X8-I9 | D37-I9 ; dỉ=f ; qu'il donne ; f
O3 ; prt-ḫrw ; une offrande invocatoire (pain et bière) ; f
S34-X1-R8-M17-G17 ; ꜥnḫt nṯr ỉm ; dont vit un dieu ; f
N35-D28-Z1-N35 | N35-D28-N35 ; n kꜣ n ; pour le ka de ; f
Aa11-P8 | Aa11-D36-P8 | U5-P8 ; mꜣꜥ-ḫrw ; juste de voix (défunt) ; f
S34-U28-S29 ; ꜥnḫ wḏꜣ snb ; vie, prospérité, santé ; f
S34-R11-S40 ; ꜥnḫ ḏd wꜣs ; vie, stabilité, pouvoir ; f
X8-S34 ; dỉ ꜥnḫ ; doué de vie ; f
S34-I10-X1-N16 ; ꜥnḫ ḏt ; vivant éternellement ; f
W19-N5 ; mỉ Rꜥ ; comme Rê ; f
I10-S43 ; ḏd mdw ; paroles à dire ; f
D2-Z1-V30 ; ḥr-nb ; tout le monde ; f
N5-Z1-V30 ; rꜥ nb ; chaque jour ; f
Q1-D4 | Q1-D4-A40 ; Wsỉr ; Osiris ; d
Q1-X1-H8 | Q1-X1-H8-B1 ; Ꜣst ; Isis ; d
N5-Z1 | N5 | D21-D36-N5 ; Rꜥ ; Rê, le soleil ; d
M17-Y5-N35 | M17-Y5-N35-A40 ; Ỉmn ; Amon ; d
M17-Y5-N35-N5 ; Ỉmn-Rꜥ ; Amon-Rê ; d
Q3-X1-V28 | Q3-X1-V28-A40 ; Ptḥ ; Ptah ; d
M17-N35-Q3-G43 | M17-N35-Q3-G43-E15 | M17-N35-Q3-G43-E16 ; Ỉnpw ; Anubis ; d
G5 ; Ḥr ; Horus ; d
O10 ; Ḥwt-Ḥr ; Hathor ; d
O9 ; Nbt-ḥwt ; Nephthys ; d
G26 ; Ḏḥwty ; Thot ; d
E20 ; Stẖ ; Seth ; d
S29-D58-V31-I3 | I4 ; Sbk ; Sobek ; d
Aa11-D36-X1-H6 | C10 ; Mꜣꜥt ; Maât, vérité, justice ; d
M17-X1-N35-N5 ; ỉtn ; Aton, disque solaire ; d
M23-X1-L2-X1 ; nsw-bỉty ; roi de Haute et Basse-Égypte ; n
M23-X1-N35 | M23-X1 ; nsw ; roi ; n
G39-N5 ; sꜣ Rꜥ ; fils de Rê ; n
V30-N16-N16 ; nb tꜣwy ; seigneur du Double Pays ; n
V30-N28 ; nb ḫꜥw ; seigneur des couronnes ; n
R8-F35 ; nṯr nfr ; dieu parfait ; n
R8-O29 ; nṯr ꜥꜣ ; dieu grand ; n
O1-O29 ; pr-ꜥꜣ ; pharaon ; n
U36-I9 | U36-Z1-I9 ; ḥm=f ; Sa Majesté ; n
S38 | S38-N29 ; ḥqꜣ ; souverain ; n
S38-R19 ; ḥqꜣ Wꜣst ; souverain de Thèbes ; n
S38-O28-M26 ; ḥqꜣ ỉwnw šmꜥ ; souverain de l'Héliopolis du Sud ; n
E1-D40 ; kꜣ nḫt ; taureau puissant ; n
R8-U36 ; ḥm-nṯr ; prêtre ; n
D60 ; wꜥb ; pur ; n
D60-X1 ; wꜥbt ; pure ; n
Y3-A1 ; sš ; scribe ; n
Y3-Y1 | Y3 ; sš ; écrit, écrire ; n
G17-D21-O1 ; ỉmy-r pr ; intendant ; n
G17-D21 ; ỉmy-r ; directeur ; n
F4-D36 ; ḥꜣty-ꜥ ; gouverneur ; n
D21-Q3-X1 ; ỉry-pꜥt ; prince héréditaire ; n
F39-Aa1-M17-M17 | F39-Aa1-G43 | F39 ; ỉmꜣḫy ; vénéré ; n
V30 ; nb ; seigneur / tout ; n
V30-X1 ; nbt ; maîtresse / toute ; n
V30-X1-O1 ; nbt pr ; maîtresse de maison ; n
R8 ; nṯr ; dieu ; n
R8-X1 ; nṯrt ; déesse ; n
R8-R8-R8 | R8-Z2 ; nṯrw ; dieux ; n
G39 | G39-Z1 | G39-A1 ; sꜣ ; fils ; n
G39-X1 | G39-X1-B1 ; sꜣt ; fille ; n
M17-X1-I9 | M17-X1-I9-A1 ; ỉt ; père ; n
G14-X1 | G14-X1-B1 ; mwt ; mère ; n
T22-N35 | T22-N35-A1 ; sn ; frère ; n
T22-N35-X1 | T22-N35-X1-B1 ; snt ; sœur ; n
N41-X1-B1 ; ḥmt ; épouse ; n
O34-A1-Z1 ; s ; homme ; n
O34-X1-B1 ; st ; femme ; n
D21-V13-A1-B1-Z2 ; rmṯ ; gens, humanité ; n
D21-N35 | D21-N35-A2 ; rn ; nom ; n
F34-Z1 | F34 ; ỉb ; cœur ; n
D28-Z1 | D28 ; kꜣ ; ka, force vitale ; n
D21-Z1 ; r ; bouche, parole ; n
D36-Z1 ; ꜥ ; bras ; n
D4-X1-Z1 ; ỉrt ; œil ; n
S34 | S34-N35-Aa1 ; ꜥnḫ ; vie, vivre ; n
R11 ; ḏd ; stabilité ; n
S40 ; wꜣs ; pouvoir ; n
G43-U28-G1-Y1 ; wḏꜣ ; prospère ; n
S29-N35-D58-Y1 ; snb ; santé ; n
F35 | F35-I9-D21 ; nfr ; beau, bon, parfait ; n
F35-I9-D21-X1 | F35-X1 ; nfrt ; belle, bonne ; n
O29 | O29-D36-Y1 ; ꜥꜣ ; grand ; n
G36-D21 ; wr ; grand, puissant ; n
F12-S29-D21 | F12 ; wsr ; fort, puissant ; n
M3-Aa1-X1-D40 | N35-M3-Aa1-X1-D40 ; nḫt ; victorieux ; n
M17-N29-D21-Y1 ; ỉqr ; excellent ; n
Y5-N35-Aa1-U22 | U22 ; mnḫ ; efficace ; n
D45 | D45-D21 ; ḏsr ; sacré ; n
T3 ; ḥḏ ; blanc, argent ; n
S12 ; nbw ; or ; n
Aa1-X1-Y1-Z2 | Aa1-X1 ; ḫt ; choses ; n
X1-X2 ; t ; pain ; n
W22 ; ḥnqt ; bière ; n
F1 ; kꜣ ; bœuf ; n
H1 ; ꜣpd ; volaille ; n
V6 ; šs ; albâtre ; n
S27 ; mnḫt ; étoffes ; n
M12 ; ḫꜣ ; mille ; n
R4-X1-Q3 | R4 ; ḥtp ; paix, offrande, être satisfait ; n
O1-Z1 | O1 ; pr ; maison ; n
R8-O6-X1 | R8-O6-X1-O1 ; ḥwt-nṯr ; temple ; n
U6-D21-O24 ; mr ; pyramide ; n
N35-N35-N35 ; mw ; eau ; n
M17-X1-D21-G43-N36 ; ỉtrw ; fleuve, Nil ; n
Q3-X1-N1 | N1 ; pt ; ciel ; n
N16 | N16-Z1 | N16-N23-Z1 ; tꜣ ; terre, pays ; n
S29-D58-N14 | N14 ; sbꜣ ; étoile ; n
M17-D36-V28-N11 ; ỉꜥḥ ; lune ; n
O4-D21-G43-N5 ; hrw ; jour ; n
W11-D21-V28-N2 ; grḥ ; nuit ; n
M4-X1 | M4-X1-Z1 ; rnpt ; année ; n
I10-X1-N16 | I10-X1 ; ḏt ; éternité ; n
N35-V28-N5-V28 | V28-N5-V28 ; nḥḥ ; éternité (cyclique) ; n
V28-D58-W3 ; ḥb ; fête ; n
W19-M17-G43-E13 ; mỉw ; chat ; n
I6-G17-X1-O49 ; Kmt ; Égypte ; l
R19-X1-O49 ; Wꜣst ; Thèbes ; l
U23-D58-N26-O49 | U23-N26-O49 ; Ꜣbḏw ; Abydos ; l
R11-R11-O49 | R11-R11-G43-O49 ; Ḏdw ; Bousiris ; l
O28-W24-O49 ; Ỉwnw ; Héliopolis ; l
D4 ; ỉr ; faire ; v
D4-N35 ; ỉr.n ; qu'a fait ; v
F31-S29 | F31-S29-B3 ; ms ; enfanter, mettre au monde ; v
F31-S29-N35 ; ms.n ; né de ; v
U6-M17-M17 | U6-D21-M17-M17 | N36-M17-M17 ; mry ; aimé de ; v
U6-D21 | U6-D21-A2 ; mr ; aimer ; v
I10-D46 ; ḏd ; dire ; v
F21-G17 ; sḏm ; entendre, écouter ; v
U1-D4-G1-G1 ; mꜣꜣ ; voir ; v
D21-Aa1-Y1 ; rḫ ; savoir, connaître ; v
O1-D21-D54 ; pr ; sortir ; v
M18-M17-D54 ; ỉỉ ; venir ; v
N40-G17-D54 ; šm ; aller ; v
W25-N35 ; ỉn ; apporter ; v
D21-X8 | D21-D37 | X8 | D37 ; rdỉ ; donner ; v
L1 | L1-D21 ; ḫpr ; devenir, advenir ; v
N28 | N28-D36 ; ḫꜥ ; apparaître en gloire ; v
E34-N35 ; wn ; être, exister ; v
N14-A30 ; dwꜣ ; adorer ; v
W14-S29 ; ḥs ; louer ; v
W14-S29-M17-M17 ; ḥsy ; loué ; v
U21 | U21-N35 ; stp.n ; choisi par ; v
N35 ; n ; pour, de ; p
G17 ; m ; dans, en ; p
D21 ; r ; vers ; p
D2-Z1 ; ḥr ; sur ; p
T28-D21 ; ẖr ; sous ; p
V28-N35-D36 ; ḥnꜥ ; avec ; p
W19 | W19-M17 ; mỉ ; comme ; p
M17-N35 ; ỉn ; par ; p
M17-G17 ; ỉm ; là ; p
M17-G43 ; ỉw ; (certes) ; p
D35 | D35-N35 ; n ; ne… pas ; p
Q3-G43 ; pw ; c'est ; p
Q3-N35 ; pn ; ce ; p
X1-N35 ; tn ; cette ; p
W24-V31 ; ỉnk ; je suis ; p
I9 ; =f ; son, il ; s
S29 | O34 ; =s ; sa, elle ; s
V31 ; =k ; ton, tu ; s
A1 ; =ỉ ; mon, je ; s
S29-N35-Z2 ; =sn ; leur ; s
Aa1-G43-I9-G43 ; Ḫwfw ; Khéops ; r
N5-N28-I9 ; Ḫꜥ=f-Rꜥ ; Khéphren ; r
N5-Y5-N35-D28-D28-D28 ; Mn-kꜣw-Rꜥ ; Mykérinos ; r
S29-F35-I9-D21-G43 ; Snfrw ; Snéfrou ; r
E34-N35-M17-S29 ; Wnỉs ; Ounas ; r
Q3-Q3-M17-M17 ; Ppy ; Pépi ; r
F12-S29-D21-X1-O34-N35 ; S-n-Wsrt ; Sésostris ; r
G26-F31-S29 ; Ḏḥwty-ms ; Thoutmôsis ; r
N5-Y5-L1 ; Mn-ḫpr-Rꜥ ; Menkhéperrê (Thoutmôsis III) ; r
M17-Y5-N35-R4-X1-Q3 | M17-Y5-N35-R4 ; Ỉmn-ḥtp ; Amenhotep ; r
N5-C10-V30 ; Nb-mꜣꜥt-Rꜥ ; Nebmaâtrê (Amenhotep III) ; r
M17-X1-N35-N5-G25-Aa1-N35 ; Ꜣḫ-n-ỉtn ; Akhenaton ; r
F35-X1-M18-X1-Z4 ; Nfrt-ỉỉ.tỉ ; Néfertiti ; r
M17-Y5-N35-X1-G43-X1-S34 ; Twt-ꜥnḫ-Ỉmn ; Toutânkhamon ; r
N5-L1-Z2-V30 ; Nb-ḫprw-Rꜥ ; Nebkhéperourê (Toutânkhamon) ; r
N5-F31-S29-S29 | N5-F31-S29-M23 ; Rꜥ-ms-sw ; Ramsès ; r
N5-F12-C10-N5-U21-N35 ; Wsr-mꜣꜥt-Rꜥ stp.n-Rꜥ ; Ousermaâtrê Setepenrê (Ramsès II) ; r
N29-E23-M17-V4-Q3-G1-D46-D21-G1-X1-H8 ; Qlỉwꜣpꜣdrꜣt ; Cléopâtre ; r
Q3-X1-V4-E23-Aa15-M17-M17-S29 ; Ptwꜣlmys ; Ptolémée ; r
"""


def _charger():
    entrees = []
    for ligne in _BRUT.strip().splitlines():
        graphies, trans, fr, typ = [x.strip() for x in ligne.split(" ; ")]
        for g in graphies.split("|"):
            codes = g.strip().split("-")
            inconnus = [c for c in codes if c not in UNICODE]
            if inconnus:
                raise ValueError(f"signes inconnus {inconnus} dans : {ligne}")
            entrees.append((tuple(canoniser(codes)), trans, fr, typ))
    return entrees


LEXIQUE = _charger()


def _ouvert():
    """Lexique OpenGlyph (anglais), fourni avec le corpus d'Ounas s'il est présent."""
    import math
    import os
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "donnees/unas_depot/LanguageModel/Lexicon.txt")
    if not os.path.exists(f):
        return []
    table = str.maketrans("AiaHxXSTDq", "ꜣỉꜥḥḫẖšṯḏq")
    out = []
    for l in open(f, encoding="utf8", errors="replace"):
        p = l.strip().split(";")
        if len(p) < 4 or not p[2]:
            continue
        codes = p[0].strip(",").split(",")
        if not all(c in UNICODE for c in codes):
            continue
        n = float(p[3] or 0)          # fréquence dans les textes JSesh
        cout = -3.5 + min(1.5, .3 * math.log1p(n)) - (1.5 if len(codes) == 1 else 0)
        out.append((tuple(canoniser(codes)), p[1].translate(table), p[2].strip(), "o", cout))
    return out


LEXIQUE_OUVERT = _ouvert()
