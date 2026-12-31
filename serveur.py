"""Interface web locale :  .venv/bin/python serveur.py  puis http://localhost:8765"""
import base64, io, json, os, re, sys, threading, traceback
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image, ImageOps

import dechiffrer as D
import ecritures as E
from signes import INDICE, UNICODE

ICI = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.environ.get("PORT", 8765))
CODE = {c: k for k, c in UNICODE.items()}
SUR = .35                          # confiance minimale d'un signe cunéiforme pour traduire
VERROU = threading.Lock()          # un seul calcul à la fois sur les modèles
EXEMPLES = [("offrande.png", "hiéroglyphes", "Formule d'offrande"),
            ("toutankhamon.png", "hiéroglyphes", "Titres de Toutânkhamon"),
            ("cleopatre_droite_a_gauche.png", "hiéroglyphes", "Cléopâtre, de droite à gauche"),
            ("tablette.jpg", "akkadien", "Vraie tablette (CDLI)"),
            ("ougaritique.png", "ougaritique", "Roi d'Ougarit"),
            ("vieux-perse.png", "vieux-perse", "Darius, roi"),
            ("lineaire-b.png", "linéaire B", "Cnossos, le roi"),
            ("phenicien.png", "phénicien", "Roi de Sidon")]


class Refus(Exception):
    """Erreur à montrer telle quelle à la personne."""


@lru_cache(None)
def hiero():
    return D.Dechiffreur()


@lru_cache(None)
def cunei():
    if not os.path.exists(f"{ICI}/modeles/cuneiforme.pt"):
        raise Refus("La lecture de photos de tablettes demande un modèle à préparer une fois : "
                    "python preparer.py. En attendant, colle du texte cunéiforme.")
    from cuneiforme import LecteurCuneiforme
    return LecteurCuneiforme("cpu")


@lru_cache(None)
def akk():
    from akkadien import Akkadien
    return Akkadien("cpu")


autre = lru_cache(None)(E.LecteurEcriture)


def rendre_hiero(r):
    lignes = {}
    for s in r.signes:
        c = s.lu or s.code
        ordre = [D.CODES[i] for i in s.probas[:D.REJET].argsort()[::-1][:6]]
        lignes.setdefault(s.ligne, []).append(dict(
            signe=UNICODE[c], code=c, confiance=round(float(s.probas[:D.REJET].max()), 3),
            boite=list(s.boite), autres=[dict(signe=UNICODE[o], code=o) for o in ordre if o != c][:5]))
    return dict(lignes=list(lignes.values()), sens="dg" if r.droite_a_gauche else "gd",
                translitteration=r.translitteration, traduction=r.traduction,
                mots=[dict(signes="".join(UNICODE[c] for c in m.codes), lu=m.translit, sens=m.francais,
                           cartouche=m.cartouche >= 0) for m in r.mots])


def rendre_akkadien(lignes):
    """lignes : listes de caractères cunéiformes."""
    blocs, tr, en, mots, pr = [""], [], [], [], []
    for l in lignes:                       # passages d'environ 60 signes au plus
        t = "".join(l)
        if blocs[-1] and len(blocs[-1]) + len(t) > 60:
            blocs.append("")
        blocs[-1] += t
    for b in [b for b in blocs if b][:25]:
        r = akk().lire(b)
        tr.append(r["translitteration"]); en.append(r["traduction"])
        mots += [dict(signes=u, lu=l, sens="") for u, l in r["unites"]]
        if r["proche"]:
            pr.append(r["proche"])
    return dict(translitteration="\n".join(tr), traduction="\n".join(en), mots=mots, proches=pr)


def rendre_autre(lignes, ecr):
    mots = [m for l in lignes for m in E.translitterer("".join(l), ecr)]
    return dict(translitteration=" ".join(m for m, _ in mots),
                traduction=" · ".join(s or "?" for _, s in mots),
                mots=[dict(signes="", lu=m, sens=s or "(hors lexique)") for m, s in mots])


def image(d):
    try:
        im = Image.open(io.BytesIO(base64.b64decode(d["image"].split(",")[-1])))
        if im.width * im.height > 60e6:
            raise Refus("Image trop grande : 60 mégapixels au maximum.")
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)
        return im.convert("RGB")
    except Refus:
        raise
    except Exception:
        raise Refus("Ce fichier n'est pas une image lisible. Essaie un PNG ou un JPEG.")


def lire(d):
    ecr, im = d.get("ecriture"), image(d)
    boites = [[float(v) for v in b] for b in d.get("boites") or []][:600]
    boites = [b for b in boites if len(b) == 4 and b[2] - b[0] > 4 and b[3] - b[1] > 4]
    if ecr == "hiéroglyphes":
        sens = d.get("sens") if d.get("sens") in ("gd", "dg") else "auto"
        r = hiero().lire_boites(im, boites, sens) if boites else hiero().lire(im, sens)
        out = rendre_hiero(r)
    elif ecr == "akkadien":
        L = cunei().lire(im, boites or None)
        out = dict(lignes=[[dict(signe=s["signe"], code=s["nom"], confiance=s["confiance"], boite=s["boite"],
                                 autres=[dict(signe=a, code="") for a in s["autres"]]) for s in l] for l in L], sens="gd")
        if L:
            # un signe trop douteux devient une lacune plutôt qu'une invention
            out |= rendre_akkadien([[s["signe"] if s["confiance"] >= SUR else "…" for s in l] for l in L])
            n, d = sum(map(len, L)), sum(s["confiance"] < SUR for l in L for s in l)
            if d:
                out["note"] = (f"{d} signes sur {n} sont trop incertains : ils sont remplacés par « … » dans la "
                               "traduction. Clique sur un signe pour le corriger.")
    elif ecr in E.ECRITURES:
        S = autre(ecr).lire(im)
        n = sorted({s["ligne"] for s in S})
        out = dict(lignes=[[dict(signe=s["signe"], code=E.valeur(s["signe"]), confiance=s["confiance"], boite=s["boite"],
                                 autres=[dict(signe=a, code=E.valeur(a)) for a in s["autres"]])
                            for s in S if s["ligne"] == k] for k in n], sens="dg" if E.ECRITURES[ecr]["rtl"] else "gd")
        if S:
            out |= rendre_autre([[s["signe"] for s in l] for l in out["lignes"]], ecr)
    else:
        raise Refus("Écriture inconnue.")
    if not any(out["lignes"]):
        raise Refus("Aucun signe trouvé. Recadre l'image sur le texte, ou encadre les signes à la main.")
    return out


def texte(d):
    """Traduit du texte tapé, ou relit après la correction d'un signe."""
    ecr, t = d.get("ecriture"), str(d.get("texte", ""))[:4000]
    if ecr == "hiéroglyphes":
        t = "".join(f" {CODE[c]} " if c in CODE else c for c in t)
        codes = re.findall(r"[A-Za-z]+\d+[A-Z]?", t)
        if not codes:
            raise Refus("Écris des hiéroglyphes ou des codes Gardiner, par exemple : V30-X1-O1")
        if faux := [c for c in codes if c not in INDICE]:
            raise Refus("Codes inconnus : " + ", ".join(faux[:5]))
        out = rendre_hiero(D.lire_mdc(t)); out["lignes"] = []
        return out
    if ecr == "akkadien":
        from akkadien import nettoyer
        L = [nettoyer(l) for l in t.splitlines()]
        if not "".join(L).strip("…"):
            raise Refus("Colle des signes cunéiformes, par exemple : 𒀭𒀸𒋩 𒈗")
        return rendre_akkadien(L) | dict(lignes=[])
    if ecr in E.ECRITURES:
        a, b = E.ECRITURES[ecr]["plage"]
        if not any(a <= ord(c) <= b for c in t):
            raise Refus("Colle des signes de cette écriture.")
        return rendre_autre(t.splitlines(), ecr) | dict(lignes=[])
    raise Refus("Écriture inconnue.")


class H(BaseHTTPRequestHandler):
    def env(self, code, corps, typ="application/json; charset=utf-8"):
        if not isinstance(corps, bytes):
            corps = json.dumps(corps, ensure_ascii=False).encode()
        self.send_response(code)
        for k, v in (("Content-Type", typ), ("Content-Length", str(len(corps))), ("Cache-Control", "no-store"),
                     ("X-Content-Type-Options", "nosniff")):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(corps)

    def local(self):
        """Refuse les pages d'autres sites qui viseraient ce serveur."""
        h = (self.headers.get("Host") or "").split(":")[0]
        o = self.headers.get("Origin")
        return h in ("localhost", "127.0.0.1") and (not o or re.fullmatch(r"http://(localhost|127\.0\.0\.1)(:\d+)?", o))

    def do_GET(self):
        if not self.local():
            return self.env(403, {"erreur": "Accès local seulement."})
        p = self.path.split("?")[0]
        if p == "/":
            return self.env(200, open(f"{ICI}/web/index.html", "rb").read(), "text/html; charset=utf-8")
        if p == "/api/exemples":
            return self.env(200, [dict(f=f, ecriture=e, nom=n) for f, e, n in EXEMPLES if os.path.exists(f"{ICI}/exemples/{f}")])
        if re.fullmatch(r"/polices/NotoSans\w+-Regular\.ttf", p) and os.path.exists(f"{ICI}{p}"):
            return self.env(200, open(f"{ICI}{p}", "rb").read(), "font/ttf")
        for f, _, _ in EXEMPLES:
            if p == f"/exemples/{f}" and os.path.exists(f"{ICI}{p}"):
                return self.env(200, open(f"{ICI}{p}", "rb").read(), "image/jpeg" if f.endswith("jpg") else "image/png")
        self.env(404, {"erreur": "Introuvable."})

    def do_POST(self):
        if not self.local():
            return self.env(403, {"erreur": "Accès local seulement."})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 40e6:
                self.close_connection = True
                return self.env(413, {"erreur": "Fichier trop lourd : 30 Mo au maximum."})
            d = json.loads(self.rfile.read(n))
            f = {"/api/lire": lire, "/api/texte": texte}.get(self.path)
            if not f or not isinstance(d, dict):
                return self.env(404, {"erreur": "Introuvable."})
            with VERROU:
                r = f(d)
            self.env(200, r)
        except Refus as e:
            self.env(422, {"erreur": str(e)})
        except Exception:
            traceback.print_exc()
            self.env(500, {"erreur": "La lecture a échoué. Le détail est dans le terminal du serveur."})

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print(f"Déchiffreur prêt : http://localhost:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
