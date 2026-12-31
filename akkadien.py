"""Akkadien : signes cunéiformes -> translittération (HMM) et -> anglais (Transformer)."""
import collections, gzip, json, math, os, re

import torch
import torch.nn as nn

ICI = os.path.dirname(os.path.abspath(__file__))
DOSSIER = os.path.join(ICI, "donnees/akkadien")
HMM = os.path.join(ICI, "modeles/translitteration.json.gz")
MAX_UNITE = 4           # une lecture couvre 1 à 4 signes (MEŠ = 𒈨𒌍)


def lire(part, ext):
    return [l.rstrip("\n").strip() for l in open(f"{DOSSIER}/{part}.{ext}", encoding="utf8")]


def nettoyer(signes):
    """Garde les signes cunéiformes ; toute lacune devient « … »."""
    s = re.sub(r"\.{2,}|…|\[.*?\]|[xX]+", "…", signes)
    return re.sub("…+", "…", "".join(c for c in s if c == "…" or 0x12000 <= ord(c) < 0x12550))


def jetons(tr):
    """'{d}-aš-šur LUGAL' -> [('{d}', '-'), ('aš', '-'), ('šur', ' '), ('LUGAL', '')]"""
    tr = tr.replace("...", " … ")
    out = []
    for m in re.finditer(r"(\{[^}]*\}|[^\s\-.—{}]+)([\s\-.—]*)", tr):
        sep = m[2]
        out.append((m[1], " " if " " in sep else sep[:1]))
    return out


class Translitterateur:
    """Semi-HMM : unité (1 à 4 signes) -> lecture, avec bigramme de lectures."""

    def __init__(self):
        C = collections.Counter
        self.emi = collections.defaultdict(C)       # unité -> lectures
        self.big, self.uni = collections.defaultdict(C), C()
        self.sep, self.sep1 = collections.defaultdict(C), collections.defaultdict(C)

    def aligner(self, signes, lect, libre):
        """Aligne au mieux les signes sur les lectures connues."""
        n, m = len(signes), len(lect)
        if n == m:
            return [(signes[i], lect[i]) for i in range(n)]
        if not libre or not m < n <= m * 3 or n > 160:
            return None
        INF = 1e9
        best = [[INF] * (n + 1) for _ in range(m + 1)]
        prec = [[0] * (n + 1) for _ in range(m + 1)]
        best[0][0] = 0
        for i in range(m):
            for j in range(i, n):
                if best[i][j] == INF:
                    continue
                for k in range(1, min(MAX_UNITE, n - j) + 1):
                    u = signes[j:j + k]
                    if (lect[i][0] == "…") != ("…" in u):
                        continue
                    e = self.emi.get(u)
                    vu = e[lect[i]] / (self.n_emi[u] + 1) if e else 0
                    c = best[i][j] - math.log(vu + (1e-3 if k > 1 else 1e-4)) + .4 * (k - 1)
                    if c < best[i + 1][j + k]:
                        best[i + 1][j + k], prec[i + 1][j + k] = c, k
        if best[m][n] == INF:
            return None
        out, j = [], n
        for i in range(m, 0, -1):
            k = prec[i][j]
            out.append((signes[j - k:j], lect[i - 1]))
            j -= k
        return out[::-1]

    def apprendre(self, A, T):
        C = collections.Counter
        paires = [(nettoyer(a), jetons(t)) for a, t in zip(A, T)]
        for tour in range(3):
            nouv = collections.defaultdict(collections.Counter)
            for a, j in paires:
                for u, l in self.aligner(a, [x for x, _ in j], tour > 0) or ():
                    nouv[u][l] += 1
            self.emi = nouv
            self.n_emi = {u: e.total() for u, e in nouv.items()}
        for _, j in paires:
            prev = "<s>"
            for (l, _), suiv in zip(j, j[1:] + [("</s>", "")]):
                self.big[prev][l] += 1
                self.uni[l] += 1
                prev = l
            for (a, s), (b, _) in zip(j, j[1:]):
                self.sep[a, b][s] += 1
                self.sep1[a][s] += 1
        # les unités longues rares sont presque toujours des erreurs d'alignement
        self.emi = {u: collections.Counter({l: c for l, c in e.items() if c >= (3 if len(u) > 1 else 1)})
                    for u, e in nouv.items() if len(u) == 1 or max(e.values()) >= 3}
        self.emi = {u: e for u, e in self.emi.items() if e}
        self.total = sum(self.uni.values())
        self.n_big = {l: c.total() for l, c in self.big.items()}
        self.emi = {u: C(dict(e.most_common(10))) for u, e in self.emi.items()}
        self.par_lecture = collections.Counter()
        for e in self.emi.values():
            self.par_lecture.update(e)

    CHAMPS = ("emi", "big", "uni", "sep", "sep1", "n_big", "par_lecture", "total")

    def enregistrer(self, f):
        d = {k: getattr(self, k) for k in self.CHAMPS}
        d["sep"] = [[a, b, c] for (a, b), c in self.sep.items()]
        with gzip.open(f, "wt", encoding="utf8") as h:
            json.dump(d, h, ensure_ascii=False)

    @classmethod
    def charger(cls, f):
        t, C = cls(), collections.Counter
        with gzip.open(f, "rt", encoding="utf8") as h:
            d = json.load(h)
        t.uni, t.n_big, t.total, t.par_lecture = C(d["uni"]), d["n_big"], d["total"], C(d["par_lecture"])
        t.emi, t.big, t.sep1 = ({k: C(v) for k, v in d[x].items()} for x in ("emi", "big", "sep1"))
        t.sep = {(a, b): C(c) for a, b, c in d["sep"]}
        return t

    def lire(self, signes, faisceau=12):
        """Renvoie [(unité, lecture)] : la suite de lectures la plus probable."""
        s = nettoyer(signes)
        F = [[] for _ in range(len(s) + 1)]
        F[0] = [(0.0, "<s>", None, None)]
        for j in range(len(s)):
            F[j] = sorted(F[j], key=lambda x: -x[0])[:faisceau]
            for k in range(1, min(MAX_UNITE, len(s) - j) + 1):
                u = s[j:j + k]
                e = self.emi.get(u)
                if u == "…":
                    e = {"…": 1}
                elif not e:
                    if k > 1:
                        continue
                    e = {"[" + u + "]": 1}
                meil = {}
                for l, c in (e.items()):
                    em = math.log(c / (self.par_lecture.get(l, 0) + 1) + 1e-6)
                    pu = (self.uni.get(l, 0) + .1) / self.total
                    for etat in F[j]:
                        b, n = self.big.get(etat[1]), self.n_big.get(etat[1], 0)
                        lam = n / (n + 8)
                        p = lam * (b[l] / n if n else 0) + (1 - lam) * pu
                        sc = etat[0] + em + math.log(p)
                        if l not in meil or sc > meil[l][0]:
                            meil[l] = (sc, l, etat, u)
                F[j + k] += meil.values()
        if not F[-1]:
            return []
        e, out = max(F[-1], key=lambda x: x[0]), []
        while e[2] is not None:
            out.append((e[3], e[1]))
            e = e[2]
        return out[::-1]

    def texte(self, lectures):
        out = ""
        for i, (_, l) in enumerate(lectures):
            out += l
            if i + 1 < len(lectures):
                c = self.sep.get((l, lectures[i + 1][1])) or self.sep1.get(l)
                out += c.most_common(1)[0][0] if c else " "
        return out


# --- Traduction neuronale --------------------------------------------------------
class Traducteur(nn.Module):
    def __init__(self, n_src, n_cib, d=256, couches=3, tetes=4, drop=.15):
        super().__init__()
        self.cfg = dict(n_src=n_src, n_cib=n_cib, d=d, couches=couches, tetes=tetes)
        self.src, self.cib = nn.Embedding(n_src, d, 0), nn.Embedding(n_cib, d, 0)
        self.ps, self.pc = nn.Embedding(512, d), nn.Embedding(512, d)
        kw = dict(dropout=drop, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, tetes, 4 * d, **kw),
                                         couches, nn.LayerNorm(d), enable_nested_tensor=False)
        self.dec = nn.TransformerDecoder(nn.TransformerDecoderLayer(d, tetes, 4 * d, **kw),
                                         couches, nn.LayerNorm(d))
        self.drop = nn.Dropout(drop)
        for e in (self.src, self.cib, self.ps, self.pc):
            nn.init.normal_(e.weight, std=d ** -.5)

    def encoder(self, s):
        p = torch.arange(s.shape[1], device=s.device)
        vide = s == 0
        return self.enc(self.drop(self.src(s) + self.ps(p)), src_key_padding_mask=vide), vide

    def decoder(self, mem, vide, c):
        n = c.shape[1]
        p = torch.arange(n, device=c.device)
        m = torch.triu(torch.ones(n, n, dtype=torch.bool, device=c.device), 1)
        h = self.dec(self.drop(self.cib(c) + self.pc(p)), mem, tgt_mask=m,
                     memory_key_padding_mask=vide)
        return h @ self.cib.weight.T

    def forward(self, s, c):
        return self.decoder(*self.encoder(s), c)


class Memoire:
    """Retrouve le passage traduit par des humains qui ressemble le plus au texte."""

    def __init__(self):
        self.P = [(nettoyer(a), t, e) for a, t, e in zip(*(lire("train", x) for x in ("ak", "tr", "en"))) if a and e]
        self.index, df = collections.defaultdict(list), collections.Counter()
        self.g = [self.grammes(a) for a, _, _ in self.P]
        for i, g in enumerate(self.g):
            df.update(g)
            for x in g:
                self.index[x].append(i)
        self.idf = {x: math.log(len(self.P) / n) for x, n in df.items()}
        self.norme = [math.sqrt(sum(self.idf[x] ** 2 for x in g)) for g in self.g]

    @staticmethod
    def grammes(a):
        return {a[i:i + n] for n in (2, 3) for i in range(len(a) - n + 1) if "…" not in a[i:i + n]}

    def proche(self, signes):
        g = {x for x in self.grammes(nettoyer(signes)) if x in self.idf}
        if len(g) < 3:
            return None
        s = collections.Counter()
        for x in g:
            for i in self.index[x]:
                s[i] += self.idf[x] ** 2
        n = math.sqrt(sum(self.idf[x] ** 2 for x in g))
        i = max(s, key=lambda i: s[i] / (self.norme[i] * n))
        sim = s[i] / (self.norme[i] * n)
        return dict(score=round(sim, 2), lu=self.P[i][1], anglais=self.P[i][2]) if sim > .3 else None


class Akkadien:
    """Charge les deux modèles entraînés et traduit une suite de signes."""

    def __init__(self, appareil="cpu"):
        from tokenizers import Tokenizer
        self.tl = Translitterateur.charger(HMM)
        k = torch.load(os.path.join(ICI, "modeles/akkadien.pt"), map_location=appareil, weights_only=True)
        self.voc, self.app = k["voc"], appareil
        self.bpe = Tokenizer.from_str(k["bpe"])
        self.net = Traducteur(**k["cfg"]).to(appareil)
        self.net.load_state_dict(k["poids"])
        self.net.eval()
        self.mem = Memoire() if os.path.exists(f"{DOSSIER}/train.ak") else None

    @torch.no_grad()
    def traduire(self, signes, faisceau=4, maxi=160):
        ids = [self.voc.get(c, 1) for c in nettoyer(signes)][:255]
        if not ids:
            return ""
        mem, vide = self.net.encoder(torch.tensor([ids + [3]], device=self.app))
        hyp, finis = [(0.0, [2])], []
        for _ in range(maxi):
            c = torch.tensor([h for _, h in hyp], device=self.app)
            n = len(hyp)
            lp = self.net.decoder(mem.expand(n, -1, -1), vide.expand(n, -1), c)[:, -1].log_softmax(-1)
            v, k = lp.topk(faisceau, -1)
            v, k = v.cpu(), k.cpu()
            cand = sorted(((hyp[i][0] + v[i, j].item(), hyp[i][1] + [k[i, j].item()])
                           for i in range(n) for j in range(faisceau)), key=lambda x: -x[0])
            hyp = []
            for sc, h in cand[:faisceau]:
                (finis if h[-1] == 3 else hyp).append((sc, h))
            if not hyp or len(finis) >= faisceau:
                break
        sc, h = max(finis or hyp, key=lambda x: x[0] / len(x[1]) ** .8)
        return self.bpe.decode([i for i in h if i > 3]).strip()

    def lire(self, signes):
        l = self.tl.lire(signes)
        return dict(signes=nettoyer(signes), unites=l, translitteration=self.tl.texte(l),
                    traduction=self.traduire(signes), proche=self.mem and self.mem.proche(signes))
