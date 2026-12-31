"""Entraîne la translittération (secondes, CPU) puis la traduction (minutes, GPU)."""
import argparse, collections, math, random, time

import torch
import torch.nn.functional as F

from akkadien import HMM, Traducteur, Translitterateur, jetons, lire, nettoyer


def bleu(refs, hyps):
    """BLEU-4 de corpus."""
    ok, tot, lr, lh = [0] * 4, [0] * 4, 0, 0
    for r, h in zip(refs, hyps):
        r, h = r.split(), h.split()
        lr, lh = lr + len(r), lh + len(h)
        for n in range(1, 5):
            g = lambda x: collections.Counter(tuple(x[i:i + n]) for i in range(len(x) - n + 1))
            a, b = g(r), g(h)
            ok[n - 1] += sum((a & b).values())
            tot[n - 1] += sum(b.values())
    if not all(ok):
        return 0.0
    return 100 * math.exp(min(0, 1 - lr / lh) + sum(math.log(o / t) for o, t in zip(ok, tot)) / 4)


def hmm():
    t = Translitterateur()
    t.apprendre(lire("train", "ak"), lire("train", "tr"))
    t.enregistrer(HMM)
    from evaluer import distance
    err = tot = 0
    for a, r in list(zip(lire("test", "ak"), lire("test", "tr")))[:400]:
        v = [x for x, _ in jetons(r) if x != "…"]
        p = [l for _, l in t.lire(a) if l != "…"]
        err += distance(v, p)
        tot += len(v)
    print(f"translittération (test, 400 passages) : {1 - err / tot:.1%} de lectures justes", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=12)
    ap.add_argument("--hmm", action="store_true", help="translittération seulement")
    a = ap.parse_args()
    hmm()
    if a.hmm:
        return
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers
    import tokenizers.trainers as trainers
    D = "mps" if torch.backends.mps.is_available() else "cpu"
    A, E = [nettoyer(x) for x in lire("train", "ak")], lire("train", "en")
    propre = lambda e: " ".join(e.replace("...", "…").split())
    bpe = Tokenizer(models.BPE(unk_token="<unk>"))
    bpe.normalizer = normalizers.NFC()
    bpe.pre_tokenizer = pre_tokenizers.Metaspace()
    bpe.decoder = decoders.Metaspace()
    bpe.train_from_iterator(map(propre, E), trainers.BpeTrainer(
        vocab_size=6000, special_tokens=["<pad>", "<unk>", "<s>", "</s>"], show_progress=False))
    freq = collections.Counter("".join(A))
    voc = {c: i + 4 for i, (c, n) in enumerate(freq.most_common()) if n > 1}
    coder = lambda A, E: [([voc.get(c, 1) for c in x] + [3], [2] + bpe.encode(propre(e)).ids + [3])
                          for x, e in zip(A, E) if x and e]
    train = [p for p in coder(A, E) if len(p[0]) <= 160 and len(p[1]) <= 160]
    val = [p for p in coder(map(nettoyer, lire("valid", "ak")), lire("valid", "en"))
           if len(p[0]) <= 160 and len(p[1]) <= 160][:600]
    torch.manual_seed(0); random.seed(0)
    net = Traducteur(len(voc) + 4, bpe.get_vocab_size()).to(D)
    print(len(train), "passages,", sum(p.numel() for p in net.parameters()) // 1000, "k paramètres", flush=True)

    def lots(P, melange):
        P = P[:]
        if melange:
            random.shuffle(P)
        G = [sorted(P[i:i + 4000], key=lambda p: (len(p[1]), len(p[0]))) for i in range(0, len(P), 4000)]
        L = []
        for g in G:
            i = 0
            while i < len(g):
                n = max(8, min(128, 5000 // max(len(g[min(i + 60, len(g) - 1)][1]), 16)))
                L.append(g[i:i + n]); i += n
        if melange:
            random.shuffle(L)
        for l in L:
            # longueurs arrondies : le GPU recompile moins souvent
            f = lambda k: torch.tensor([p[k] + [0] * (((max(len(q[k]) for q in l) + 15) // 16) * 16 - len(p[k]))
                                        for p in l], device=D)
            yield f(0), f(1)

    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, betas=(.9, .98), weight_decay=.01)
    t0, pas, ep, meil = time.time(), 0, 0, (1e9, None)
    f = 0
    while f < 1:
        net.train()
        for s, c in lots(train, True):
            f = (time.time() - t0) / (60 * a.minutes)
            if f >= 1:
                break
            for g in opt.param_groups:
                g["lr"] = 1e-3 * min(1, (pas + 1) / 400) * (.5 + .5 * math.cos(math.pi * f)) + 1e-6
            o = net(s, c[:, :-1])
            perte = F.cross_entropy(o.flatten(0, 1), c[:, 1:].flatten(), ignore_index=0, label_smoothing=.1)
            opt.zero_grad(); perte.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step(); pas += 1
            if pas % 10 == 0:
                perte.item()
        ep += 1
        net.eval()
        with torch.no_grad():
            v = [F.cross_entropy(net(s, c[:, :-1]).flatten(0, 1), c[:, 1:].flatten(), ignore_index=0).item()
                 for s, c in lots(val, False)]
        v = sum(v) / len(v)
        print(f"époque {ep} {f:4.0%} pas {pas} validation {v:.3f}", flush=True)
        if v < meil[0]:
            meil = (v, {k: w.detach().cpu().clone() for k, w in net.state_dict().items()})
            torch.save(dict(cfg=net.cfg, voc=voc, bpe=bpe.to_str(), poids=meil[1]), "modeles/akkadien.pt")


if __name__ == "__main__":
    main()
