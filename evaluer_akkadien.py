"""Mesure la traduction akkadien -> anglais sur des passages de test.

    .venv/bin/python evaluer_akkadien.py --n 150
"""
import argparse, random

from akkadien import Akkadien, lire, nettoyer
from entrainer_akkadien import bleu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    a = ap.parse_args()
    vus = {nettoyer(x) for x in lire("train", "ak")}
    P = [(s, e) for s, e in zip(lire("test", "ak"), lire("test", "en")) if s and e and len(nettoyer(s)) <= 100]
    print(f"passages de test déjà présents à l'identique dans l'entraînement : "
          f"{sum(nettoyer(s) in vus for s, _ in P) / len(P):.1%} (écartés)")
    P = [p for p in P if nettoyer(p[0]) not in vus]
    random.Random(0).shuffle(P)
    M, V, H = Akkadien(), [], []
    for s, e in P[:a.n]:
        V.append(" ".join(e.replace("...", "…").split())); H.append(M.traduire(s))
    print(f"BLEU {bleu(V, H):.1f} sur {len(V)} passages")
    for l, h in ((0, 15), (15, 40), (40, 101)):
        I = [i for i, (s, _) in enumerate(P[:a.n]) if l <= len(nettoyer(s)) < h]
        print(f"  {l}-{h - 1} signes : BLEU {bleu([V[i] for i in I], [H[i] for i in I]):.1f} ({len(I)})")
    for v, h in list(zip(V, H))[:10]:
        print("\nVRAI ", v[:220]); print("LU   ", h[:220])


if __name__ == "__main__":
    main()
