"""Télécharge les photos de tablettes du CDLI.

    python donnees/photos_cdli.py               # les tablettes annotées à la main
    python donnees/photos_cdli.py --plus 400    # et des tablettes seulement transcrites
"""
import argparse, collections, csv, glob, os, subprocess
from concurrent.futures import ThreadPoolExecutor

D = os.path.dirname(os.path.abspath(__file__))


def ids(motif):
    out = collections.Counter()
    for f in glob.glob(f"{D}/compvis/{motif}"):
        with open(f, encoding="utf8") as h:
            out.update(l["tablet_CDLI"] for l in csv.DictReader(h) if l.get("assigned", "True") == "True")
    return out


def prendre(i, dossier):
    but = f"{D}/{dossier}/{i}.jpg"
    if not os.path.exists(but):
        subprocess.run(["curl", "-sfL", "-m", "40", "--max-filesize", "4000000" if dossier != "cdli" else "15000000",
                        "-o", but, f"https://cdli.earth/dl/photo/{i}.jpg"])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--plus", type=int, default=0); a = ap.parse_args()
    annotees = ids("annotations/bbox_annotations_*_full.csv")
    L = [(i, "cdli") for i in annotees if i[0] == "P"]
    if a.plus:
        # le plus de signes transcrits d'abord ; jamais une tablette annotée (test compris)
        signes, faces = ids("transliterations/*saa*.csv"), ids("segments/*saa*.csv")
        plus = [i for i, _ in signes.most_common() if i in faces and i not in annotees and i[0] == "P"]
        L += [(i, "cdli_plus") for i in plus[:a.plus]]
    for d in ("cdli", "cdli_plus"):
        os.makedirs(f"{D}/{d}", exist_ok=True)
    with ThreadPoolExecutor(4) as p:
        list(p.map(lambda x: prendre(*x), L))
    for d in ("cdli", "cdli_plus"):
        print(d, len(glob.glob(f"{D}/{d}/*.jpg")), "photos")


if __name__ == "__main__":
    main()
