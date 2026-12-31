"""Prépare les modèles pour les photos : données, puis entraînement (environ 30 min sur Mac M4).

    python preparer.py              # reliefs égyptiens et tablettes cunéiformes
    python preparer.py --donnees    # téléchargement seulement (environ 500 Mo)

Ces données viennent de projets tiers dont la licence n'est pas toujours indiquée : elles
ne sont pas redistribuées ici, et les modèles qui en sont tirés non plus.
"""
import argparse, os, subprocess, sys
import urllib.request

ICI = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(ICI, "donnees")
AKK = "https://raw.githubusercontent.com/gaigutherz/Akkademia/master/NMT_input/not_divided_by_three_dots/"
CODE = "https://raw.githubusercontent.com/CompVis/cuneiform-sign-detection-code/master/data/cunei_mzl.csv"


def faire(*cmd):
    print("→", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ICI, check=True)


def fichier(url, but):
    if not os.path.exists(but):
        os.makedirs(os.path.dirname(but), exist_ok=True)
        print("↓", url, flush=True)
        urllib.request.urlretrieve(url, but + ".partiel")
        os.replace(but + ".partiel", but)


def depot(url, but):
    if not os.path.exists(but):
        faire("git", "clone", "-q", "--depth", "1", url, but)


def exemple():
    """L'exemple « vraie tablette » de l'interface : une tablette jamais apprise."""
    from PIL import Image
    Image.open(f"{D}/cdli/P336150.jpg").convert("RGB").crop((590, 200, 1400, 1000)).save(
        os.path.join(ICI, "exemples/tablette.jpg"), quality=92)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--donnees", action="store_true"); a = ap.parse_args()
    for p in ("train", "valid", "test"):
        for e in ("ak", "tr", "en"):
            fichier(f"{AKK}{p}.{e}", f"{D}/akkadien/{p}.{e}")
    depot("https://huggingface.co/datasets/HamdiJr/Egyptian_hieroglyphs", f"{D}/unas_depot")
    depot("https://github.com/CompVis/cuneiform-sign-detection-dataset", f"{D}/compvis")
    fichier(CODE, f"{D}/compvis/cunei_mzl.csv")
    py = sys.executable
    faire(py, "donnees/photos_cdli.py", "--plus", "400")
    exemple()
    if a.donnees:
        return
    faire(py, "affiner_reel.py")
    faire(py, "entrainer_cuneiforme.py")
    faire(py, "aligner_tablettes.py")           # le premier modèle place les transcriptions...
    faire(py, "entrainer_cuneiforme.py", "--classifieur", "8", "--detecteur", "0")   # ... qui l'améliorent


if __name__ == "__main__":
    main()
