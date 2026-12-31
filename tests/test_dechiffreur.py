"""Tests rapides : aucun téléchargement, modèles fournis avec le dépôt."""
import base64, io, os, sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dechiffrer as D
import ecritures as E
import serveur as S
from akkadien import HMM, Translitterateur, nettoyer
from rendu import encre, habiller
from signes import UNICODE, translitterer


def url(im):
    b = io.BytesIO(); im.save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


@pytest.fixture(scope="session")
def lecteur():
    return D.Dechiffreur()


def test_catalogue():
    assert len(UNICODE) == 1071 and UNICODE["A1"] == "𓀀"


def test_complements_phonetiques():
    assert translitterer(["F35", "I9", "D21"]) == "nfr"


def test_titulature():
    r = D.lire_mdc("M23-X1-L2-X1-<-N5-L1-Z2-V30->-G39-N5")
    assert "Toutânkhamon" in r.traduction and "fils de Rê" in r.traduction


@pytest.mark.parametrize("miroir", [False, True])
def test_image_et_sens(lecteur, miroir):
    im = habiller(encre("M23-X1:R4-X8-Q1:D4-A40-V30-R11-R11-O49")[0], "papyrus", .6)
    r = lecteur.lire(im.transpose(Image.FLIP_LEFT_RIGHT) if miroir else im)
    assert r.droite_a_gauche == miroir
    assert r.codes == "M23 X1 R4 X8 Q1 D4 A40 V30 R11 R11 O49".split()


@pytest.mark.parametrize("fond", ["uni", "bruit"])
def test_rien_a_lire(lecteur, fond):
    im = Image.new("RGB", (400, 200), "white") if fond == "uni" else habiller(np.zeros((200, 400), np.float32), "pierre")
    assert not lecteur.lire(im).signes


@pytest.mark.parametrize("ecr,texte,sens", [
    ("ougaritique", "𐎎𐎍𐎋𐎟𐎜𐎂𐎗𐎚", ["roi", "Ougarit"]), ("vieux-perse", "𐎭𐎠𐎼𐎹𐎺𐎢𐏁𐏐𐎧𐏁𐎠𐎹𐎰𐎡𐎹", ["Darius", "roi"]),
    ("linéaire B", "𐀒𐀜𐀰𐄀𐀷𐀙𐀏", ["Cnossos", "roi (wanax)"]), ("phénicien", "𐤌𐤋𐤊𐤟𐤑𐤃𐤍", ["roi", "Sidon"])])
def test_autres_ecritures(ecr, texte, sens):
    lu = "".join(s["signe"] for s in E.LecteurEcriture(ecr).lire(habiller(E.dessiner(texte, ecr), "papier", 0)))
    assert [s for _, s in E.translitterer(lu, ecr)] == sens


def test_akkadien():
    t = Translitterateur.charger(HMM)
    assert t.texte(t.lire("𒀀𒈾𒈗𒁁𒉌𒅀")) == "a-na LUGAL be-li₂-ia"
    assert nettoyer("𒀀...𒈾 abc") == "𒀀…𒈾"
    assert "king" in S.texte(dict(ecriture="akkadien", texte="𒀀𒈾𒈗𒁁𒉌𒅀"))["traduction"].lower()


def test_serveur():
    im = habiller(encre("V30-X1:O1")[0], "papier", 0)
    ex = Image.open(os.path.join(S.ICI, "exemples/offrande.png"))
    r = S.lire(dict(image=url(ex), ecriture="hiéroglyphes"))
    assert "Osiris" in r["traduction"] and "Abydos" in r["traduction"]
    for d in (dict(image="xx", ecriture="akkadien"), dict(image=url(im), ecriture="martien"),
              dict(image=url(Image.new("RGB", (90, 90), "white")), ecriture="hiéroglyphes")):
        with pytest.raises(S.Refus):
            S.lire(d)
