"""
roches_demo.py - RocheNet : images synthetiques d'echantillons de roche (MODE DEMO)
==================================================================================
Ces textures ne ressemblent que vaguement a de vraies roches : elles servent seulement a faire
tourner l'entrainement et l'application de bout en bout. Pour reconnaitre de vraies roches,
remplacez-les par de vraies photos (page « Analyser un echantillon » > « Jeu de donnees de roches »).

    python roches_demo.py                      # complete dataset_roches avec les types manquants
    python roches_demo.py --n 60 --types laterite saprolite
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np

# couleurs RGB ; grain = taille des cristaux (px a 2x la taille finale) ; options de texture :
#  foliee, vesicules, rouille, sulfure, porphyre, clastes ("ronds" / "anguleux"), bandes, nodules,
#  veinules, vitreux, graphite
PALETTES_DEMO = {
    # ---------------- magmatiques
    "granite": dict(couleurs=[(225, 190, 180), (210, 205, 200), (40, 40, 40), (160, 160, 165)], proportions=[.4, .3, .15, .15], grain=10),
    "granodiorite": dict(couleurs=[(215, 212, 205), (190, 190, 188), (35, 35, 35), (150, 150, 150)], proportions=[.35, .3, .2, .15], grain=9),
    "diorite": dict(couleurs=[(225, 225, 220), (40, 42, 40), (120, 125, 120)], proportions=[.5, .35, .15], grain=7),
    "gabbro": dict(couleurs=[(40, 45, 42), (60, 70, 62), (150, 155, 150), (25, 28, 26)], proportions=[.35, .25, .25, .15], grain=8),
    "peridotite": dict(couleurs=[(110, 130, 60), (90, 110, 50), (130, 145, 80), (30, 32, 30)], proportions=[.35, .3, .25, .1], grain=5),
    "pegmatite": dict(couleurs=[(235, 205, 190), (240, 240, 235), (190, 190, 192), (25, 25, 25)], proportions=[.35, .3, .25, .1], grain=28),
    "dolerite": dict(couleurs=[(55, 62, 58), (75, 82, 76), (120, 125, 118), (30, 34, 32)], proportions=[.35, .3, .15, .2], grain=2),
    "rhyolite": dict(couleurs=[(200, 160, 150), (185, 145, 135), (215, 180, 170)], proportions=[.4, .3, .3], grain=1, porphyre=(235, 230, 225)),
    "andesite": dict(couleurs=[(110, 115, 108), (95, 100, 95), (125, 128, 120)], proportions=[.4, .3, .3], grain=1, porphyre=(225, 225, 218)),
    "basalte": dict(couleurs=[(45, 45, 48), (60, 60, 62), (35, 35, 38)], proportions=[.4, .3, .3], grain=1, vesicules=True),
    "obsidienne": dict(couleurs=[(18, 18, 20), (21, 21, 24), (15, 15, 17)], proportions=[.4, .3, .3], grain=1, vitreux=True),
    "tuf_volcanique": dict(couleurs=[(150, 155, 140), (135, 140, 128), (170, 172, 160)], proportions=[.4, .3, .3], grain=2,
                           clastes="anguleux", couleurs_clastes=[(90, 95, 88), (200, 200, 190), (120, 110, 100)], taille_clastes=(3, 10)),
    # ---------------- sedimentaires
    "gres": dict(couleurs=[(205, 175, 130), (190, 155, 110), (220, 195, 150)], proportions=[.4, .3, .3], grain=3),
    "grauwacke": dict(couleurs=[(85, 92, 88), (105, 110, 100), (70, 75, 72), (140, 140, 132)], proportions=[.35, .3, .2, .15], grain=2),
    "argilite": dict(couleurs=[(95, 85, 78), (80, 72, 66), (110, 100, 90)], proportions=[.4, .3, .3], grain=1, foliee=True),
    "calcaire": dict(couleurs=[(200, 198, 188), (185, 182, 172), (215, 212, 202)], proportions=[.4, .3, .3], grain=2),
    "dolomie": dict(couleurs=[(215, 200, 170), (200, 185, 155), (228, 215, 190)], proportions=[.4, .3, .3], grain=3),
    "conglomerat": dict(couleurs=[(175, 160, 130), (160, 145, 118), (190, 175, 145)], proportions=[.4, .3, .3], grain=3,
                        clastes="ronds", couleurs_clastes=[(230, 228, 220), (70, 70, 72), (160, 110, 90), (120, 125, 110)],
                        taille_clastes=(8, 30)),
    "laterite": dict(couleurs=[(150, 60, 30), (120, 45, 25), (175, 95, 50)], proportions=[.4, .3, .3], grain=3, nodules=True),
    "saprolite": dict(couleurs=[(212, 182, 150), (190, 150, 120), (228, 208, 185), (200, 170, 160)], proportions=[.3, .25, .25, .2],
                      grain=6, rouille=True),
    # ---------------- metamorphiques
    "marbre": dict(couleurs=[(240, 240, 238), (225, 225, 222), (200, 200, 200)], proportions=[.5, .4, .1], grain=6, veinules=(150, 150, 155)),
    "quartzite": dict(couleurs=[(230, 225, 215), (215, 210, 200), (240, 236, 228)], proportions=[.4, .3, .3], grain=4),
    "schiste": dict(couleurs=[(150, 150, 155), (185, 185, 190), (110, 110, 115)], proportions=[.4, .4, .2], grain=3, foliee=True),
    "schiste_graphiteux": dict(couleurs=[(30, 30, 33), (48, 48, 52), (65, 65, 70)], proportions=[.45, .35, .2], grain=2, foliee=True,
                               graphite=True, sulfure=True),
    "ardoise": dict(couleurs=[(70, 72, 78), (60, 62, 68), (80, 82, 88)], proportions=[.4, .3, .3], grain=1, foliee=True),
    "gneiss": dict(couleurs=[(215, 205, 195), (50, 50, 50), (170, 165, 160)], proportions=[.45, .3, .25], grain=5, bandes=True),
    "amphibolite": dict(couleurs=[(30, 38, 32), (45, 55, 47), (190, 192, 185)], proportions=[.45, .3, .25], grain=4, foliee=True),
    "serpentinite": dict(couleurs=[(80, 120, 80), (50, 80, 55), (140, 160, 120)], proportions=[.4, .35, .25], grain=6, veinules=(215, 225, 205)),
    # ---------------- hydrothermales / minerai
    "quartz_filonien": dict(couleurs=[(235, 235, 232), (215, 215, 212), (200, 200, 195)], proportions=[.5, .3, .2], grain=8,
                            sulfure=True, rouille=True),
    "breche_hydrothermale": dict(couleurs=[(232, 230, 225), (215, 212, 205)], proportions=[.6, .4], grain=6, clastes="anguleux",
                                 couleurs_clastes=[(70, 75, 72), (100, 100, 95), (55, 60, 58)], taille_clastes=(10, 35), sulfure=True),
    "minerai_sulfure": dict(couleurs=[(195, 170, 80), (170, 150, 70), (110, 105, 95), (140, 130, 100)], proportions=[.35, .25, .2, .2],
                            grain=4, sulfure=True),
}


def _clastes(img, p, big):
    lo, hi = p.get("taille_clastes", (6, 20))
    cols = p.get("couleurs_clastes", [(200, 200, 200)])
    for _ in range(random.randint(int(big * 0.18), int(big * 0.32))):
        c = np.array(random.choice(cols), np.float32) + np.random.randn(3) * 10
        x, y, r = random.randrange(big), random.randrange(big), random.randint(lo, hi)
        if p["clastes"] == "ronds":
            cv2.ellipse(img, (x, y), (r, int(r * random.uniform(0.6, 1))), random.uniform(0, 180), 0, 360, c.tolist(), -1)
        else:
            n = random.randint(3, 6)
            ang = np.sort(np.random.uniform(0, 2 * np.pi, n))
            pts = np.stack([x + r * np.random.uniform(0.5, 1, n) * np.cos(ang),
                            y + r * np.random.uniform(0.5, 1, n) * np.sin(ang)], 1).astype(np.int32)
            cv2.fillPoly(img, [pts], c.tolist())


def image_synthetique(p, size=224):
    big = 2 * size
    g = p["grain"]
    w_lr = max(2, big // g)
    h_lr = max(2, big // (g * 5)) if p.get("foliee") else w_lr
    cols = np.array(p["couleurs"], np.float32)
    idx = np.random.choice(len(cols), size=(h_lr, w_lr), p=p["proportions"])
    lr = cols[idx] + np.random.randn(h_lr, w_lr, 3).astype(np.float32) * 12
    img = cv2.resize(lr, (big, big), interpolation=cv2.INTER_NEAREST)
    img += np.random.randn(big, big, 3).astype(np.float32) * 6
    if p.get("bandes"):                                   # rubanement gneissique
        y = 0
        while y < big:
            e = random.randint(6, 30)
            if random.random() < 0.45:
                img[y:y + e] = img[y:y + e] * 0.35 + np.array(p["couleurs"][1], np.float32) * 0.65
            y += e + random.randint(6, 30)
    if p.get("vitreux"):                                  # reflet conchoidal
        yy, xx = np.mgrid[0:big, 0:big].astype(np.float32)
        cx, cy = random.uniform(0, big), random.uniform(0, big)
        img += (40 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (big / 4) ** 2)))[..., None]
    if p.get("porphyre"):
        for _ in range(random.randint(15, 50)):
            x, y = random.randrange(big), random.randrange(big)
            w, h = random.randint(3, 10), random.randint(2, 6)
            cv2.rectangle(img, (x, y), (x + w, y + h), p["porphyre"], -1)
    if p.get("clastes"):
        _clastes(img, p, big)
    if p.get("nodules"):                                  # pisolites de laterite
        for _ in range(random.randint(30, 80)):
            x, y, r = random.randrange(big), random.randrange(big), random.randint(3, 9)
            cv2.circle(img, (x, y), r, (90, 35, 20), -1)
            cv2.circle(img, (x - r // 3, y - r // 3), max(1, r // 3), (130, 60, 35), -1)
    if p.get("veinules"):
        for _ in range(random.randint(2, 6)):
            pts = np.cumsum(np.random.randn(8, 2) * 25, 0) + [random.randrange(big), random.randrange(big)]
            cv2.polylines(img, [pts.astype(np.int32)], False, p["veinules"], random.randint(1, 3))
    if p.get("vesicules"):
        for _ in range(random.randint(5, 25)):
            cv2.circle(img, (random.randrange(big), random.randrange(big)), random.randint(3, 12), (12, 12, 14), -1)
    if p.get("rouille"):
        for _ in range(random.randint(2, 6)):
            cv2.circle(img, (random.randrange(big), random.randrange(big)), random.randint(8, 25), (170, 90, 40), -1)
    if p.get("graphite"):                                 # lustre graphiteux le long de la schistosite
        for _ in range(random.randint(5, 15)):
            y = random.randrange(big)
            cv2.line(img, (0, y), (big, y + random.randint(-10, 10)), (95, 95, 100), 1)
    if p.get("sulfure"):
        for _ in range(random.randint(10, 60)):
            x, y, r = random.randrange(big), random.randrange(big), random.randint(2, 9)
            cv2.rectangle(img, (x, y), (x + r, y + r), (215, 185, 70), -1)
            cv2.rectangle(img, (x, y), (x + max(1, r // 3), y + max(1, r // 3)), (250, 235, 150), -1)
    M = cv2.getRotationMatrix2D((big / 2, big / 2), random.uniform(0, 180), 1.0)
    img = cv2.warpAffine(img, M, (big, big), borderMode=cv2.BORDER_REFLECT)
    c = big // 4
    img = cv2.GaussianBlur(img[c:c + size, c:c + size], (3, 3), 0) * random.uniform(0.8, 1.15)
    return np.clip(img, 0, 255).astype(np.uint8)


def generer(data_dir="dataset_roches", n=40, types=None, size=224, ecraser=False):
    """Cree n images de demonstration par type absent (ou vide). Retourne {type: nb images creees}."""
    data_dir = Path(data_dir)
    faits = {}
    for cle in (types or PALETTES_DEMO):
        if cle not in PALETTES_DEMO:
            continue
        d = data_dir / cle
        if d.exists() and any(d.iterdir()) and not ecraser:
            continue
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            cv2.imwrite(str(d / f"demo_{i:03d}.jpg"), cv2.cvtColor(image_synthetique(PALETTES_DEMO[cle], size), cv2.COLOR_RGB2BGR))
        faits[cle] = n
    return faits


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Complete dataset_roches avec des images de demonstration.")
    ap.add_argument("--dossier", default="dataset_roches")
    ap.add_argument("--n", type=int, default=40, help="images par type")
    ap.add_argument("--types", nargs="*", help="types a creer (par defaut : tous les types absents)")
    a = ap.parse_args()
    f = generer(a.dossier, a.n, a.types)
    print(f"{len(f)} type(s) ajoute(s) : {', '.join(f) or 'aucun (tous deja presents)'}")
