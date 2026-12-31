"""
modeles_terrain.py - RocheNet : modeles de saisie pour les geologues de terrain
===============================================================================
1. creer_classeur(...)        -> classeur Excel de saisie (listes deroulantes, controles, calculs)
2. lire_classeur(fichier)     -> une table par feuille (lignes d'exemple ignorees)
3. controler(tables)          -> liste des anomalies (erreurs et avertissements)
4. exporter_rochenet(...)     -> fichiers aux formats de RocheNet :
     <dossier>/logs.csv, caisses.csv, collars.csv, geotechnique.csv, echantillons.csv
     donnees_structurales/<SITE>/mesures_structurales.csv et deviation.csv (+ site enregistre)
"""
import io
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

N_LIGNES = 1000          # lignes preparees (validation, formules) par feuille
EXEMPLE = "EXEMPLE"      # les lignes dont le HoleID commence par EXEMPLE sont ignorees a l'import

CODES = {
    "Lithologie": ["saprolite", "laterite", "basalte", "andesite", "rhyolite", "dolerite", "gabbro", "diorite",
                   "granodiorite", "granite", "schiste", "metasediment", "quartzite", "conglomerat",
                   "quartz_filonien", "breche_hydrothermale", "minerai_sulfure"],
    "Alteration": ["silicification", "sericite", "chlorite", "carbonate", "hematite", "potassique", "argileuse",
                   "albite", "epidote"],
    "Intensite": ["faible", "moyenne", "forte", "intense"],
    "Oxydation": ["oxyde", "transition", "frais"],
    "Sulfures": ["aucun", "pyrite", "chalcopyrite", "galene", "sphalerite", "arsenopyrite", "pyrrhotite", "molybdenite"],
    "Type_veine": ["aucune", "quartz", "quartz-carbonate", "quartz-sulfures", "carbonate", "sulfures", "stockwerk",
                   "quartz-tourmaline"],
    "Texture": ["grenue", "microlitique", "porphyrique", "vesiculaire", "foliee", "litee", "rubanee", "massive",
                "clastique", "breche", "filonienne", "cisaillee"],
    "Granulometrie": ["aphanitique", "fine", "moyenne", "grossiere"],
    "Type_structure": ["joint", "veine", "foliation", "schistosite", "faille", "cisaillement", "litage", "contact",
                       "breche", "stylolite"],
    "Qualite_orientation": ["bonne", "moyenne", "mauvaise", "non orientee"],
    "Remplissage": ["aucun", "quartz", "carbonate", "chlorite", "argile", "oxydes", "sulfures", "epidote"],
    "Type_azimut": ["MAG", "VRAI", "GRILLE"],
    "Type_sondage": ["surface", "souterrain"],
    "Diametre": ["NQ", "HQ", "PQ", "BQ"],
    "Durete": ["R0", "R1", "R2", "R3", "R4", "R5", "R6"],
    "Type_echantillon": ["echantillon", "standard", "blanc", "duplicata"],
    "Etat_photo": ["mouillee", "seche"],
    "Validation": ["à vérifier", "validé", "corrigé"],
    # ciel ouvert
    "Implantation": ["GPS", "DGPS", "station totale", "levé topo"],
    "Horizon_regolithe": ["sol", "cuirasse", "latérite", "argile tachetée", "saprolite", "saprock", "roche fraîche"],
    "Degre_alteration": ["W1 frais", "W2 peu altéré", "W3 moyennement altéré", "W4 très altéré",
                         "W5 complètement altéré", "W6 sol résiduel"],
    # souterrain
    "Position_collet": ["toit", "sol", "parement gauche", "parement droit", "front"],
    "Direction_sondage": ["descendant", "horizontal", "remontant"],
    "Paroi": ["front", "toit", "parement gauche", "parement droit", "sol"],
    # exploration
    "Type_forage": ["DD (carotté)", "RC", "aircore", "RAB", "tarière"],
    "Type_point": ["affleurement", "échantillon de roche", "sol", "termitière", "sédiment de ruisseau", "tranchée",
                   "puits", "site d'orpaillage"],
    # commun
    "Eau": ["sec", "humide", "suintant", "ruisselant", "venue sous pression"],
}

# feuille -> liste de (colonne, largeur, code liste | ("num", min, max) | ("formule", modele) | None, aide)
FEUILLES = {
    "Collars": [
        ("HoleID", 14, None, "Identifiant unique du sondage"),
        ("Site", 12, None, "Nom du site (créé dans Sites et conventions)"),
        ("Type_sondage", 13, "Type_sondage", "surface ou souterrain"),
        ("X", 12, ("num", None, None), "Est (m)"), ("Y", 12, ("num", None, None), "Nord (m)"),
        ("Z", 10, ("num", None, None), "Altitude ou cote (m)"),
        ("Fosse_prospect", 15, None, "Fosse ou prospect où se trouve le sondage"),
        ("Permis", 14, None, "Permis d'exploration"), ("Prospect", 14, None, "Prospect ou cible"),
        ("Type_forage", 13, "Type_forage", "DD (carotté), RC, aircore, RAB, tarière"),
        ("Cible", 22, None, "Ce que le sondage teste (anomalie sol, géophysique, structure…)"),
        ("Implantation", 13, "Implantation", "Méthode de levé du collet"),
        ("Niveau", 9, None, "Niveau de la mine (ex. N250)"),
        ("Galerie", 12, None, "Galerie, recoupe ou travers-banc"),
        ("Chambre_forage", 14, None, "Chambre ou station de forage"),
        ("Position_collet", 14, "Position_collet", "Paroi où le sondage est implanté"),
        ("Direction_sondage", 15, "Direction_sondage", "descendant, horizontal ou remontant"),
        ("Azimut", 9, ("num", 0, 360), "Azimut au collet (°)"),
        ("Inclinaison", 11, ("num", -90, 90), "−60 = descend, +30 = remonte (souterrain)"),
        ("Profondeur_finale", 16, ("num", 0, 5000), "Profondeur finale (m)"),
        ("Diametre", 9, "Diametre", "NQ, HQ, PQ…"),
        ("Date_debut", 12, None, "jj/mm/aaaa"), ("Date_fin", 12, None, "jj/mm/aaaa"),
        ("Foreuse", 12, None, "Entreprise ou machine"), ("Geologue", 14, None, "Initiales"),
    ],
    "Deviation": [
        ("HoleID", 14, None, ""), ("Profondeur", 11, ("num", 0, 5000), "Profondeur de la station (m)"),
        ("Azimut", 9, ("num", 0, 360), "°"), ("Inclinaison", 11, ("num", -90, 90), "−60 = descend, +30 = remonte"),
        ("Type_azimut", 12, "Type_azimut", "MAG (compas), VRAI (gyro), GRILLE (grille de mine)"),
        ("Annee", 8, ("num", 1950, 2100), "Année du survey"), ("Instrument", 14, None, "Reflex, gyro…"),
    ],
    "Log_geologique": [
        ("HoleID", 14, None, ""), ("From", 8, ("num", 0, 5000), "m"), ("To", 8, ("num", 0, 5000), "m, > From"),
        ("Longueur", 9, ("formule", '=IF(OR(B{r}="",C{r}=""),"",C{r}-B{r})'), "Calculée"),
        ("Litho", 18, "Lithologie", "Pré-remplie par RocheNet ; à corriger seulement si le modèle se trompe"),
        ("Source_litho", 13, None, "RocheNet ou géologue"),
        ("Litho_modele", 18, None, "Prédiction d'origine de RocheNet (ne pas modifier)"),
        ("Confiance_modele", 15, ("num", 0, 1), "Confiance de RocheNet (0 à 1)"),
        ("Validation", 12, "Validation", "à vérifier, validé (modèle juste) ou corrigé (modèle faux)"),
        ("Texture", 13, "Texture", ""),
        ("Granulometrie", 13, "Granulometrie", ""), ("Couleur", 14, None, "Texte libre"),
        ("Alteration_1", 14, "Alteration", "Altération principale"), ("Intensite_1", 11, "Intensite", ""),
        ("Alteration_2", 14, "Alteration", "Altération secondaire"), ("Intensite_2", 11, "Intensite", ""),
        ("Oxydation", 11, "Oxydation", "oxyde, transition, frais"),
        ("Horizon_regolithe", 16, "Horizon_regolithe", "Profil d'altération : cuirasse, latérite, saprolite…"),
        ("Sulfure_1", 13, "Sulfures", "Sulfure principal"), ("Sulfures_pct", 12, ("num", 0, 100), "% volumique total"),
        ("Sulfure_2", 13, "Sulfures", "Sulfure secondaire"),
        ("Type_veine", 16, "Type_veine", "Type de veine dominant"), ("Veines_m", 10, ("num", 0, 200), "Nombre par mètre"),
        ("Veines_pct", 10, ("num", 0, 100), "% volumique de veines"),
        ("Or_visible", 10, None, "oui / non"), ("Commentaire", 30, None, ""),
        ("Geologue", 10, None, "Initiales"), ("Date", 11, None, "jj/mm/aaaa"),
    ],
    "Structures": [
        ("HoleID", 14, None, ""), ("Profondeur", 11, ("num", 0, 5000), "m"),
        ("Type_structure", 15, "Type_structure", ""), ("Alpha", 8, ("num", 0, 90), "Angle avec l'axe, 0 à 90°"),
        ("Beta", 8, ("num", 0, 360), "Depuis la ligne de référence, 0 à 360°"),
        ("Qualite_orientation", 18, "Qualite_orientation", "Fiabilité de la ligne d'orientation"),
        ("Remplissage", 13, "Remplissage", ""), ("Epaisseur_mm", 12, ("num", 0, 100000), "mm"),
        ("Commentaire", 30, None, ""), ("Geologue", 10, None, ""),
    ],
    "Geotechnique": [
        ("HoleID", 14, None, ""), ("From", 8, ("num", 0, 5000), "m"), ("To", 8, ("num", 0, 5000), "m"),
        ("Longueur_foree", 14, ("formule", '=IF(OR(B{r}="",C{r}=""),"",C{r}-B{r})'), "Calculée"),
        ("Longueur_recuperee", 18, ("num", 0, 100), "m"),
        ("Recuperation_pct", 16, ("formule", '=IF(OR(D{r}="",E{r}="",D{r}=0),"",ROUND(100*E{r}/D{r},1))'), "Calculée"),
        ("Pieces_sup_10cm", 15, ("num", 0, 100), "Somme des morceaux ≥ 10 cm (m)"),
        ("RQD_pct", 9, ("formule", '=IF(OR(D{r}="",G{r}="",D{r}=0),"",ROUND(100*G{r}/D{r},0))'), "Calculé"),
        ("Nb_fractures", 12, ("num", 0, 10000), "Fractures naturelles"),
        ("Fractures_par_m", 15, ("formule", '=IF(OR(D{r}="",I{r}="",D{r}=0),"",ROUND(I{r}/D{r},1))'), "Calculé"),
        ("Durete", 8, "Durete", "R0 à R6"),
        ("Degre_alteration", 18, "Degre_alteration", "Altération météorique W1 à W6 (stabilité des talus)"),
        ("Jn", 6, ("num", 0.5, 20), "Q de Barton : nombre de familles de joints (0,5 à 20)"),
        ("Jr", 6, ("num", 0.5, 4), "Q : rugosité des joints (0,5 à 4)"),
        ("Ja", 6, ("num", 0.75, 20), "Q : altération des joints (0,75 à 20)"),
        ("Jw", 6, ("num", 0.05, 1), "Q : venues d'eau (0,05 à 1)"),
        ("SRF", 6, ("num", 0.5, 400), "Q : facteur de contrainte (0,5 à 400)"),
        ("Q", 8, ("formule", '=IF(OR({RQD_pct}{r}="",{Jn}{r}="",{Jr}{r}="",{Ja}{r}="",{Jw}{r}="",{SRF}{r}=""),"",'
                             'ROUND(MAX({RQD_pct}{r},10)/{Jn}{r}*{Jr}{r}/{Ja}{r}*{Jw}{r}/{SRF}{r},2))'), "Calculé"),
        ("Classe_Q", 16, ("formule", '=IF({Q}{r}="","",IF({Q}{r}<0.1,"extrêmement mauvais",IF({Q}{r}<1,"très mauvais",'
                                    'IF({Q}{r}<4,"mauvais",IF({Q}{r}<10,"moyen",IF({Q}{r}<40,"bon","très bon"))))))'),
         "Calculée"),
        ("Eau", 12, "Eau", "État hydrique"),
        ("Commentaire", 30, None, ""),
    ],
    "Echantillons": [
        ("Echantillon", 14, None, "Numéro d'échantillon unique"), ("HoleID", 14, None, ""),
        ("From", 8, ("num", 0, 5000), "m (vide pour un contrôle)"), ("To", 8, ("num", 0, 5000), "m"),
        ("Longueur", 9, ("formule", '=IF(OR(C{r}="",D{r}=""),"",D{r}-C{r})'), "Calculée"),
        ("Type", 13, "Type_echantillon", "echantillon, standard, blanc, duplicata"),
        ("Ref_CRM", 12, None, "Référence du standard"), ("Echantillon_origine", 18, None, "Duplicata : échantillon d'origine"),
        ("Poids_kg", 9, ("num", 0, 100), ""), ("Commentaire", 30, None, ""),
    ],
    "Photos_caisses": [
        ("photo", 22, None, "Nom exact du fichier photo"), ("hole_id", 14, None, ""),
        ("caisse", 8, ("num", 1, 10000), "Numéro de caisse"), ("de", 8, ("num", 0, 5000), "m"),
        ("a", 8, ("num", 0, 5000), "m"), ("n_rangees", 10, ("num", 1, 12), "Rangées dans la caisse"),
        ("Etat", 10, "Etat_photo", "mouillee ou seche"), ("Commentaire", 30, None, ""),
    ],
    "Cartographie": [
        ("Point", 16, None, "Identifiant du levé"), ("Date", 11, None, "jj/mm/aaaa"),
        ("Permis", 14, None, "Permis d'exploration"), ("Prospect", 14, None, "Prospect"),
        ("Type_point", 16, "Type_point", "affleurement, sol, termitière, tranchée, site d'orpaillage…"),
        ("Fosse", 12, None, "Fosse"), ("Banc", 10, None, "Cote ou nom du banc (ex. 250)"),
        ("Niveau", 9, None, "Niveau (ex. N250)"), ("Galerie", 12, None, "Galerie ou recoupe"),
        ("Chainage_m", 11, ("num", 0, 100000), "Distance depuis l'origine de la galerie (m)"),
        ("Paroi", 14, "Paroi", "front, toit, parement…"),
        ("X", 12, ("num", None, None), "Est (m)"), ("Y", 12, ("num", None, None), "Nord (m)"),
        ("Z", 10, ("num", None, None), "Cote (m)"),
        ("Litho", 18, "Lithologie", ""), ("Alteration", 14, "Alteration", ""),
        ("Type_structure", 15, "Type_structure", ""),
        ("Direction_pendage", 14, ("num", 0, 360), "Direction du pendage mesurée à la boussole (°)"),
        ("Pendage", 9, ("num", 0, 90), "Pendage (°)"),
        ("Echantillon", 14, None, "Échantillon de rainure ou de front, si prélevé"),
        ("Eau", 12, "Eau", ""), ("Commentaire", 30, None, ""), ("Geologue", 10, None, "Initiales"),
    ],
}

# colonnes propres a chaque type d'exploitation (les autres colonnes sont communes)
PROPRES = {
    "exploration": {"Collars": ["Permis", "Prospect", "Type_forage", "Cible", "Implantation"],
                    "Log_geologique": ["Horizon_regolithe"],
                    "Geotechnique": ["Degre_alteration"],
                    "Cartographie": ["Permis", "Prospect", "Type_point", "X", "Y", "Z"]},
    "surface": {"Collars": ["Fosse_prospect", "Implantation"],
                "Log_geologique": ["Horizon_regolithe"],
                "Geotechnique": ["Degre_alteration"],
                "Cartographie": ["Fosse", "Banc", "X", "Y", "Z"]},
    "souterrain": {"Collars": ["Niveau", "Galerie", "Chambre_forage", "Position_collet", "Direction_sondage"],
                   "Geotechnique": ["Jn", "Jr", "Ja", "Jw", "SRF", "Q", "Classe_Q"],
                   "Cartographie": ["Niveau", "Galerie", "Chainage_m", "Paroi"]},
}
AIDES = {
    "exploration": {("Collars", "Z"): "Altitude du collet (m, GPS ou DGPS)",
                    ("Collars", "Inclinaison"): "Négative : −60 = sondage descendant (−90 = vertical)",
                    ("Deviation", "Inclinaison"): "Négative : −60 = descend",
                    ("Cartographie", "Point"): "Identifiant du point (ex. PN-T-001)",
                    ("Cartographie", "Echantillon"): "Numéro de l'échantillon prélevé (roche, sol, termitière…)"},
    "surface": {("Collars", "Z"): "Altitude du collet (m)",
                ("Collars", "Inclinaison"): "Négative : −60 = sondage descendant (−90 = vertical)",
                ("Deviation", "Inclinaison"): "Négative : −60 = descend",
                ("Cartographie", "Point"): "Identifiant du levé de banc (ex. F1-B250-001)"},
    "souterrain": {("Collars", "Z"): "Cote du collet (m), levée par le topographe",
                   ("Collars", "Inclinaison"): "−60 = descend, 0 = horizontal, +30 = remonte",
                   ("Deviation", "Inclinaison"): "−60 = descend, +30 = remonte",
                   ("Cartographie", "Point"): "Identifiant du levé de galerie (ex. N250-G2-001)"},
}
NOMS_FEUILLES = {"surface": {"Cartographie": "Levés de fosse"}, "souterrain": {"Cartographie": "Levés de galerie"},
                 "exploration": {"Cartographie": "Levés d'exploration"}}
TYPES = ["exploration", "surface", "souterrain"]


def en_surface(type_mine):
    """Sondages depuis la surface (exploration ou ciel ouvert)."""
    return type_mine in ("surface", "exploration")


def feuilles(type_mine="surface"):
    """Feuilles et colonnes a afficher pour un type d'exploitation ('surface' ou 'souterrain')."""
    out = {}
    for nom, cols in FEUILLES.items():
        cache = {c for t in TYPES if t != type_mine for c in PROPRES[t].get(nom, [])} - set(PROPRES[type_mine].get(nom, []))
        out[nom] = [(c, l, r, AIDES[type_mine].get((nom, c), a)) for c, l, r, a in cols if c not in cache]
    return out


def nom_feuille(nom, type_mine="surface"):
    return NOMS_FEUILLES.get(type_mine, {}).get(nom, nom.replace("_", " "))

EXEMPLES = {
    "Collars": {"HoleID": "EXEMPLE-01", "Site": "MON_SITE", "Type_sondage": "surface", "X": 812450.0, "Y": 1438210.0,
                "Z": 152.0, "Fosse_prospect": "Fosse principale", "Implantation": "DGPS", "Azimut": 100,
                "Inclinaison": -55, "Profondeur_finale": 250.0, "Diametre": "NQ", "Date_debut": "12/03/2026",
                "Date_fin": "20/03/2026", "Foreuse": "Foraco", "Geologue": "FN"},
    "Deviation": ["EXEMPLE-01", 50.0, 101.5, -54.2, "VRAI", 2026, "gyro"],
    "Log_geologique": ["EXEMPLE-01", 45.2, 47.0, None, "quartz_filonien", "RocheNet", "quartz_filonien", 0.86, "validé", "filonienne", "grossiere", "blanc laiteux",
                       "silicification", "forte", "sericite", "moyenne", "frais", "roche fraîche", "pyrite", 3.0, "arsenopyrite",
                       "quartz-sulfures", 8, 40, "non", "Veine à pyrite en bordure", "FN", "21/03/2026"],
    "Structures": ["EXEMPLE-01", 45.3, "veine", 35, 210, "bonne", "quartz", 120, "Éponte nette", "FN"],
    "Geotechnique": {"HoleID": "EXEMPLE-01", "From": 45.0, "To": 48.0, "Longueur_recuperee": 2.9,
                     "Pieces_sup_10cm": 2.4, "Nb_fractures": 6, "Durete": "R4", "Degre_alteration": "W1 frais",
                     "Jn": 4, "Jr": 1.5, "Ja": 1, "Jw": 1, "SRF": 1, "Eau": "sec"},
    "Echantillons": ["EXEMPLE-0001", "EXEMPLE-01", 45.2, 46.0, None, "echantillon", "", "", 3.1, ""],
    "Photos_caisses": ["EXEMPLE-01_C10.jpg", "EXEMPLE-01", 10, 45.0, 50.0, 5, "mouillee", ""],
    "Cartographie": {"Point": "EXEMPLE-001", "Date": "22/03/2026", "Fosse": "Fosse principale", "Banc": "250",
                     "X": 812460.0, "Y": 1438230.0, "Z": 250.0, "Litho": "quartz_filonien",
                     "Alteration": "silicification", "Type_structure": "veine", "Direction_pendage": 135,
                     "Pendage": 65, "Echantillon": "EXEMPLE-R01", "Eau": "sec", "Commentaire": "Veine de 40 cm",
                     "Geologue": "FN"},
}
EXEMPLES_EXPLORATION = {
    "Collars": {"Permis": "PERMIS-01", "Prospect": "Prospect Nord", "Type_forage": "DD (carotté)",
                "Cible": "Anomalie Au en sol + couloir de cisaillement", "Implantation": "GPS", "Inclinaison": -60,
                "Profondeur_finale": 120.0, "Z": 165.0},
    "Cartographie": {"Point": "EXEMPLE-001", "Permis": "PERMIS-01", "Prospect": "Prospect Nord",
                     "Type_point": "site d'orpaillage", "X": 811900.0, "Y": 1439050.0, "Z": 171.0,
                     "Litho": "quartz_filonien", "Echantillon": "EXEMPLE-R01",
                     "Commentaire": "Puits d'orpailleurs sur veine de quartz"},
}
EXEMPLES_SOUTERRAIN = {
    "Collars": {"Type_sondage": "souterrain", "Z": -98.0, "Niveau": "N250", "Galerie": "G2 nord",
                "Chambre_forage": "CF-12", "Position_collet": "parement droit", "Direction_sondage": "remontant",
                "Inclinaison": 35, "Profondeur_finale": 120.0},
    "Cartographie": {"Point": "EXEMPLE-001", "Niveau": "N250", "Galerie": "G2 nord", "Chainage_m": 84.0,
                     "Paroi": "front"},
}


def exemple(nom, type_mine="surface"):
    """Ligne d'exemple d'une feuille, dans l'ordre des colonnes affichees."""
    cols = [c[0] for c in feuilles(type_mine)[nom]]
    ex = EXEMPLES[nom]
    if not isinstance(ex, dict):
        ex = dict(zip([c[0] for c in FEUILLES[nom]], ex))
    if type_mine == "souterrain":
        ex = {**ex, **EXEMPLES_SOUTERRAIN.get(nom, {})}
    elif type_mine == "exploration":
        ex = {**ex, **EXEMPLES_EXPLORATION.get(nom, {})}
    return [ex.get(c) for c in cols]

POLICE = "Arial"
F_ENTETE = PatternFill("solid", fgColor="1F4E5A")
F_SAISIE = PatternFill("solid", fgColor="FFF9DB")
F_CALCUL = PatternFill("solid", fgColor="E8EEF0")
F_EXEMPLE = PatternFill("solid", fgColor="EDEDED")
BORD = Border(bottom=Side(style="thin", color="B7C4C8"))


def creer_classeur(site="", geologue="", type_mine="surface"):
    """Classeur de saisie (bytes .xlsx). type_mine : 'surface' ou 'souterrain' (pre-remplit le collar d'exemple)."""
    wb = Workbook()
    lis = wb.active
    lis.title = "Lisez-moi"
    codes = wb.create_sheet("Codes")
    # --- feuille Codes (listes deroulantes)
    plages = {}
    for j, (nom, valeurs) in enumerate(CODES.items(), start=1):
        col = get_column_letter(j)
        c = codes.cell(row=1, column=j, value=nom)
        c.font = Font(name=POLICE, bold=True, color="FFFFFF"); c.fill = F_ENTETE
        for i, v in enumerate(valeurs, start=2):
            codes.cell(row=i, column=j, value=v).font = Font(name=POLICE)
        codes.column_dimensions[col].width = max(14, len(nom) + 4)
        plages[nom] = f"=Codes!${col}$2:${col}${len(valeurs) + 1}"
    codes.freeze_panes = "A2"
    # --- feuilles de saisie
    for nom_f, colonnes in feuilles(type_mine).items():
        ws = wb.create_sheet(nom_f)
        noms_c = [c[0] for c in colonnes]
        lettres = {c: get_column_letter(i) for i, c in enumerate(noms_c, start=1)}
        ex = exemple(nom_f, type_mine)
        if nom_f == "Collars":
            ex[noms_c.index("Site")] = site or ex[noms_c.index("Site")]
            ex[noms_c.index("Geologue")] = geologue or ex[noms_c.index("Geologue")]
        for j, (col, larg, regle, aide) in enumerate(colonnes, start=1):
            lettre = get_column_letter(j)
            c = ws.cell(row=1, column=j, value=col)
            c.font = Font(name=POLICE, bold=True, color="FFFFFF"); c.fill = F_ENTETE
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            if aide:
                c.comment = Comment(aide, "RocheNet")
            ws.column_dimensions[lettre].width = larg
            formule = isinstance(regle, tuple) and regle[0] == "formule"
            for r in range(2, N_LIGNES + 2):
                cell = ws.cell(row=r, column=j)
                cell.font = Font(name=POLICE, italic=(r == 2), color="666666" if r == 2 else "000000")
                cell.fill = F_EXEMPLE if r == 2 else (F_CALCUL if formule else F_SAISIE)
                cell.border = BORD
                if formule:
                    cell.value = regle[1].format(r=r, **lettres)
                elif r == 2 and ex[j - 1] is not None:
                    cell.value = ex[j - 1]
            if isinstance(regle, str):
                dv = DataValidation(type="list", formula1=plages[regle], allow_blank=True, showErrorMessage=True,
                                    errorTitle="Code inconnu", error=f"Choisissez une valeur de la liste {regle}.")
                dv.add(f"{lettre}2:{lettre}{N_LIGNES + 1}"); ws.add_data_validation(dv)
            elif isinstance(regle, tuple) and regle[0] == "num":
                lo, hi = regle[1], regle[2]
                if lo is None:
                    dv = DataValidation(type="decimal", operator="between", formula1="-1E+12", formula2="1E+12",
                                        allow_blank=True, showErrorMessage=True, error="Nombre attendu.")
                else:
                    dv = DataValidation(type="decimal", operator="between", formula1=str(lo), formula2=str(hi),
                                        allow_blank=True, showErrorMessage=True, errorTitle="Valeur hors limites",
                                        error=f"{col} doit être compris entre {lo} et {hi}.")
                dv.add(f"{lettre}2:{lettre}{N_LIGNES + 1}"); ws.add_data_validation(dv)
        # To > From
        noms = [c[0] for c in colonnes]
        if "From" in noms and "To" in noms:
            lf, lt = get_column_letter(noms.index("From") + 1), get_column_letter(noms.index("To") + 1)
            dv = DataValidation(type="custom", formula1=f"{lt}2>{lf}2", allow_blank=True, showErrorMessage=True,
                                errorTitle="Intervalle", error="To doit être supérieur à From.")
            dv.add(f"{lt}2:{lt}{N_LIGNES + 1}"); ws.add_data_validation(dv)
        ws.freeze_panes = "B2"
        ws.row_dimensions[1].height = 30
    # --- feuille Lisez-moi
    lignes = [
        ("Fiches de saisie RocheNet", True),
        (f"Site : {site or '…'}    Géologue : {geologue or '…'}    Type de projet : {type_mine}", False),
        ("", False),
        ("Comment remplir", True),
        ("• Cellules jaunes : à remplir. Cellules bleu-gris : calculées automatiquement, ne pas modifier.", False),
        ("• Ligne 2 (grise, en italique) : exemple. Remplacez-la ou laissez-la : tout HoleID commençant par EXEMPLE est ignoré à l'import.", False),
        ("• Les listes déroulantes viennent de la feuille Codes : ajoutez-y vos propres codes si besoin (en bas de la colonne, puis élargir la plage de validation).", False),
        ("• Profondeurs en mètres, avec la virgule décimale d'Excel. Un intervalle : From < To, sans chevauchement dans un même sondage.", False),
        (("• Mine à ciel ouvert : sondages depuis la surface (inclinaison négative, −60 = descendant). Indiquez la fosse "
          "ou le prospect, le profil d'altération (cuirasse, latérite, saprolite…) et le degré d'altération W1–W6 "
          "pour les talus. Feuille « Cartographie » = levés de bancs.") if type_mine == "surface" else
         ("• Exploration : sondages de reconnaissance depuis la surface (inclinaison négative). Indiquez le permis, le "
          "prospect, le type de forage (DD, RC, aircore, RAB) et la cible testée ; profil d'altération (cuirasse, "
          "latérite, saprolite…). Feuille « Cartographie » = levés d'exploration : affleurements, sols, termitières, "
          "tranchées, puits, sites d'orpaillage.") if type_mine == "exploration" else
         ("• Mine souterraine : indiquez niveau, galerie, chambre de forage et paroi du collet. Inclinaison : −60 = "
          "descendant, 0 = horizontal, +30 = remontant. Géotechnique : paramètres Q de Barton (Jn, Jr, Ja, Jw, SRF), "
          "Q et sa classe sont calculés. Feuille « Cartographie » = levés de galerie (front, toit, parements)."), False),
        ("• Alpha : angle entre la structure et l'axe de la carotte (0–90°). Bêta : mesuré depuis la ligne de référence du site (0–360°).", False),
        ("", False),
        ("Feuilles", True),
        ("Collars : position et orientation au collet de chaque sondage.", False),
        ("Deviation : stations de survey (azimut, inclinaison, type d'azimut, année).", False),
        ("Log_geologique : log par intervalle (lithologie, texture, altérations, oxydation, sulfures, veines).", False),
        ("Structures : mesures alpha / bêta sur carotte orientée.", False),
        ("Geotechnique : récupération, RQD, fréquence de fractures, dureté.", False),
        ("Echantillons : bordereau d'échantillonnage et contrôles QA/QC.", False),
        ("Photos_caisses : une ligne par photo de caisse, pour relier les photos aux profondeurs.", False),
        ("Cartographie : levés " + {"surface": "de bancs dans la fosse", "souterrain": "de galerie (front, toit, parements)",
                                    "exploration": "d'exploration (affleurements, sols, termitières, tranchées, orpaillage)"}[type_mine]
         + " : lithologie, structures (direction de pendage / pendage), échantillons.", False),
        ("", False),
        ("Après la saisie : importez le classeur dans le tableau de bord RocheNet, page « Saisie de terrain ».", True),
        ("Il contrôle les données (chevauchements, trous, codes inconnus, sondages sans collar…) puis les envoie aux formats de RocheNet.", False),
    ]
    for i, (t, gras) in enumerate(lignes, start=1):
        c = lis.cell(row=i, column=1, value=t)
        c.font = Font(name=POLICE, bold=gras, size=14 if i == 1 else 11, color="1F4E5A" if gras else "000000")
    lis.column_dimensions["A"].width = 130
    wb.move_sheet("Codes", offset=len(wb.sheetnames))
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# ------------------------------------------------------------------------------------------- import
def lire_classeur(fichier):
    """Lit le classeur rempli : {feuille: DataFrame}, sans les lignes d'exemple ni les lignes vides."""
    xl = pd.ExcelFile(fichier)
    tables = {}
    for nom in FEUILLES:
        if nom not in xl.sheet_names:
            continue
        df = xl.parse(nom)
        df = df.dropna(how="all")
        cle = cle_feuille(nom)
        if cle in df:
            df = df[df[cle].notna() & (df[cle].astype(str).str.strip() != "")]
            df = df[~df[cle].astype(str).str.upper().str.startswith(EXEMPLE)]
        for c in ("HoleID", "hole_id"):
            if c in df:
                df[c] = df[c].astype(str).str.strip()
        tables[nom] = df.reset_index(drop=True)
    return tables


def cle_feuille(nom):
    return {"Photos_caisses": "photo", "Echantillons": "Echantillon", "Cartographie": "Point"}.get(nom, "HoleID")


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def controler(tables, type_mine=None):
    """Anomalies : DataFrame (niveau, feuille, ligne Excel, sondage, message).
    type_mine ('surface' / 'souterrain') ajoute les controles propres au type d'exploitation."""
    A = []

    def ajout(niv, f, i, h, msg):
        A.append({"Niveau": niv, "Feuille": f, "Ligne": (int(i) + 2) if i is not None else "", "Sondage": h, "Message": msg})

    col = tables.get("Collars", pd.DataFrame())
    trous = set(col["HoleID"]) if "HoleID" in col else set()
    prof_fin = dict(zip(col["HoleID"], _num(col["Profondeur_finale"]))) if len(col) else {}
    if len(col):
        for h in col["HoleID"][col["HoleID"].duplicated()]:
            ajout("erreur", "Collars", None, h, "HoleID en double dans les collars.")
        for i, r in col.iterrows():
            if pd.isna(_num(pd.Series([r.get("Inclinaison")]))[0]):
                ajout("avertissement", "Collars", i, r["HoleID"], "Inclinaison manquante.")
            inc = _num(pd.Series([r.get("Inclinaison")]))[0]
            typ = str(r.get("Type_sondage", "")).strip()
            if (typ == "surface" or (en_surface(type_mine) and typ in ("", "nan"))) and inc > 0:
                ajout("erreur" if en_surface(type_mine) else "avertissement", "Collars", i, r["HoleID"],
                      "Sondage de surface avec une inclinaison positive (remontant) : impossible depuis la surface, vérifier le signe.")
            if type_mine == "exploration":
                for c in ("Prospect", "Type_forage"):
                    if c in r and (pd.isna(r[c]) or str(r[c]).strip() in ("", "nan")):
                        ajout("avertissement", "Collars", i, r["HoleID"], f"{c} non renseigné.")
            if en_surface(type_mine) and pd.isna(_num(pd.Series([r.get("Z")]))[0]):
                ajout("avertissement", "Collars", i, r["HoleID"], "Altitude du collet (Z) manquante.")
            if type_mine == "souterrain":
                for c in ("Niveau", "Galerie"):
                    if c in r and (pd.isna(r[c]) or str(r[c]).strip() in ("", "nan")):
                        ajout("avertissement", "Collars", i, r["HoleID"], f"{c} non renseigné(e) : position du collet en galerie inconnue.")
                dsen = str(r.get("Direction_sondage", "")).strip()
                if not np.isnan(inc) and dsen in CODES["Direction_sondage"]:
                    attendu = "remontant" if inc > 5 else ("descendant" if inc < -5 else "horizontal")
                    if dsen != attendu:
                        ajout("avertissement", "Collars", i, r["HoleID"],
                              f"Direction « {dsen} » mais inclinaison {inc:g}° ({attendu}) : vérifier le signe "
                              "(convention −60 = descend).")
    autres = [n for n, d in tables.items() if n != "Collars" and len(d)]
    if not trous and autres:
        ajout("avertissement", "Collars", None, "", "Aucun collar saisi : position et orientation des sondages inconnues.")
    for nom, df in tables.items():
        if df.empty:
            continue
        hcol = "hole_id" if nom == "Photos_caisses" else ("Point" if nom == "Cartographie" else "HoleID")
        if hcol in df and trous and nom != "Cartographie":
            for h in sorted(set(df[hcol]) - trous):
                ajout("avertissement", nom, None, h, "Sondage absent de la feuille Collars.")
        # codes inconnus
        for (c, _, regle, _) in FEUILLES.get(nom, []):
            if isinstance(regle, str) and c in df:
                v = df[c].dropna().astype(str).str.strip()
                for i in v[~v.isin(CODES[regle])].index:
                    ajout("avertissement", nom, i, df.loc[i, hcol] if hcol in df else "", f"Code inconnu « {df.loc[i, c]} » dans {c}.")
        # intervalles
        dcol, acol = ("de", "a") if nom == "Photos_caisses" else ("From", "To")
        if dcol in df and acol in df:
            d0, d1 = _num(df[dcol]), _num(df[acol])
            sans = d0.isna() | d1.isna()
            if nom == "Echantillons" and "Type" in df:
                sans &= df["Type"].astype(str).isin(["echantillon", "duplicata", "nan"])
            for i in df.index[sans]:
                ajout("erreur", nom, i, df.loc[i, hcol], "From ou To manquant.")
            for i in df.index[(d1 <= d0)]:
                ajout("erreur", nom, i, df.loc[i, hcol], f"To ({df.loc[i, acol]}) doit être supérieur à From ({df.loc[i, dcol]}).")
            if nom in ("Log_geologique", "Geotechnique", "Echantillons", "Photos_caisses"):
                ok = ~(d0.isna() | d1.isna())
                if nom == "Echantillons" and "Type" in df:
                    ok &= df["Type"].astype(str) != "duplicata"
                for h, g in df[ok].assign(_d0=d0, _d1=d1).groupby(hcol):
                    g = g.sort_values("_d0")
                    prec = None
                    for i, r in g.iterrows():
                        if prec is not None:
                            if r["_d0"] < prec["_d1"] - 1e-6:
                                ajout("erreur", nom, i, h, f"Chevauchement avec l'intervalle précédent ({prec['_d0']:g}–{prec['_d1']:g} m).")
                            elif nom in ("Log_geologique", "Geotechnique") and r["_d0"] > prec["_d1"] + 1e-6:
                                ajout("avertissement", nom, i, h, f"Trou dans le log entre {prec['_d1']:g} et {r['_d0']:g} m.")
                        prec = r
                    pf = prof_fin.get(h)
                    if pf is not None and not np.isnan(pf) and g["_d1"].max() > pf + 1e-6:
                        ajout("avertissement", nom, None, h, f"Profondeur {g['_d1'].max():g} m au-delà de la profondeur finale ({pf:g} m).")
    lgc = tables.get("Log_geologique", pd.DataFrame())
    if len(lgc) and "Source_litho" in lgc:
        pred = lgc["Source_litho"].astype(str).str.lower().eq("rochenet")
        nv = pred & ~lgc["Validation"].astype(str).isin(["validé", "corrigé"])
        if nv.any():
            ajout("avertissement", "Log_geologique", None, "",
                  f"{int(nv.sum())} intervalle(s) prédit(s) par RocheNet pas encore vérifié(s) : ils seront exclus "
                  "des étiquettes d'entraînement (logs.csv) jusqu'à validation.")
    st = tables.get("Structures", pd.DataFrame())
    if len(st):
        for i in st.index[_num(st["Alpha"]).isna() | _num(st["Beta"]).isna()]:
            ajout("avertissement", "Structures", i, st.loc[i, "HoleID"], "Alpha ou bêta manquant : la mesure ne sera pas orientée.")
        dev = tables.get("Deviation", pd.DataFrame())
        sans = sorted(set(st["HoleID"]) - set(dev["HoleID"] if len(dev) else []))
        for h in sans:
            ajout("erreur", "Structures", None, h, "Mesures structurales sans déviation : orientation impossible.")
    geo = tables.get("Geotechnique", pd.DataFrame())
    if type_mine == "souterrain" and len(geo) and "Jn" in geo:
        manque = geo[["Jn", "Jr", "Ja", "Jw", "SRF"]].apply(_num).isna().any(axis=1)
        if manque.any():
            ajout("avertissement", "Geotechnique", None, "",
                  f"{int(manque.sum())} intervalle(s) sans tous les paramètres Q (Jn, Jr, Ja, Jw, SRF) : Q non calculé.")
    ca = tables.get("Cartographie", pd.DataFrame())
    if len(ca):
        for i in ca.index[ca["Type_structure"].notna() & (_num(ca["Pendage"]).isna() | _num(ca["Direction_pendage"]).isna())]:
            ajout("avertissement", "Cartographie", i, ca.loc[i, "Point"], "Structure sans direction de pendage ou pendage.")
        if type_mine == "souterrain":
            for i in ca.index[ca["Galerie"].isna() | (ca["Galerie"].astype(str).str.strip().isin(["", "nan"]))]:
                ajout("avertissement", "Cartographie", i, ca.loc[i, "Point"], "Levé sans galerie.")
        if type_mine == "exploration":
            for i in ca.index[ca["Type_point"].isna() | (ca["Type_point"].astype(str).str.strip().isin(["", "nan"]))]:
                ajout("avertissement", "Cartographie", i, ca.loc[i, "Point"], "Type de point non renseigné (affleurement, sol…).")
            for i in ca.index[_num(ca["X"]).isna() | _num(ca["Y"]).isna()]:
                ajout("avertissement", "Cartographie", i, ca.loc[i, "Point"], "Coordonnées X / Y manquantes.")
        if type_mine == "surface":
            for i in ca.index[ca["Banc"].isna() | (ca["Banc"].astype(str).str.strip().isin(["", "nan"]))]:
                ajout("avertissement", "Cartographie", i, ca.loc[i, "Point"], "Levé sans banc.")
    ec = tables.get("Echantillons", pd.DataFrame())
    if len(ec):
        for e in ec["Echantillon"][ec["Echantillon"].duplicated()]:
            ajout("erreur", "Echantillons", None, "", f"Numéro d'échantillon en double : {e}.")
        lg = _num(ec["To"]) - _num(ec["From"])
        for i in ec.index[lg > 3]:
            ajout("avertissement", "Echantillons", i, ec.loc[i, "HoleID"], f"Échantillon long ({lg[i]:g} m).")
    return pd.DataFrame(A, columns=["Niveau", "Feuille", "Ligne", "Sondage", "Message"])


def resume(tables):
    lg = tables.get("Log_geologique", pd.DataFrame())
    m = float((_num(lg["To"]) - _num(lg["From"])).sum()) if len(lg) else 0.0
    return {"Sondages (collars)": len(tables.get("Collars", [])), "Mètres loggés": round(m, 1),
            "Intervalles loggés": len(lg), "Mesures structurales": len(tables.get("Structures", [])),
            "Échantillons": len(tables.get("Echantillons", [])), "Photos de caisses": len(tables.get("Photos_caisses", [])),
            "Levés de cartographie": len(tables.get("Cartographie", []))}


# ------------------------------------------------------------------------------------------- export
def exporter_rochenet(tables, site, dossier_jeu, type_mine="surface", racine="."):
    """Ecrit les fichiers aux formats RocheNet. Retourne la liste des fichiers ecrits."""
    racine = Path(racine)
    jeu = racine / dossier_jeu
    jeu.mkdir(parents=True, exist_ok=True)
    ecrits = []
    lg = tables.get("Log_geologique", pd.DataFrame())
    if len(lg):
        if "Source_litho" in lg:   # etiquettes d'entrainement : jamais une prediction non verifiee
            pred = lg["Source_litho"].astype(str).str.lower().eq("rochenet")
            lg = lg[~pred | lg["Validation"].astype(str).isin(["validé", "corrigé"])]
        alt = lg[["Alteration_1", "Alteration_2"]].apply(
            lambda r: ";".join(dict.fromkeys(str(x).strip() for x in r if pd.notna(x) and str(x).strip())) or "aucune", axis=1)
        logs = pd.DataFrame({"hole_id": lg["HoleID"], "de": _num(lg["From"]), "a": _num(lg["To"]),
                             "litho": lg["Litho"].astype(str).str.strip().str.lower().replace("nan", np.nan),
                             "alteration": alt, "sulf_pct": _num(lg["Sulfures_pct"]), "veines_m": _num(lg["Veines_m"]),
                             "oxydation": lg["Oxydation"]})
        logs.to_csv(jeu / "logs.csv", index=False); ecrits.append(jeu / "logs.csv")
        tables["Log_geologique"].to_csv(jeu / "log_geologique_complet.csv", index=False)
        ecrits.append(jeu / "log_geologique_complet.csv")
    ph = tables.get("Photos_caisses", pd.DataFrame())
    if len(ph):
        ph[["photo", "hole_id", "caisse", "de", "a", "n_rangees"]].to_csv(jeu / "caisses.csv", index=False)
        ecrits.append(jeu / "caisses.csv")
        (jeu / "photos_caisses").mkdir(exist_ok=True)
    for nom, f in [("Collars", "collars.csv"), ("Geotechnique", "geotechnique.csv"), ("Echantillons", "echantillons.csv"),
                   ("Cartographie", "cartographie.csv")]:
        if len(tables.get(nom, [])):
            tables[nom].to_csv(jeu / f, index=False); ecrits.append(jeu / f)
    st, dev = tables.get("Structures", pd.DataFrame()), tables.get("Deviation", pd.DataFrame())
    if len(st) and len(dev):
        import sites
        sites.initialiser()
        if site.upper() not in set(sites.lister_sites()["Site"]):
            sites.ajouter_site(site, inclinaison="negatif_vers_bas",
                               commentaire=f"Créé depuis les fiches de terrain ({type_mine})")
        d = sites.DOSSIER_DONNEES / site.upper()
        d.mkdir(parents=True, exist_ok=True)
        st2 = st.dropna(subset=["Alpha", "Beta"])
        pd.DataFrame({"HoleID": st2["HoleID"], "Profondeur": _num(st2["Profondeur"]), "Alpha": _num(st2["Alpha"]),
                      "Beta": _num(st2["Beta"]), "Type": st2["Type_structure"],
                      "Qualite": st2.get("Qualite_orientation")}).to_csv(
            d / "mesures_structurales.csv", sep=";", decimal=",", index=False)
        pd.DataFrame({"HoleID": dev["HoleID"], "Profondeur": _num(dev["Profondeur"]), "Azimut": _num(dev["Azimut"]),
                      "Inclinaison": _num(dev["Inclinaison"]), "Type_azimut": dev.get("Type_azimut"),
                      "Annee": dev.get("Annee")}).to_csv(d / "deviation.csv", sep=";", decimal=",", index=False)
        ecrits += [d / "mesures_structurales.csv", d / "deviation.csv"]
    return ecrits


# ------------------------------------------------------------------------------------------- saisie dans le tableau de bord
DOSSIER_SAISIE = Path("saisie_terrain")


def colonnes(feuille):
    return [c[0] for c in FEUILLES[feuille]]


def table_vide(feuille):
    return pd.DataFrame({c: pd.Series(dtype="object") for c in colonnes(feuille)})


def calculer_colonnes(feuille, df):
    """Recalcule les colonnes calculees (equivalent des formules du classeur)."""
    df = df.copy()
    n = lambda c: _num(df[c]) if c in df else pd.Series(np.nan, index=df.index)
    if feuille == "Log_geologique":
        df["Longueur"] = (n("To") - n("From")).round(2)
    elif feuille == "Echantillons":
        df["Longueur"] = (n("To") - n("From")).round(2)
    elif feuille == "Geotechnique":
        L = n("To") - n("From")
        df["Longueur_foree"] = L.round(2)
        df["Recuperation_pct"] = (100 * n("Longueur_recuperee") / L.where(L > 0)).round(1)
        df["RQD_pct"] = (100 * n("Pieces_sup_10cm") / L.where(L > 0)).round(0)
        df["Fractures_par_m"] = (n("Nb_fractures") / L.where(L > 0)).round(1)
        q = (df["RQD_pct"].clip(lower=10) / n("Jn") * n("Jr") / n("Ja") * n("Jw") / n("SRF")).round(2)
        df["Q"] = q
        df["Classe_Q"] = pd.cut(q, [0, 0.1, 1, 4, 10, 40, np.inf], right=False,
                                labels=["extrêmement mauvais", "très mauvais", "mauvais", "moyen", "bon", "très bon"]
                                ).astype(object).where(q.notna(), None)
    return df


def charger_saisie(site, racine="."):
    """Tables deja saisies pour un site (dossier saisie_terrain/<SITE>/)."""
    d = Path(racine) / DOSSIER_SAISIE / site.upper()
    tables = {}
    for f in FEUILLES:
        p = d / f"{f}.csv"
        tables[f] = pd.read_csv(p, dtype=str).reindex(columns=colonnes(f)) if p.exists() else table_vide(f)
    return tables


def enregistrer_feuille(site, feuille, df, racine="."):
    d = Path(racine) / DOSSIER_SAISIE / site.upper()
    d.mkdir(parents=True, exist_ok=True)
    df = calculer_colonnes(feuille, df.dropna(how="all")).reindex(columns=colonnes(feuille))
    df.to_csv(d / f"{feuille}.csv", index=False)
    return d / f"{feuille}.csv"


def tables_pour_controle(tables):
    """Meme preparation que lire_classeur (lignes vides et exemples retires, types numeriques)."""
    out = {}
    for nom, df in tables.items():
        df = calculer_colonnes(nom, df.dropna(how="all"))
        cle = cle_feuille(nom)
        if cle in df:
            df = df[df[cle].notna() & (df[cle].astype(str).str.strip() != "")]
            df = df[~df[cle].astype(str).str.upper().str.startswith(EXEMPLE)]
        for c, _, regle, _ in FEUILLES[nom]:
            if isinstance(regle, tuple) and regle[0] == "num" and c in df:
                df[c] = _num(df[c])
        for c in ("HoleID", "hole_id"):
            if c in df:
                df[c] = df[c].astype(str).str.strip()
        out[nom] = df.reset_index(drop=True)
    return out


def tables_vers_classeur(tables, site="", geologue="", type_mine="surface"):
    """Classeur de saisie pre-rempli avec les donnees (a partir de la ligne 3, apres l'exemple)."""
    wb = load_workbook(io.BytesIO(creer_classeur(site, geologue, type_mine)))
    for nom, df in tables.items():
        if nom not in wb.sheetnames or df.empty:
            continue
        ws = wb[nom]
        cols_f = feuilles(type_mine)[nom]
        regles = {c: r for c, _, r, _ in cols_f}
        for i, (_, ligne) in enumerate(df.iterrows()):
            for j, c in enumerate([x[0] for x in cols_f], start=1):
                if isinstance(regles[c], tuple) and regles[c][0] == "formule":
                    continue
                v = ligne.get(c)
                if v is None or (isinstance(v, float) and np.isnan(v)) or str(v) == "nan":
                    continue
                if isinstance(regles[c], tuple):
                    try:
                        v = float(str(v).replace(",", "."))
                    except ValueError:
                        pass
                ws.cell(row=3 + i, column=j, value=v)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()



def prelog_depuis_rochenet(lith, site, racine=".", remplacer=True):
    """Pre-logging : ecrit le log lithologique predit dans la saisie (Log_geologique), a valider par le geologue.
    Les intervalles deja presents pour ce sondage sont remplaces (sauf ceux deja valides ou corriges)."""
    d = Path(racine) / DOSSIER_SAISIE / site.upper()
    p = d / "Log_geologique.csv"
    ancien = pd.read_csv(p, dtype=str) if p.exists() else table_vide("Log_geologique")
    ancien = ancien.reindex(columns=colonnes("Log_geologique"))
    hole = str(lith["HoleID"].iloc[0])
    garder = ancien[(ancien["HoleID"] != hole) | ancien["Validation"].isin(["validé", "corrigé"])]
    deja = garder[garder["HoleID"] == hole]
    lignes = []
    for _, r in lith.iterrows():
        if len(deja) and ((_num(deja["From"]) < r["To"]) & (_num(deja["To"]) > r["From"])).any():
            continue                                  # intervalle deja verifie : on n'y touche pas
        alts = [x for x in str(r.get("Alteration_pred", "")).split(";") if x and x != "aucune"]
        lignes.append({"HoleID": hole, "From": r["From"], "To": r["To"], "Litho": r["Litho_pred"],
                       "Source_litho": "RocheNet", "Litho_modele": r["Litho_pred"],
                       "Confiance_modele": round(float(r["Confiance"]), 2),
                       "Validation": "à vérifier",
                       "Alteration_1": alts[0] if alts else None, "Alteration_2": alts[1] if len(alts) > 1 else None,
                       "Oxydation": r.get("Oxydation_pred"), "Sulfures_pct": r.get("Sulf_pct_pred"),
                       "Veines_m": r.get("Veines_m_pred"),
                       "Commentaire": f"Pré-logging RocheNet, RQD estimé {r.get('RQD_est_pct', '')} %"})
    nouveau = pd.concat([garder, pd.DataFrame(lignes)], ignore_index=True)
    nouveau["_d"] = _num(nouveau["From"])
    nouveau = nouveau.sort_values(["HoleID", "_d"]).drop(columns="_d")
    enregistrer_feuille(site, "Log_geologique", nouveau, racine)
    return len(lignes)



def evaluer_rochenet(lg):
    """Evaluation de RocheNet a partir des verifications du geologue (feuille Log_geologique).
    Retourne (indicateurs, matrice de confusion en metres, detail par niveau de confiance, tableau par sondage)."""
    if lg is None or lg.empty or "Litho_modele" not in lg:
        return None
    d = lg[lg["Validation"].astype(str).isin(["validé", "corrigé"]) & lg["Litho_modele"].notna()].copy()
    if d.empty:
        return None
    d["m"] = (_num(d["To"]) - _num(d["From"])).clip(lower=0)
    d["juste"] = d["Litho"].astype(str).str.strip().str.lower() == d["Litho_modele"].astype(str).str.strip().str.lower()
    tot = d["m"].sum()
    ind = {"Intervalles vérifiés": len(d), "Mètres vérifiés": round(float(tot), 1),
           "Exactitude (en mètres)": float(d.loc[d["juste"], "m"].sum() / tot) if tot else float("nan"),
           "Exactitude (en intervalles)": float(d["juste"].mean()),
           "Restant à vérifier": int((lg["Validation"].astype(str) == "à vérifier").sum())}
    conf = pd.pivot_table(d, index="Litho", columns="Litho_modele", values="m", aggfunc="sum", fill_value=0).round(1)
    conf.index.name, conf.columns.name = "Géologue (vrai)", "RocheNet (prédit)"
    c = _num(d["Confiance_modele"])
    d["Classe_confiance"] = pd.cut(c, [0, 0.5, 0.7, 0.9, 1.0001], labels=["< 50 %", "50–70 %", "70–90 %", "≥ 90 %"],
                                   right=False)
    par_conf = d.groupby("Classe_confiance", observed=True).apply(
        lambda g: pd.Series({"mètres": round(g["m"].sum(), 1),
                             "exactitude": g.loc[g["juste"], "m"].sum() / g["m"].sum() if g["m"].sum() else np.nan}),
        include_groups=False).reset_index()
    par_trou = d.groupby("HoleID").apply(
        lambda g: pd.Series({"mètres vérifiés": round(g["m"].sum(), 1),
                             "exactitude": g.loc[g["juste"], "m"].sum() / g["m"].sum() if g["m"].sum() else np.nan}),
        include_groups=False).reset_index()
    return ind, conf, par_conf, par_trou
