"""
rochenet_moteur.py - moteur de prediction RocheNet (sans entrainement)
=======================================================================
Fonctions reprises a l'identique de vos notebooks :
  - RocheNet_classification_roches.ipynb : base de connaissances (BASE_ROCHES), analyse d'image,
    Grad-CAM ;
  - RocheNet_Carottes_sondages.ipynb : base de connaissances (LITHO_INFO, ALTERATION_INFO),
    detection des rangees, tuiles, logs lithologique et regulier, RQD, zones d'interet.
Ajouts : chargement des modeles + meta, rapport d'un echantillon, analyse d'une caisse a partir
d'une image, description redigee de chaque intervalle.

Les modeles se chargent avec keras.models.load_model(..., compile=False) : les pertes
personnalisees de l'entrainement ne sont pas necessaires pour predire.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

try:
    import tensorflow as tf
    from tensorflow import keras
except ImportError:            # le tableau de bord reste utilisable sans TensorFlow (pages sans modele)
    tf = keras = None

# ======================================================================================
# PARTIE 1 - ECHANTILLONS DE ROCHE (RocheNet_classification_roches.ipynb)
# ======================================================================================
SEUIL = 0.5
ECHELLE_MM_PAR_PX = None
COUCHE_CAM = "top_activation"   # derniere couche convolutive d'EfficientNetB0

SULFURES = ["pyrite", "chalcopyrite", "galene", "sphalerite", "arsenopyrite", "pyrrhotite", "molybdenite"]

NOMS_SULFURES = {
    "pyrite": "Pyrite FeS₂ (jaune laiton, cubes, dureté 6–6,5)",
    "chalcopyrite": "Chalcopyrite CuFeS₂ (jaune vif doré, irisations, dureté 3,5–4)",
    "galene": "Galène PbS (gris plomb, clivage cubique, très dense)",
    "sphalerite": "Sphalérite ZnS (brun-miel à noir, éclat résineux)",
    "arsenopyrite": "Arsénopyrite FeAsS (blanc d'argent, cristaux losangiques, odeur d'ail au choc)",
    "pyrrhotite": "Pyrrhotite Fe₁₋ₓS (bronze, magnétique)",
    "molybdenite": "Molybdénite MoS₂ (gris bleuté, lamellaire, tache les doigts)",
}

QUARTZ_NIVEAUX = ["absent", "accessoire", "abondant", "dominant"]

STRUCTURES = ["grenue", "microlitique", "vitreuse", "porphyrique", "vesiculaire", "foliee",
              "litee", "rubanee", "massive", "clastique", "breche", "filonienne"]

BASE_ROCHES = {
  # ---------------- MAGMATIQUES ----------------
  "granite": dict(nom="Granite", famille="Magmatique plutonique (intrusive) felsique",
    origine="Cristallisation lente en profondeur d'un magma riche en silice",
    mineralogie={"Quartz": "20–40 %", "Feldspath potassique (orthose, microcline)": "30–50 %",
                 "Plagioclase (oligoclase)": "10–30 %", "Biotite / muscovite": "5–15 %",
                 "Accessoires": "zircon, apatite, magnétite, sphène"},
    texture="Grenue (phanéritique), grains millimétriques à centimétriques",
    structures=["grenue", "massive"], quartz="abondant",
    quartz_desc="Quartz xénomorphe gris translucide, éclat vitreux, interstitiel",
    sulfures_typiques=[], sulfures_desc="Rares ; pyrite et molybdénite disséminées dans les granites minéralisés (porphyres Cu-Mo, greisens)",
    couleur="Rose, gris clair, blanc moucheté de noir", durete="6–7",
    contexte="Croûte continentale, batholites, chaînes de montagnes"),
  "diorite": dict(nom="Diorite", famille="Magmatique plutonique intermédiaire",
    origine="Cristallisation lente d'un magma intermédiaire (zones de subduction)",
    mineralogie={"Plagioclase (andésine)": "50–70 %", "Hornblende": "15–30 %", "Biotite": "5–15 %",
                 "Pyroxène": "0–10 %", "Quartz": "< 5 %"},
    texture="Grenue, aspect « poivre et sel »", structures=["grenue", "massive"], quartz="accessoire",
    quartz_desc="Quartz peu abondant, interstitiel (au-delà de 5 % : diorite quartzique)",
    sulfures_typiques=[], sulfures_desc="Pyrite et chalcopyrite possibles en contexte de porphyre cuprifère",
    couleur="Gris moucheté blanc et noir", durete="6", contexte="Arcs volcaniques, marges actives"),
  "gabbro": dict(nom="Gabbro", famille="Magmatique plutonique mafique",
    origine="Cristallisation lente d'un magma basaltique en profondeur",
    mineralogie={"Plagioclase calcique (labrador)": "40–70 %", "Clinopyroxène (augite)": "25–50 %",
                 "Olivine": "0–20 %", "Oxydes (magnétite, ilménite)": "1–5 %"},
    texture="Grenue moyenne à grossière", structures=["grenue", "massive"], quartz="absent",
    quartz_desc="Pas de quartz (roche sous-saturée à saturée en silice)",
    sulfures_typiques=[], sulfures_desc="Pyrrhotite, chalcopyrite, pentlandite dans les intrusions litées (gîtes Ni-Cu-EGP)",
    couleur="Gris foncé à noir verdâtre", durete="6", contexte="Croûte océanique, ophiolites, intrusions litées"),
  "peridotite": dict(nom="Péridotite", famille="Magmatique ultramafique (roche du manteau)",
    origine="Résidu mantellique ou cumulat ultramafique",
    mineralogie={"Olivine": "40–90 %", "Orthopyroxène": "5–40 %", "Clinopyroxène": "0–20 %",
                 "Spinelle / chromite": "1–5 %"},
    texture="Grenue", structures=["grenue", "massive"], quartz="absent",
    quartz_desc="Aucun quartz", sulfures_typiques=[], sulfures_desc="Pyrrhotite et pentlandite possibles",
    couleur="Vert olive à vert sombre", durete="6,5–7", contexte="Manteau supérieur, ophiolites, xénolites"),
  "pegmatite": dict(nom="Pegmatite", famille="Magmatique filonienne felsique",
    origine="Fin de cristallisation d'un granite, fluides riches en eau et éléments rares",
    mineralogie={"Feldspath potassique": "40–60 %", "Quartz": "20–40 %", "Muscovite": "5–15 %",
                 "Accessoires": "tourmaline, béryl, lépidolite, grenat, columbo-tantalite"},
    texture="Très grossière (cristaux pluricentimétriques)", structures=["grenue", "filonienne"], quartz="abondant",
    quartz_desc="Quartz massif blanc à fumé, parfois en intercroissance graphique avec le feldspath",
    sulfures_typiques=[], sulfures_desc="Rares (molybdénite, arsénopyrite localement)",
    couleur="Blanc, rose, gris", durete="6–7", contexte="Filons et poches autour des granites"),
  "rhyolite": dict(nom="Rhyolite", famille="Magmatique volcanique felsique",
    origine="Refroidissement rapide en surface d'une lave riche en silice",
    mineralogie={"Matrice vitreuse à microcristalline": "60–90 %", "Phénocristaux de quartz": "5–20 %",
                 "Sanidine / plagioclase": "5–15 %", "Biotite": "< 5 %"},
    texture="Microlitique à porphyrique, souvent fluidale", structures=["microlitique", "porphyrique", "rubanee"],
    quartz="abondant", quartz_desc="Phénocristaux de quartz bipyramidés, souvent corrodés",
    sulfures_typiques=[], sulfures_desc="Pyrite disséminée dans les zones d'altération hydrothermale (épithermal Au-Ag)",
    couleur="Rose, gris clair, beige", durete="6", contexte="Volcanisme explosif continental, calderas"),
  "andesite": dict(nom="Andésite", famille="Magmatique volcanique intermédiaire",
    origine="Lave intermédiaire refroidie en surface",
    mineralogie={"Matrice microlitique": "50–80 %", "Plagioclase (phénocristaux)": "10–30 %",
                 "Hornblende / pyroxène": "5–15 %", "Quartz": "< 5 %"},
    texture="Microlitique porphyrique", structures=["microlitique", "porphyrique"], quartz="accessoire",
    quartz_desc="Quartz rare", sulfures_typiques=[], sulfures_desc="Pyrite d'altération propylitique, systèmes porphyriques",
    couleur="Gris moyen à gris-vert", durete="6", contexte="Arcs volcaniques (Andes, Japon)"),
  "basalte": dict(nom="Basalte", famille="Magmatique volcanique mafique",
    origine="Refroidissement rapide d'une lave basaltique fluide",
    mineralogie={"Plagioclase calcique": "40–50 %", "Pyroxène (augite)": "30–40 %", "Olivine": "0–15 %",
                 "Verre, magnétite": "5–10 %"},
    texture="Microlitique aphanitique (grains invisibles à l'œil nu)", structures=["microlitique", "vesiculaire", "massive"],
    quartz="absent", quartz_desc="Pas de quartz primaire (calcédoine possible dans les vacuoles)",
    sulfures_typiques=[], sulfures_desc="Rares ; pyrite, chalcopyrite dans les basaltes altérés ou les VMS",
    couleur="Noir à gris foncé", durete="6", contexte="Dorsales, points chauds, trapps, coulées"),
  "obsidienne": dict(nom="Obsidienne", famille="Verre volcanique felsique",
    origine="Trempe très rapide d'une lave rhyolitique",
    mineralogie={"Verre volcanique": "> 90 %", "Microlites / sphérolites": "< 10 %"},
    texture="Vitreuse, cassure conchoïdale", structures=["vitreuse", "massive"], quartz="absent",
    quartz_desc="La silice est dans le verre, pas cristallisée en quartz",
    sulfures_typiques=[], sulfures_desc="Absents", couleur="Noir brillant, parfois rouge ou marbré",
    durete="5–5,5", contexte="Dômes et coulées rhyolitiques"),
  # ---------------- SÉDIMENTAIRES ----------------
  "gres": dict(nom="Grès", famille="Sédimentaire détritique",
    origine="Sable (0,06–2 mm) compacté et cimenté",
    mineralogie={"Quartz": "60–95 %", "Feldspaths (arkose si > 25 %)": "0–25 %", "Fragments lithiques": "0–20 %",
                 "Ciment": "siliceux, calcaire ou ferrugineux"},
    texture="Clastique, grains arrondis à anguleux", structures=["clastique", "litee"], quartz="dominant",
    quartz_desc="Grains de quartz détritiques arrondis, ciment siliceux possible",
    sulfures_typiques=[], sulfures_desc="Pyrite diagénétique possible ; minéralisations Cu-U en grès rouges",
    couleur="Beige, ocre, rouge, gris", durete="6–7", contexte="Deltas, plages, dunes, rivières"),
  "calcaire": dict(nom="Calcaire", famille="Sédimentaire carbonatée (biochimique)",
    origine="Accumulation de coquilles, boues carbonatées ou précipitation chimique",
    mineralogie={"Calcite": "> 90 %", "Fossiles / bioclastes": "variable", "Argiles, dolomite": "< 10 %"},
    texture="Micritique à bioclastique", structures=["litee", "massive"], quartz="accessoire",
    quartz_desc="Quartz détritique rare, silex (chert) en rognons",
    sulfures_typiques=[], sulfures_desc="Pyrite ; galène et sphalérite dans les gîtes de type Mississippi Valley",
    couleur="Blanc, gris, beige", durete="3 (effervescence à HCl dilué)", contexte="Plateformes marines, récifs"),
  "argilite": dict(nom="Argilite / Shale", famille="Sédimentaire détritique fine",
    origine="Boues argileuses compactées en milieu calme",
    mineralogie={"Minéraux argileux (illite, kaolinite, smectite)": "50–70 %", "Quartz silteux": "20–40 %",
                 "Matière organique, pyrite": "variable"},
    texture="Très fine, feuilletée (fissilité)", structures=["litee"], quartz="abondant",
    quartz_desc="Quartz silteux microscopique",
    sulfures_typiques=[], sulfures_desc="Pyrite framboïdale fréquente dans les shales noirs (milieu réducteur)",
    couleur="Gris, noir, rouge, vert", durete="2–3", contexte="Bassins profonds, lacs, plaines d'inondation"),
  "conglomerat": dict(nom="Conglomérat", famille="Sédimentaire détritique grossière",
    origine="Galets arrondis (> 2 mm) transportés puis cimentés",
    mineralogie={"Galets (quartz, quartzite, roches diverses)": "50–80 %", "Matrice sableuse": "20–50 %",
                 "Ciment": "silice, calcite, oxydes de fer"},
    texture="Clastique grossière (brèche si clastes anguleux)", structures=["clastique"], quartz="abondant",
    quartz_desc="Galets de quartz blanc fréquents",
    sulfures_typiques=[], sulfures_desc="Pyrite possible (conglomérats aurifères type Witwatersrand)",
    couleur="Variée", durete="Variable", contexte="Cônes alluviaux, rivières torrentielles, littoraux"),
  "dolomie": dict(nom="Dolomie", famille="Sédimentaire carbonatée",
    origine="Dolomitisation d'un calcaire par des fluides magnésiens",
    mineralogie={"Dolomite CaMg(CO₃)₂": "> 90 %", "Calcite, argiles": "< 10 %"},
    texture="Cristalline saccharoïde", structures=["massive", "litee"], quartz="accessoire",
    quartz_desc="Quartz rare", sulfures_typiques=[], sulfures_desc="Sphalérite et galène (type Mississippi Valley)",
    couleur="Beige, gris, rosé", durete="3,5–4 (effervescence faible, seulement en poudre)",
    contexte="Plateformes carbonatées"),
  # ---------------- MÉTAMORPHIQUES ----------------
  "marbre": dict(nom="Marbre", famille="Métamorphique (calcaire/dolomie recristallisé)",
    origine="Recristallisation d'un carbonate sous température et pression",
    mineralogie={"Calcite ou dolomite": "> 90 %", "Accessoires": "graphite, micas, diopside, grenat"},
    texture="Granoblastique saccharoïde", structures=["grenue", "massive", "rubanee"], quartz="accessoire",
    quartz_desc="Quartz rare", sulfures_typiques=[], sulfures_desc="Chalcopyrite, sphalérite dans les skarns",
    couleur="Blanc, gris, veiné", durete="3", contexte="Métamorphisme de contact et régional"),
  "quartzite": dict(nom="Quartzite", famille="Métamorphique (grès recristallisé)",
    origine="Recristallisation d'un grès quartzeux",
    mineralogie={"Quartz": "> 90 %", "Micas, feldspath": "< 10 %"},
    texture="Granoblastique, grains soudés (cassure à travers les grains)", structures=["massive", "grenue"],
    quartz="dominant", quartz_desc="Quartz recristallisé en mosaïque engrenée",
    sulfures_typiques=[], sulfures_desc="Rares", couleur="Blanc, gris, rosé", durete="7",
    contexte="Ceintures orogéniques, socles anciens"),
  "schiste": dict(nom="Micaschiste", famille="Métamorphique régional (degré moyen)",
    origine="Métamorphisme d'argilites sous contrainte orientée",
    mineralogie={"Micas (muscovite, biotite)": "30–60 %", "Quartz": "20–40 %", "Chlorite": "0–20 %",
                 "Index": "grenat, staurotide, disthène, andalousite"},
    texture="Lépidoblastique, schistosité nette", structures=["foliee"], quartz="abondant",
    quartz_desc="Quartz en lits ou en lentilles d'exsudation parallèles à la schistosité",
    sulfures_typiques=[], sulfures_desc="Pyrite, pyrrhotite disséminées",
    couleur="Gris argenté brillant", durete="3–5", contexte="Chaînes de montagnes"),
  "gneiss": dict(nom="Gneiss", famille="Métamorphique régional (haut degré)",
    origine="Métamorphisme intense de granites (orthogneiss) ou de sédiments (paragneiss)",
    mineralogie={"Quartz": "20–40 %", "Feldspaths": "30–50 %", "Biotite / hornblende": "10–25 %",
                 "Grenat, sillimanite": "accessoires"},
    texture="Gneissique, rubanement clair/sombre", structures=["foliee", "rubanee", "grenue"], quartz="abondant",
    quartz_desc="Quartz dans les lits clairs quartzo-feldspathiques",
    sulfures_typiques=[], sulfures_desc="Rares", couleur="Gris rubané blanc et noir", durete="6–7",
    contexte="Cœur des orogènes, cratons"),
  "ardoise": dict(nom="Ardoise", famille="Métamorphique régional (bas degré)",
    origine="Métamorphisme faible d'argilites",
    mineralogie={"Micas fins (séricite)": "40–60 %", "Chlorite": "10–25 %", "Quartz": "20–30 %"},
    texture="Très fine, schistosité ardoisière", structures=["foliee"], quartz="abondant",
    quartz_desc="Quartz microscopique", sulfures_typiques=[], sulfures_desc="Cubes de pyrite fréquents",
    couleur="Gris foncé à noir", durete="3–4", contexte="Zones externes des orogènes"),
  "serpentinite": dict(nom="Serpentinite", famille="Métamorphique (hydratation de péridotite)",
    origine="Hydratation d'une roche ultramafique par circulation de fluides",
    mineralogie={"Serpentine (antigorite, lizardite, chrysotile)": "> 70 %", "Magnétite": "2–10 %",
                 "Chromite, talc, carbonates": "variable"},
    texture="Massive à foliée, toucher savonneux, éclat satiné", structures=["massive", "foliee"], quartz="absent",
    quartz_desc="Pas de quartz", sulfures_typiques=[], sulfures_desc="Pentlandite, pyrrhotite, heazlewoodite possibles",
    couleur="Vert à vert-noir, veiné", durete="3–4", contexte="Ophiolites, zones de suture"),
  # ---------------- HYDROTHERMALES / MINERAIS ----------------
  "quartz_filonien": dict(nom="Quartz filonien", famille="Roche hydrothermale filonienne",
    origine="Précipitation de silice à partir de fluides hydrothermaux dans des fractures",
    mineralogie={"Quartz": "> 80 %", "Carbonates (ankérite, calcite)": "0–15 %",
                 "Sulfures": "pyrite, arsénopyrite, chalcopyrite, galène", "Or natif": "possible"},
    texture="Massive, laiteuse, parfois en peigne ou rubanée", structures=["filonienne", "massive", "rubanee"],
    quartz="dominant", quartz_desc="Quartz blanc laiteux à translucide, géodes et cristaux en peigne",
    sulfures_typiques=["pyrite", "arsenopyrite"],
    sulfures_desc="Pyrite et arsénopyrite très fréquentes ; indicateurs classiques des gîtes d'or orogénique",
    couleur="Blanc laiteux, taches rouille (oxydation des sulfures)", durete="7",
    contexte="Zones de cisaillement, ceintures de roches vertes"),
  "minerai_sulfure": dict(nom="Minerai à sulfures massifs", famille="Minerai hydrothermal / exhalatif",
    origine="Précipitation de sulfures à partir de fluides métallifères (VMS, SEDEX, skarn)",
    mineralogie={"Pyrite": "20–90 %", "Chalcopyrite": "0–20 %", "Sphalérite": "0–30 %", "Galène": "0–15 %",
                 "Gangue": "quartz, carbonates, barytine, chlorite"},
    texture="Massive à rubanée, grain fin à moyen", structures=["massive", "rubanee", "breche"], quartz="accessoire",
    quartz_desc="Quartz de gangue interstitiel", sulfures_typiques=["pyrite", "chalcopyrite", "sphalerite", "galene"],
    sulfures_desc="Sulfures > 50 % du volume ; densité très élevée",
    couleur="Jaune laiton, gris métallique, brun", durete="3,5–6,5",
    contexte="Fonds océaniques anciens, bassins sédimentaires, contacts intrusifs"),
  # ---------------- AJOUTS (contexte birimien, Afrique de l'Ouest) ----------------
  "granodiorite": dict(nom="Granodiorite", famille="Magmatique plutonique felsique à intermédiaire",
    origine="Cristallisation lente d'un magma calco-alcalin (arcs, plutons syn- à tardi-orogéniques)",
    mineralogie={"Plagioclase (oligoclase-andésine)": "35–50 %", "Quartz": "20–30 %", "Feldspath potassique": "5–20 %",
                 "Biotite / hornblende": "10–20 %", "Accessoires": "sphène, magnétite, apatite, zircon"},
    texture="Grenue, grain moyen, plus sombre que le granite", structures=["grenue", "massive"], quartz="abondant",
    quartz_desc="Quartz gris translucide interstitiel", sulfures_typiques=["pyrite"],
    sulfures_desc="Pyrite disséminée ; encaissant fréquent des gîtes d'or au contact des ceintures de roches vertes",
    couleur="Gris clair moucheté de noir", durete="6–7",
    contexte="Batholites birimiens (complexe de Saraya, plutons de Kédougou-Kéniéba)"),
  "dolerite": dict(nom="Dolérite", famille="Magmatique hypovolcanique mafique",
    origine="Magma basaltique refroidi en filons ou sills à faible profondeur",
    mineralogie={"Plagioclase (labrador)": "40–60 %", "Pyroxène (augite)": "30–50 %", "Olivine": "0–10 %",
                 "Magnétite / ilménite": "2–8 %"},
    texture="Doléritique (ophitique), grain fin à moyen", structures=["grenue", "massive"], quartz="absent",
    quartz_desc="Pas de quartz (roche sous-saturée à saturée)", sulfures_typiques=["pyrite", "pyrrhotite"],
    sulfures_desc="Pyrite et pyrrhotite accessoires ; les dykes recoupent souvent la minéralisation (stériles post-minéralisation)",
    couleur="Gris foncé à vert noir", durete="6",
    contexte="Dykes et sills recoupant le socle birimien"),
  "tuf_volcanique": dict(nom="Tuf volcanique / volcanoclastite", famille="Volcano-sédimentaire",
    origine="Accumulation de cendres et fragments volcaniques (explosions, remaniement)",
    mineralogie={"Fragments lithiques volcaniques": "20–60 %", "Cristaux de plagioclase / quartz": "10–30 %",
                 "Matrice cendreuse (chlorite, séricite)": "30–60 %"},
    texture="Fragmentaire, fragments anguleux dans une matrice fine", structures=["clastique", "litee", "breche"],
    quartz="accessoire", quartz_desc="Cristaux de quartz volcanique parfois corrodés",
    sulfures_typiques=["pyrite"], sulfures_desc="Pyrite disséminée ou en lits ; hôte possible de sulfures massifs (VMS)",
    couleur="Gris vert, gris clair", durete="4–6",
    contexte="Ceintures de roches vertes (sillons de Mako et de la Falémé)"),
  "grauwacke": dict(nom="Grauwacke", famille="Sédimentaire détritique immature",
    origine="Sédimentation rapide de sables mal triés (turbidites) issus d'arcs volcaniques",
    mineralogie={"Quartz": "15–40 %", "Feldspaths": "10–30 %", "Fragments lithiques volcaniques": "15–40 %",
                 "Matrice argileuse / chloriteuse": "> 15 %"},
    texture="Clastique, grains anguleux mal classés", structures=["clastique", "litee"], quartz="abondant",
    quartz_desc="Grains de quartz anguleux dans une matrice sombre", sulfures_typiques=["pyrite", "arsenopyrite"],
    sulfures_desc="Pyrite et arsénopyrite près des couloirs de cisaillement aurifères",
    couleur="Gris foncé à gris vert", durete="5–6",
    contexte="Bassins sédimentaires birimiens (bassin de Kédougou-Kéniéba / Dialé-Daléma)"),
  "schiste_graphiteux": dict(nom="Schiste graphiteux (black shale)", famille="Métasédimentaire carboné",
    origine="Boues riches en matière organique déposées en milieu réducteur, puis métamorphisées",
    mineralogie={"Graphite / matière carbonée": "2–15 %", "Séricite / muscovite": "30–50 %", "Quartz": "20–40 %",
                 "Chlorite": "5–15 %", "Pyrite": "1–10 %"},
    texture="Schisteuse, grain très fin, éclat gris acier", structures=["foliee", "litee"], quartz="abondant",
    quartz_desc="Quartz fin dans la matrice, lentilles et exsudats de quartz", sulfures_typiques=["pyrite", "pyrrhotite", "arsenopyrite"],
    sulfures_desc="Pyrite syn-sédimentaire et diagénétique ; piège réducteur pour l'or dans les cisaillements",
    couleur="Noir, gris acier, tache les doigts", durete="2–4",
    contexte="Niveaux réducteurs des ceintures birimiennes, souvent associés aux couloirs aurifères"),
  "amphibolite": dict(nom="Amphibolite", famille="Métamorphique (métabasite)",
    origine="Métamorphisme moyen à élevé de basaltes, gabbros ou dolérites",
    mineralogie={"Hornblende": "40–70 %", "Plagioclase": "20–40 %", "Grenat": "0–15 %", "Épidote / sphène / quartz": "accessoires"},
    texture="Nématoblastique, grain moyen, aiguilles d'amphibole alignées", structures=["foliee", "grenue"], quartz="accessoire",
    quartz_desc="Quartz rare, en exsudats", sulfures_typiques=["pyrrhotite", "pyrite"],
    sulfures_desc="Pyrrhotite et pyrite disséminées",
    couleur="Noir verdâtre moucheté de blanc", durete="5,5–6",
    contexte="Ceintures de roches vertes métamorphisées, auréoles de contact des plutons"),
  "breche_hydrothermale": dict(nom="Brèche hydrothermale", famille="Hydrothermale",
    origine="Fracturation de la roche par des fluides sous pression, cimentation par quartz, carbonates et sulfures",
    mineralogie={"Fragments de l'encaissant": "30–70 %", "Ciment de quartz / carbonate": "20–60 %",
                 "Sulfures (pyrite, arsénopyrite)": "1–15 %", "Séricite / chlorite": "altération des fragments"},
    texture="Bréchique, fragments anguleux jointifs ou flottants dans un ciment clair", structures=["breche", "filonienne"],
    quartz="abondant", quartz_desc="Ciment de quartz blanc, souvent en peigne autour des fragments",
    sulfures_typiques=["pyrite", "arsenopyrite"],
    sulfures_desc="Sulfures dans le ciment ; cible prioritaire pour l'or (zones dilatantes des cisaillements)",
    couleur="Fragments sombres dans un ciment blanc", durete="6–7",
    contexte="Zones de cisaillement et jogs dilatants des gîtes d'or orogénique"),
  "laterite": dict(nom="Latérite / cuirasse ferrugineuse", famille="Régolithe (altération supergène)",
    origine="Altération tropicale intense : lessivage de la silice et des bases, concentration du fer et de l'aluminium",
    mineralogie={"Goethite / hématite": "40–80 %", "Kaolinite": "10–40 %", "Gibbsite": "0–20 %", "Quartz résiduel": "0–15 %"},
    texture="Nodulaire, pisolitique ou vacuolaire", structures=["massive"], quartz="accessoire",
    quartz_desc="Grains de quartz résiduels", sulfures_typiques=[],
    sulfures_desc="Pas de sulfures (oxydés) ; or résiduel possible, cible de la géochimie de surface",
    couleur="Rouge brique, brun rouille, ocre", durete="3–5 (cuirasse), friable (gravillons)",
    contexte="Plateaux cuirassés du Sénégal oriental, sommet du profil d'altération"),
  "saprolite": dict(nom="Saprolite", famille="Régolithe (altération supergène)",
    origine="Altération en place de la roche mère qui garde sa structure d'origine (litage, schistosité, veines)",
    mineralogie={"Kaolinite": "30–70 %", "Oxydes de fer": "5–25 %", "Quartz résiduel": "5–40 %",
                 "Séricite / smectite": "0–20 %"},
    texture="Tendre, friable, fantôme de la texture d'origine", structures=["massive", "foliee"], quartz="abondant",
    quartz_desc="Veines de quartz conservées (cibles de l'orpaillage)", sulfures_typiques=[],
    sulfures_desc="Sulfures oxydés en oxydes de fer (boxworks) ; or libéré, souvent exploité par les orpailleurs",
    couleur="Blanc, ocre, rose, tacheté de rouille", durete="1–3",
    contexte="Partie moyenne du profil d'altération, de quelques mètres à plus de 60 m"),
}


def charger_fiches_utilisateur(dossier="dataset_roches"):
    """Ajoute les fiches des roches creees dans le tableau de bord (dataset_roches/fiches_roches.json)."""
    import json
    from pathlib import Path
    p = Path(dossier) / "fiches_roches.json"
    if p.exists():
        try:
            for cle, f in json.loads(p.read_text(encoding="utf-8")).items():
                BASE_ROCHES.setdefault(cle, f)
        except Exception as e:
            print("fiches_roches.json illisible :", e)


charger_fiches_utilisateur()

def redimensionner_max(img, cote=800):
    h, w = img.shape[:2]
    f = cote / max(h, w)
    return cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA) if f < 1 else img

def taille_grain_autocorr(gray):
    g = gray.astype(np.float32); g -= g.mean()
    F = np.fft.fft2(g)
    ac = np.fft.fftshift(np.fft.ifft2(F * np.conj(F)).real)
    ac /= ac.max() + 1e-8
    h, w = ac.shape
    yy, xx = np.indices(ac.shape)
    r = np.hypot(yy - h // 2, xx - w // 2).astype(int)
    prof = np.bincount(r.ravel(), ac.ravel()) / np.maximum(np.bincount(r.ravel()), 1)
    sous = np.where(prof < 0.5)[0]
    return float(sous[0]) if len(sous) else float(min(h, w) / 2)

def analyse_image(img_rgb, echelle_mm_px=ECHELLE_MM_PAR_PX):
    img = redimensionner_max(img_rgb, 800)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    H, S, V = [hsv[..., i].astype(np.int32) for i in range(3)]       # H : 0–179 (OpenCV)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    tot = gray.size
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    nettoyer = lambda m: cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, k) > 0
    pct = lambda m: round(100.0 * m.sum() / tot, 2)

    m_sulf  = nettoyer((H >= 18) & (H <= 35) & (S >= 60) & (V >= 110))
    m_oxyde = nettoyer((H <= 17) & (S >= 90) & (V >= 50) & (V <= 210))
    m_clair = nettoyer((S <= 40) & (V >= 170))
    m_sombre = V <= 90
    m_vac   = nettoyer(V <= 45)

    res = {"sulfures_jaunes_%": pct(m_sulf), "oxydation_%": pct(m_oxyde),
           "mineraux_clairs_%": pct(m_clair), "mineraux_sombres_%": pct(m_sombre)}

    # Pyrite vs chalcopyrite
    if m_sulf.sum() > 0.001 * tot:
        res["type_sulfure_jaune"] = ("chalcopyrite probable (jaune doré saturé)" if S[m_sulf].mean() > 140
                                     else "pyrite probable (jaune laiton pâle)")
    else:
        res["type_sulfure_jaune"] = "non détecté"

    # Filons de quartz : composantes claires allongées
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m_clair.astype(np.uint8), connectivity=8)
    filons = 0
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 0.005 * tot:
            continue
        pts = np.column_stack(np.where(labels == i))[:, ::-1].astype(np.float32)
        (_, _), (w, h), _ = cv2.minAreaRect(pts)
        if min(w, h) > 0 and max(w, h) / min(w, h) >= 4:
            filons += 1
    res["filons_quartz"] = filons

    # Indice de coloration
    ic = res["mineraux_sombres_%"]
    res["indice_coloration"] = "leucocrate" if ic < 35 else ("mésocrate" if ic < 65 else "mélanocrate")

    # Anisotropie par tenseur de structure
    g = gray.astype(np.float32) / 255.0
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    Jxx, Jyy, Jxy = (gx * gx).mean(), (gy * gy).mean(), (gx * gy).mean()
    coh = float(np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2) / (Jxx + Jyy + 1e-8))
    angle_grad = 0.5 * np.degrees(np.arctan2(2 * Jxy, Jxx - Jyy))
    res["coherence_orientation"] = round(coh, 3)
    res["direction_structure_deg"] = round(float((90 - angle_grad) % 180), 1)
    res["anisotrope"] = coh > 0.25

    # Taille de grain
    tg = taille_grain_autocorr(gray)
    res["taille_grain_px"] = round(tg, 1)
    if echelle_mm_px:
        mm = tg * echelle_mm_px * max(img_rgb.shape[:2]) / max(img.shape[:2])
        res["taille_grain_mm"] = round(mm, 2)
        res["granulometrie"] = ("aphanitique (< 0,1 mm)" if mm < 0.1 else "fine (0,1–1 mm)" if mm < 1
                                else "moyenne (1–5 mm)" if mm < 5 else "grossière (> 5 mm)")
    else:
        res["granulometrie"] = ("très fine / aphanitique" if tg < 2 else "fine" if tg < 6
                                else "moyenne" if tg < 20 else "grossière") + " (relatif, sans échelle)"

    # Vésicules : taches sombres circulaires
    cnts, _ = cv2.findContours(m_vac.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    ves = 0
    for c in cnts:
        a, p = cv2.contourArea(c), cv2.arcLength(c, True)
        if a > 30 and p > 0 and 4 * np.pi * a / p ** 2 > 0.7:
            ves += 1
    res["vesicules"] = ves

    masques = {"sulfures": m_sulf, "oxydation": m_oxyde, "quartz": m_clair, "sombres": m_sombre}
    return res, masques, img

def grad_cam(model, x, class_idx=None):
    grad_model = keras.Model(model.inputs, [model.get_layer(COUCHE_CAM).output, model.outputs[0]])
    x = tf.convert_to_tensor(x[None], tf.float32)
    with tf.GradientTape() as tape:
        conv, preds = grad_model(x, training=False)
        if class_idx is None:
            class_idx = int(tf.argmax(preds[0]))
        score = tf.gather(preds, class_idx, axis=1)
    grads = tape.gradient(score, conv)
    poids = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv[0] * poids, axis=-1))
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return cam.numpy()

def superposer_cam(img, cam, alpha=0.4):
    cam = cv2.resize(cam, (img.shape[1], img.shape[0]))
    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return np.uint8((1 - alpha) * img + alpha * heat)


def charger_modele(chemin_modele, chemin_meta=None):
    """Charge un modele .keras et son JSON de metadonnees (meme dossier, *_meta.json, si non donne)."""
    if keras is None:
        raise ImportError("TensorFlow n'est pas installe dans cet environnement.")
    chemin_modele = Path(chemin_modele)
    if chemin_meta is None:
        cands = sorted(chemin_modele.parent.glob("*meta*.json"))
        chemin_meta = cands[0] if cands else None
    meta = json.loads(Path(chemin_meta).read_text(encoding="utf-8")) if chemin_meta else {}
    modele = keras.models.load_model(chemin_modele, compile=False)
    return modele, meta


def type_modele(meta):
    """'roches' (classification d'echantillons) ou 'carottes' (logging de caisses)."""
    if "classes" in meta:
        return "roches"
    if "lithos" in meta:
        return "carottes"
    return "inconnu"


def analyser_echantillon(img_rgb, modele, meta, seuil=SEUIL, avec_cam=True):
    """Equivalent de analyser_roche() du notebook, a partir d'une image RVB (numpy)."""
    classes = meta["classes"]
    sulf = meta.get("sulfures", SULFURES)
    qz = meta.get("quartz", QUARTZ_NIVEAUX)
    stru = meta.get("structures", STRUCTURES)
    taille = int(meta.get("img_size", 224))
    x = cv2.resize(img_rgb, (taille, taille), interpolation=cv2.INTER_AREA).astype(np.float32)
    pr, ps, pq, pst = [np.asarray(t)[0] for t in modele(x[None], training=False)]
    heur, masques, img_a = analyse_image(img_rgb)
    top = np.argsort(pr)[::-1]
    cle = classes[top[0]]
    kb = BASE_ROCHES.get(cle, {})
    sulf_detectes = {sulf[i]: float(ps[i]) for i in range(len(sulf)) if ps[i] > seuil}
    if heur["sulfures_jaunes_%"] > 0.5:
        nom = "chalcopyrite" if heur["type_sulfure_jaune"].startswith("chalco") else "pyrite"
        sulf_detectes.setdefault(nom, None)
    structs = {stru[i]: float(pst[i]) for i in range(len(stru)) if pst[i] > seuil}
    indices = []
    if heur["anisotrope"]:
        indices.append(f"orientation préférentielle (foliation/litage) ≈ {heur['direction_structure_deg']}° / horizontale")
    if heur["vesicules"] >= 5:
        indices.append(f"{heur['vesicules']} vésicules probables")
    if heur["filons_quartz"]:
        indices.append(f"{heur['filons_quartz']} filon(s) clair(s) allongé(s)")
    cam = None
    if avec_cam:
        try:
            cam = grad_cam(modele, x, int(top[0]))
        except Exception:
            cam = None
    return {
        "roche": kb.get("nom", cle), "cle": cle, "confiance": float(pr[top[0]]),
        "probabilites": {classes[i]: float(pr[i]) for i in top},
        "famille": kb.get("famille", "?"), "origine": kb.get("origine", "?"),
        "mineralogie": kb.get("mineralogie", {}), "texture": kb.get("texture", "?"),
        "structures_modele": structs, "indices_structuraux": indices,
        "quartz_niveau": qz[int(pq.argmax())], "quartz_confiance": float(pq.max()),
        "quartz_desc": kb.get("quartz_desc", ""),
        "sulfures_detectes": sulf_detectes, "sulfures_contexte": kb.get("sulfures_desc", ""),
        "analyse_image": heur, "couleur": kb.get("couleur", ""), "durete": kb.get("durete", ""),
        "contexte": kb.get("contexte", ""),
        "_masques": masques, "_img_analyse": img_a, "_cam": cam, "_x": x,
    }


def description_echantillon(r):
    """Description redigee (markdown) d'un echantillon, dans l'esprit d'imprimer_rapport()."""
    a = r["analyse_image"]
    L = [f"**{r['roche']}** ({r['famille']}), confiance du modèle {r['confiance']:.0%}."]
    if r["confiance"] < 0.5:
        L.append("Confiance faible : à confirmer par un géologue ou par d'autres observations.")
    L.append(f"Origine : {r['origine']}. Contexte habituel : {r['contexte']}.")
    if r["texture"] != "?":
        L.append(f"Texture typique : {r['texture']}.")
    s = ", ".join(f"{k} ({v:.0%})" for k, v in r["structures_modele"].items())
    L.append(f"Structures reconnues par le modèle : {s or 'aucune au-dessus du seuil'}."
             + (" Indices image : " + " ; ".join(r["indices_structuraux"]) + "." if r["indices_structuraux"] else ""))
    L.append(f"Granulométrie {a['granulometrie']}, roche {a['indice_coloration']} ({a['mineraux_sombres_%']} % de pixels sombres).")
    L.append(f"Quartz : {r['quartz_niveau']} ({r['quartz_confiance']:.0%}) ; {a['mineraux_clairs_%']} % de minéraux clairs sur l'image"
             + (f", {a['filons_quartz']} filon(s) de quartz probable(s)." if a["filons_quartz"] else "."))
    if r["sulfures_detectes"]:
        L.append("Sulfures : " + ", ".join(
            f"{NOMS_SULFURES.get(k, k)} [{'modèle ' + format(p, '.0%') if p is not None else 'indice couleur'}]"
            for k, p in r["sulfures_detectes"].items()) + ".")
    else:
        L.append("Aucun sulfure détecté.")
    L.append(f"Sulfures jaunes : {a['sulfures_jaunes_%']} % de l'image ({a['type_sulfure_jaune']}) ; "
             f"oxydation (rouille, gossan) : {a['oxydation_%']} %"
             + (", possible altération de sulfures." if a["oxydation_%"] > 2 else "."))
    return "\n\n".join(L)


# ======================================================================================
# PARTIE 2 - CAROTTES DE SONDAGE (RocheNet_Carottes_sondages.ipynb)
# ======================================================================================
ORDRE_RANGEES = "haut_bas"
SENS_LECTURE = "gauche_droite"
INTERVALLE_LOG_M = 0.5
LONGUEUR_MIN_M = 0.5
LITHOS_PROTEGEES = ["quartz_filonien", "breche_hydrothermale", "minerai_sulfure"]
LONGUEUR_MIN_PROTEGEE_M = 0.1
RQD_PAS_M = 1.5
SEUIL_SULF_INTERET = 2.0
SEUIL_VEINES_INTERET = 5.0
PAS = 0.05
LITHOS = []
IMG_SIZE_CAROTTES = 160

ALTERATIONS = ["silicification", "sericite", "chlorite", "carbonate", "hematite",
               "potassique", "argileuse", "albite", "epidote"]

OXYDATION = ["oxyde", "transition", "frais"]

ALTERATION_INFO = {
    "silicification": "Quartz secondaire : roche durcie, claire, cassure esquilleuse. Fréquente dans les gîtes d'or orogénique et épithermal.",
    "sericite": "Muscovite fine : éclat satiné, jaune pâle à gris-vert, roche tendre. Altération phyllique, souvent proche de la minéralisation.",
    "chlorite": "Chlorite verte remplaçant les minéraux mafiques. Altération propylitique ou couloirs de cisaillement.",
    "carbonate": "Ankérite, dolomite, calcite : beige-brun, effervescence à HCl. Halo classique des gîtes d'or orogénique.",
    "hematite": "Hématite rouge à violacée : conditions oxydantes (IOCG, supergène).",
    "potassique": "Feldspath potassique rose et/ou biotite secondaire : cœur des systèmes porphyriques.",
    "argileuse": "Kaolinite, illite, smectite : roche tendre, blanchâtre, friable. Altération argileuse avancée ou supergène.",
    "albite": "Albite secondaire : blanchiment de la roche, fréquent dans les gîtes d'or de socle.",
    "epidote": "Épidote vert pistache en veinules ou taches : altération propylitique.",
}

LITHO_INFO = {
    "granite": ("Granite", "Plutonique felsique : quartz, feldspath K, plagioclase, biotite. Texture grenue."),
    "granodiorite": ("Granodiorite", "Plutonique intermédiaire-felsique : plagioclase > feldspath K, quartz, biotite, hornblende."),
    "diorite": ("Diorite", "Plutonique intermédiaire : plagioclase, hornblende, peu de quartz. Aspect poivre et sel."),
    "gabbro": ("Gabbro", "Plutonique mafique : plagioclase calcique, pyroxène. Sombre, grenu."),
    "dolerite": ("Dolérite", "Intrusion mafique hypovolcanique (dykes, sills). Grain fin à moyen, sombre."),
    "basalte": ("Basalte / métabasalte", "Volcanique mafique, souvent chloritisé dans les ceintures de roches vertes."),
    "andesite": ("Andésite", "Volcanique intermédiaire porphyrique."),
    "rhyolite": ("Rhyolite", "Volcanique felsique, phénocristaux de quartz."),
    "schiste": ("Schiste", "Roche foliée (séricite, chlorite, quartz). Fréquente dans les couloirs de cisaillement minéralisés."),
    "metasediment": ("Métasédiment", "Grauwacke, siltite, argilite métamorphisées ; litage parfois visible."),
    "quartzite": ("Quartzite", "Quartz recristallisé > 90 %, très dur."),
    "conglomerat": ("Conglomérat", "Galets > 2 mm dans une matrice sableuse."),
    "quartz_filonien": ("Quartz filonien", "Quartz hydrothermal blanc laiteux, sulfures (pyrite, arsénopyrite), or possible."),
    "breche_hydrothermale": ("Brèche hydrothermale", "Clastes anguleux cimentés par quartz, carbonates ou sulfures."),
    "minerai_sulfure": ("Sulfures massifs", "Sulfures > 50 % : pyrite, chalcopyrite, sphalérite, galène."),
    "saprolite": ("Saprolite", "Roche altérée en place, tendre, structures héritées conservées."),
    "laterite": ("Latérite / cuirasse", "Horizon supergène ferrugineux, rouge à brun."),
}

# groupes geochimiques (etiquettes construites a partir du pXRF, page Donnees pXRF)
LITHO_INFO.update({
    "sulfure massif": ("Sulfure massif (pXRF)", "Soufre très élevé : sulfures massifs ou semi-massifs (pyrite, pyrrhotite, chalcopyrite…)."),
    "quartz / silicifié": ("Quartz / roche silicifiée (pXRF)", "Silice très élevée : veine de quartz, brèche silicifiée ou silicification."),
    "latéritique / oxydé": ("Latéritique / oxydé (pXRF)", "Fer élevé, calcium lessivé : saprolite, latérite ou zone oxydée."),
    "mafique": ("Roche mafique (pXRF)", "Fer et calcium élevés : basalte, gabbro, dolérite ou équivalent."),
    "felsique": ("Roche felsique (pXRF)", "Potassium élevé, fer bas : granite, granodiorite, rhyolite ou équivalent."),
    "intermédiaire / sédimentaire": ("Intermédiaire / sédimentaire (pXRF)", "Chimie intermédiaire : andésite, diorite, schiste, métasédiment…"),
})


def info_litho(code):
    return LITHO_INFO.get(str(code).lower(), (str(code), "Code de vos logs (ajoutez une description dans LITHO_INFO)."))

def lisser(v, k):
    k = max(1, int(k))
    return np.convolve(v, np.ones(k) / k, mode="same")

def energie(gray):
    g = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32)
    return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))

def detecter_rangees(img, n_rangees):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    E = energie(gray)
    H, W = gray.shape
    # Gradients HORIZONTAUX seulement : bords de caisse, séparateurs et veines du bois sont surtout
    # horizontaux (gradient vertical), alors que la texture de la roche est isotrope.
    gx = np.abs(cv2.Sobel(cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32), cv2.CV_32F, 1, 0))
    prof = lisser(gx.mean(axis=1), H / (n_rangees * 12))
    pas = H / n_rangees
    bornes = [0]
    for k in range(1, n_rangees):
        c, w = int(k * pas), int(pas * 0.3)
        lo, hi = max(1, c - w), min(H - 1, c + w)
        bornes.append(lo + int(np.argmin(prof[lo:hi])))
    bornes.append(H)
    prof_x = lisser(gx.mean(axis=1), 3)
    rangees = []
    for y0, y1 in zip(bornes[:-1], bornes[1:]):
        seg = prof_x[y0:y1]
        idx = np.where(seg > seg.min() + 0.3 * (seg.max() - seg.min()))[0]
        if len(idx) < 5:
            continue
        a, b = y0 + idx[0], y0 + idx[-1] + 1
        col = lisser(E[a:b].mean(axis=0), W / 100)
        jdx = np.where(col > col.min() + 0.3 * (col.max() - col.min()))[0]
        rangees.append([int(a), int(b), int(jdx[0]), int(jdx[-1] + 1)])
    # Harmonisation : toutes les rangées d'une caisse ont le même diamètre de carotte
    if len(rangees) >= 3:
        hm = int(np.median([b - a for a, b, _, _ in rangees]))
        for r in rangees:
            if abs((r[1] - r[0]) - hm) > 0.2 * hm:
                c = (r[0] + r[1]) // 2
                r[0], r[1] = max(0, c - hm // 2), min(H, c - hm // 2 + hm)
    rangees = [tuple(r) for r in rangees]
    return rangees[::-1] if ORDRE_RANGEES == "bas_haut" else rangees

def decouper_caisse(img, de, a, n_rangees):
    rangees = detecter_rangees(img, n_rangees)
    m_par_px = (a - de) / sum(x1 - x0 for (_, _, x0, x1) in rangees)
    tuiles, cum = [], 0
    for r, (y0, y1, x0, x1) in enumerate(rangees):
        h, L = y1 - y0, x1 - x0
        starts = list(range(x0, x1 - h + 1, h)) or [x0]
        if x1 - (starts[-1] + h) > 0.3 * h:
            starts.append(max(x0, x1 - h))        # dernière tuile calée sur la fin de la rangée
        for xa in starts:
            xb = min(x1, xa + h)
            tuiles.append(dict(rangee=r, x0=xa, x1=xb, y0=y0, y1=y1,
                               de=de + (cum + xa - x0) * m_par_px, a=de + (cum + xb - x0) * m_par_px,
                               img=img[y0:y1, xa:xb]))
        cum += L
    return tuiles, rangees, m_par_px

def sulfures_image(img_rgb):
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV).astype(np.int32)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = ((H >= 18) & (H <= 35) & (S >= 90) & (V >= 110)).astype(np.uint8)   # jaune laiton saturé
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return 100.0 * m.mean()

def fraction_vide(img_rgb):
    """Part de la tuile occupée par du blanc peu saturé : plastique de caisse, canal sans carotte, cale."""
    hsv = cv2.cvtColor(cv2.resize(img_rgb, (96, 96), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2HSV)
    return float(((hsv[..., 2] > 185) & (hsv[..., 1] < 45)).mean())

def rqd(fractures, d0, d1):
    coupes = sorted([d0, d1] + [f for f in fractures if d0 < f < d1])
    pieces = np.diff(coupes)
    return 100.0 * pieces[pieces >= 0.10].sum() / max(d1 - d0, 1e-6)

def grille(tdf, de, a):
    z = np.arange(de, a, PAS) + PAS / 2
    G = {"PL": np.full((len(z), len(LITHOS)), np.nan), "PA": np.full((len(z), len(ALTERATIONS)), np.nan),
         "PO": np.full((len(z), len(OXYDATION)), np.nan), "S": np.full(len(z), np.nan),
         "V": np.full(len(z), np.nan), "SI": np.full(len(z), np.nan)}
    for _, t in tdf.iterrows():
        k = (z >= t.de) & (z < t.a)
        G["PL"][k], G["PA"][k], G["PO"][k] = t.p_litho, t.p_alt, t.p_ox
        G["S"][k], G["V"][k], G["SI"][k] = t.sulf_pct, t.veines_m, t.sulf_image_pct
    return z, G

def stats(z, G, d0, d1, fenetres, hole, i=None):
    k = (z >= d0) & (z < d1) & ~np.isnan(G["S"])
    if not k.any():
        return None
    pl, pa, po = G["PL"][k].mean(0), G["PA"][k].mean(0), G["PO"][k].mean(0)
    i = int(pl.argmax()) if i is None else i      # i imposé : lithologie dominante d'une zone minéralisée
    conf_min = float(sum(pl[LITHOS.index(l)] for l in LITHOS_PROTEGEES if l in LITHOS))
    # fenêtres RQD qui recouvrent l'intervalle, avec la longueur recouverte
    rec = [(min(d1, f1) - max(d0, f0), f0, f1, r) for f0, f1, r in fenetres if min(d1, f1) - max(d0, f0) > 1e-6]
    L_rec = sum(x[0] for x in rec)
    return {"HoleID": hole, "From": round(d0, 2), "To": round(d1, 2),
            "Litho_pred": LITHOS[i],
            "Confiance": round(conf_min if LITHOS[i] in LITHOS_PROTEGEES else float(pl[i]), 2),
            "Confiance_mineralise": round(conf_min, 2),
            "Alteration_pred": ";".join(ALTERATIONS[j] for j in np.where(pa > SEUIL)[0]) or "aucune",
            "Sulf_pct_pred": round(float(G["S"][k].mean()), 2), "Sulf_pct_image": round(float(G["SI"][k].mean()), 2),
            "Veines_m_pred": round(float(G["V"][k].mean()), 1), "Oxydation_pred": OXYDATION[int(po.argmax())],
            "RQD_est_pct": round(sum(l * r for l, _, _, r in rec) / L_rec) if L_rec > 0 else np.nan,
            "RQD_fenetres": "; ".join(f"{f0:.1f}-{f1:.1f}:{r:.0f}" for _, f0, f1, r in rec)}

def construire_log(tdf, fractures, de, a, hole, mode="lithologique"):
    z, G = grille(tdf, de, a)
    f = list(np.arange(de, a, RQD_PAS_M)) + [a]
    fenetres = [(f0, f1, rqd(fractures, f0, f1)) for f0, f1 in zip(f[:-1], f[1:])]
    if mode == "regulier":
        b = list(np.arange(de, a, INTERVALLE_LOG_M)) + [a]
        intervalles = [(d0, d1, None) for d0, d1 in zip(b[:-1], b[1:])]
    else:
        valide = ~np.isnan(G["S"])
        lab = np.full(len(z), -1)
        lab[valide] = np.argmax(G["PL"][valide], 1)
        runs, s = [], 0
        for i in range(1, len(z) + 1):
            if i == len(z) or lab[i] != lab[s]:
                runs.append([s, i, lab[s]]); s = i
        n_min = int(round(LONGUEUR_MIN_M / PAS))
        n_min_prot = int(round(LONGUEUR_MIN_PROTEGEE_M / PAS))
        protegees = {LITHOS.index(l) for l in LITHOS_PROTEGEES if l in LITHOS}

        def regrouper(runs):
            # même lithologie, ou lithologies protégées adjacentes -> une seule zone minéralisée,
            # étiquetée par la lithologie protégée la plus longue (r[3] : longueur par lithologie)
            out = []
            for s0, s1, lab, L in runs:
                if out and (lab == out[-1][2] or (lab in protegees and out[-1][2] in protegees)):
                    o = out[-1]; o[1] = s1
                    for k, v in L.items():
                        o[3][k] = o[3].get(k, 0) + v
                    o[2] = max(o[3], key=o[3].get)
                else:
                    out.append([s0, s1, lab, dict(L)])
            return out

        runs = regrouper([[s0, s1, lab, {lab: s1 - s0}] for s0, s1, lab in runs])
        while len(runs) > 1:
            courts = [j for j, r in enumerate(runs)
                      if r[2] == -1 or r[1] - r[0] < (n_min_prot if r[2] in protegees else n_min)]
            if not courts:
                break
            j = courts[0]
            # fusion de préférence dans un voisin non protégé, pour ne pas étendre une zone minéralisée
            prec_ok = j > 0 and runs[j - 1][2] not in protegees
            suiv_ok = j < len(runs) - 1 and runs[j + 1][2] not in protegees
            if j > 0 and (prec_ok or not suiv_ok):
                runs[j - 1][1] = runs[j][1]
            else:
                runs[j + 1][0] = runs[j][0]
            runs.pop(j)
            runs = regrouper(runs)
        intervalles = [(de + r[0] * PAS, min(a, de + r[1] * PAS), r[2] if r[2] in protegees else None) for r in runs]
    lignes = [s for d0, d1, i in intervalles if (s := stats(z, G, d0, d1, fenetres, hole, i))]
    return pd.DataFrame(lignes)

def zones_interet(reg, lith=None):
    """Applique les seuils au log régulier et, si fourni, au log lithologique
    (qui conserve les passes courtes, p. ex. un filon de 60 cm, sans les moyenner sur un pas fixe)."""
    def filtrer(log):
        alt = log.Alteration_pred.fillna("")
        k = ((log.Sulf_pct_pred >= SEUIL_SULF_INTERET) | (log.Veines_m_pred >= SEUIL_VEINES_INTERET) |
             (alt.str.contains("silicification") & alt.str.contains("sericite")))
        return log[k]
    zi = [filtrer(reg).assign(Log="régulier")]
    if lith is not None:
        zi.append(filtrer(lith).assign(Log="lithologique"))
    return pd.concat(zi, ignore_index=True).sort_values(["From", "Log"]).reset_index(drop=True)


def configurer_carottes(meta):
    """Applique le meta du modele carottes (listes de classes, taille, sens des rangees)."""
    global LITHOS, ALTERATIONS, OXYDATION, IMG_SIZE_CAROTTES, ORDRE_RANGEES, SENS_LECTURE
    LITHOS = list(meta["lithos"])
    ALTERATIONS = list(meta.get("alterations", ALTERATIONS))
    OXYDATION = list(meta.get("oxydation", OXYDATION))
    IMG_SIZE_CAROTTES = int(meta.get("img_size", 160))
    ORDRE_RANGEES = meta.get("ordre_rangees", ORDRE_RANGEES)
    SENS_LECTURE = meta.get("sens_lecture", SENS_LECTURE)


def predire_tuiles(modele, imgs, batch=32):
    X = np.stack([cv2.resize(i, (IMG_SIZE_CAROTTES, IMG_SIZE_CAROTTES), interpolation=cv2.INTER_AREA).astype(np.float32)
                  for i in imgs])
    return [np.asarray(o) for o in modele.predict(X, batch_size=batch, verbose=0)]


def preparer_caisse(img, recadrage=None):
    """Recadrage (x0, y0, x1, y1) facultatif et sens de lecture, comme charger_caisse()."""
    if recadrage is not None and all(v is not None and not pd.isna(v) for v in recadrage):
        x0, y0, x1, y1 = (int(v) for v in recadrage)
        img = img[y0:y1, x0:x1]
    if SENS_LECTURE == "droite_gauche":
        img = img[:, ::-1].copy()
    return img


def analyser_caisse_image(img, de, a, n_rangees, modele, hole_id="?", photo="?", detecteur_fractures=None):
    """Equivalent de analyser_caisse() du notebook, a partir d'une image deja preparee."""
    tuiles, rangees, mpp = decouper_caisse(img, de, a, int(n_rangees))
    pl, pa, ps, pv, po = predire_tuiles(modele, [t["img"] for t in tuiles])
    df = pd.DataFrame([{k: t[k] for k in ["rangee", "x0", "x1", "y0", "y1", "de", "a"]} for t in tuiles])
    df["hole_id"], df["photo"] = hole_id, photo
    df["p_litho"], df["p_alt"], df["p_ox"] = list(pl), list(pa), list(po)
    df["sulf_pct"], df["veines_m"] = ps[:, 0], pv[:, 0]
    df["sulf_image_pct"] = [sulfures_image(t["img"]) for t in tuiles]
    df["vide"] = [fraction_vide(t["img"]) for t in tuiles]
    if detecteur_fractures is None:
        try:
            from fractures_obliques import detecter_fractures as detecteur_fractures
        except ImportError:
            detecteur_fractures = None
    fr = detecteur_fractures(img, rangees, de, mpp) if detecteur_fractures else []
    return df, fr, rangees, mpp


def superposer_lithologies(img, tdf, couleurs):
    """Tuiles colorees par lithologie predite (comme afficher_caisse())."""
    ov = img.copy()
    for _, t in tdf.iterrows():
        c = couleurs[LITHOS[int(np.argmax(t.p_litho))]]
        cv2.rectangle(ov, (int(t.x0), int(t.y0)), (int(t.x1) - 1, int(t.y1) - 1), c, -1)
    return cv2.addWeighted(img, 0.55, ov, 0.45, 0)


def couleurs_lithos():
    import matplotlib.pyplot as plt
    return {l: tuple(int(255 * v) for v in plt.cm.tab20(i % 20)[:3]) for i, l in enumerate(LITHOS)}


def decrire_intervalle(r):
    """Phrase de log redigee pour un intervalle du log lithologique."""
    nom, desc = info_litho(r["Litho_pred"])
    alts = [x for x in str(r["Alteration_pred"]).split(";") if x and x != "aucune"]
    v = lambda x, d=1: f"{x:.{d}f}".replace(".", ",")
    court = lambda x: (ALTERATION_INFO.get(x, "").split(":")[0].split(".")[0].strip() or x)
    ox = {"oxyde": "oxydée", "transition": "en zone de transition", "frais": "fraîche"}.get(r["Oxydation_pred"], r["Oxydation_pred"])
    t = [f"**{v(r['From'], 2)} – {v(r['To'], 2)} m : {nom}** (confiance {r['Confiance']:.0%}). {desc}"]
    if alts:
        t.append("Altération : " + " ; ".join(f"{x} ({court(x).lower()})" for x in alts) + ".")
    else:
        t.append("Pas d'altération marquée prédite.")
    t.append(f"Sulfures estimés {v(r['Sulf_pct_pred'])} % (indice couleur {v(r['Sulf_pct_image'])} %), "
             f"veines de quartz {v(r['Veines_m_pred'])} /m, roche {ox}"
             + (f", RQD {r['RQD_est_pct']:.0f} %." if pd.notna(r.get("RQD_est_pct")) else "."))
    if r["Litho_pred"] in LITHOS_PROTEGEES or r["Confiance_mineralise"] >= 0.5:
        t.append(f"Zone potentiellement minéralisée (confiance minéralisée {r['Confiance_mineralise']:.0%}).")
    return " ".join(t)


def analyser_sondage_images(caisses, modele, hole_id="NOUVEAU"):
    """caisses : liste de dict {img, de, a, n_rangees, photo, recadrage?}. Retourne logs et details."""
    dfs, frs, apercus = [], [], []
    for c in sorted(caisses, key=lambda c: c["de"]):
        img = preparer_caisse(c["img"], c.get("recadrage"))
        tdf, fr, rangees, mpp = analyser_caisse_image(img, c["de"], c["a"], c["n_rangees"], modele, hole_id, c.get("photo", "?"))
        dfs.append(tdf); frs += fr
        apercus.append((c.get("photo", "?"), img, tdf, rangees))
    tdf = pd.concat(dfs, ignore_index=True)
    de, a = float(min(c["de"] for c in caisses)), float(max(c["a"] for c in caisses))
    lith = construire_log(tdf, frs, de, a, hole_id, "lithologique")
    reg = construire_log(tdf, frs, de, a, hole_id, "regulier")
    zi = zones_interet(reg, lith)
    return {"tuiles": tdf, "fractures": sorted(frs), "de": de, "a": a, "lith": lith, "reg": reg, "zones": zi,
            "rqd_global": rqd(sorted(frs), de, a), "apercus": apercus}


def concordance(log_pred, log_geol):
    """Concordance lithologique ponderee en metres (log_geol : colonnes de, a, litho)."""
    z = np.arange(log_pred.From.min(), log_pred.To.max(), PAS) + PAS / 2

    def lit(df, d, a, c):
        out = np.array([None] * len(z), dtype=object)
        for _, r in df.iterrows():
            out[(z >= r[d]) & (z < r[a])] = None if pd.isna(r[c]) else str(r[c]).strip().lower()
        return out
    p, g = lit(log_pred, "From", "To", "Litho_pred"), lit(log_geol, "de", "a", "litho")
    k = np.array([x is not None and y is not None for x, y in zip(p, g)])
    return float((p[k] == g[k]).mean()) if k.any() else float("nan")


# ======================================================================================
# PARTIE 3 - PLAN D'ECHANTILLONNAGE
# ======================================================================================
def plan_echantillonnage(lith, zones, de, a, l_min=1.5, l_max=5.0, separer_courts_mineralises=True,
                         prefixe="ECH", qaqc_tous=None, qaqc_cycle=("Standard (CRM)", "Blanc", "Duplicata"),
                         mode="variable"):
    """
    Plan d'echantillonnage a partir du log lithologique predit et des zones d'interet.
    - Les limites respectent les contacts lithologiques et les limites des zones d'interet.
    - Chaque unite est decoupee en echantillons egaux de longueur comprise entre l_min et l_max :
      au plus pres de l_min dans les zones mineralisees / d'interet, au plus pres de l_max ailleurs.
    - Une unite plus courte que l_min est rattachee a sa voisine, sauf une unite mineralisee si
      separer_courts_mineralises (elle garde son propre echantillon, signale hors norme).
    - qaqc_tous=N insere un controle (standard, blanc, duplicata a tour de role) tous les N echantillons.
    mode="fixe" : longueurs fixes, l_min dans les zones mineralisees / d'interet et l_max dans le sterile
      (ex. 0,5 m et 1,5 m). Coupure aux contacts ; le reliquat de fin d'unite est rattache au dernier
      echantillon s'il fait moins de la moitie de la longueur fixe, sinon il forme un echantillon signale.
    Retourne un DataFrame : Echantillon, HoleID, From, To, Longueur, Litho, Zone_interet, Type, Remarque.
    """
    fixe = mode == "fixe"
    if l_max <= l_min:
        raise ValueError("La longueur maximale doit etre superieure a la longueur minimale.")
    hole = str(lith["HoleID"].iloc[0]) if len(lith) else prefixe
    zi = [] if zones is None or zones.empty else list(zip(zones["From"], zones["To"]))
    bornes = {round(de, 2), round(a, 2)}
    bornes |= {round(float(x), 2) for x in pd.concat([lith["From"], lith["To"]]) if de < x < a}
    bornes |= {round(float(x), 2) for d0, d1 in zi for x in (d0, d1) if de < x < a}
    bornes = sorted(bornes)

    def litho_a(z):
        m = lith[(lith["From"] <= z) & (lith["To"] > z)]
        return str(m["Litho_pred"].iloc[0]) if len(m) else "?"

    unites = []
    for d0, d1 in zip(bornes[:-1], bornes[1:]):
        if d1 - d0 < 1e-6:
            continue
        z = (d0 + d1) / 2
        lit = litho_a(z)
        interet = any(z0 <= z < z1 for z0, z1 in zi)
        mine = interet or lit in LITHOS_PROTEGEES
        if unites and unites[-1]["lithos"].keys() == {lit} and unites[-1]["mine"] == mine:
            unites[-1]["To"] = d1; unites[-1]["lithos"][lit] += d1 - d0
        else:
            unites.append({"From": d0, "To": d1, "lithos": {lit: d1 - d0}, "mine": mine, "interet": interet,
                           "remarque": ""})
    # unites courtes : rattachement a une voisine (sauf mineralisees conservees)
    def voisins(i, meme_statut):
        c = [j for j in (i - 1, i + 1) if 0 <= j < len(unites)]
        return [j for j in c if unites[j]["mine"] == unites[i]["mine"]] if meme_statut else c

    seuil = lambda u: l_min if (u["mine"] or not fixe) else l_max / 2
    while len(unites) > 1:
        courtes = []
        for i, u in enumerate(unites):
            if u["To"] - u["From"] >= seuil(u) - 1e-9:
                continue
            if u["mine"] and separer_courts_mineralises:
                if voisins(i, True):          # passe mineralisee courte : regroupee avec la zone mineralisee voisine
                    courtes.append((i, voisins(i, True)))
            else:
                courtes.append((i, voisins(i, True) or voisins(i, False)))
        if not courtes:
            break
        i, cands = courtes[0]
        j = min(cands, key=lambda k: unites[k]["To"] - unites[k]["From"]) if unites[i]["mine"] else cands[0]
        u, v = unites[i], unites[j]
        v["From"], v["To"] = min(u["From"], v["From"]), max(u["To"], v["To"])
        for k, L in u["lithos"].items():
            v["lithos"][k] = v["lithos"].get(k, 0) + L
        if not u["mine"] and v["mine"] is False:
            v["remarque"] = "inclut une passe courte de " + ", ".join(sorted(u["lithos"]))
        v["mine"] |= u["mine"]; v["interet"] |= u["interet"]
        unites.pop(i)
    # decoupage en echantillons
    lignes = []
    v = lambda x: str(round(x, 2)).replace(".", ",")
    for u in unites:
        L = u["To"] - u["From"]
        lit_dom = max(u["lithos"], key=u["lithos"].get)
        if fixe:
            f = l_min if u["mine"] else l_max
            n = int(np.floor(L / f + 1e-9))
            reste = L - n * f
            coupes = [u["From"] + k * f for k in range(n + 1)]
            note_fin = ""
            if n == 0:
                coupes = [u["From"], u["To"]]
                note_fin = f"unité de {v(L)} m, plus courte que {v(f)} m"
            elif reste > 1e-6 and reste < f / 2 - 1e-9:
                coupes[-1] = u["To"]
                note_fin = f"reliquat de {v(reste)} m rattaché"
            elif reste > 1e-6:
                coupes.append(u["To"])
                note_fin = f"reliquat de {v(reste)} m en fin d'unité"
            if len(u["lithos"]) > 1 and u["mine"]:
                u["remarque"] = (u["remarque"] + "; " if u["remarque"] else "") + "zone : " + ", ".join(
                    f"{k} {v(x)} m" for k, x in sorted(u["lithos"].items(), key=lambda y: -y[1]))
            for k, (d0, d1) in enumerate(zip(coupes[:-1], coupes[1:])):
                d0, d1 = round(d0, 2), round(d1, 2)
                rem = "; ".join(x for x in [u["remarque"] if k == 0 else "", note_fin if k == len(coupes) - 2 else ""] if x)
                lignes.append({"HoleID": hole, "From": d0, "To": d1, "Longueur": round(d1 - d0, 2), "Litho": lit_dom,
                               "Zone_interet": "oui" if u["interet"] else "non",
                               "Type": "minéralisé / intérêt" if u["mine"] else "stérile", "Remarque": rem})
            continue
        if L < l_min - 1e-9:
            n = 1
            u["remarque"] = (u["remarque"] + "; " if u["remarque"] else "") + f"plus court que {str(l_min).replace('.', ',')} m : zone minéralisée isolée conservée"
        elif u["mine"]:
            n = max(1, int(np.floor(L / l_min + 1e-9)))
            n = max(n, int(np.ceil(L / l_max - 1e-9)))
        else:
            n = max(1, int(np.ceil(L / l_max - 1e-9)))
            n = max(1, min(n, int(np.floor(L / l_min + 1e-9))))
        pas = L / n
        if len(u["lithos"]) > 1 and u["mine"]:
            u["remarque"] = (u["remarque"] + "; " if u["remarque"] else "") + "zone : " + ", ".join(
                f"{k} {str(round(v, 2)).replace('.', ',')} m" for k, v in sorted(u["lithos"].items(), key=lambda x: -x[1]))
        for k in range(n):
            d0 = round(u["From"] + k * pas, 2)
            d1 = round(u["To"] if k == n - 1 else u["From"] + (k + 1) * pas, 2)
            lignes.append({"HoleID": hole, "From": d0, "To": d1, "Longueur": round(d1 - d0, 2), "Litho": lit_dom,
                           "Zone_interet": "oui" if u["interet"] else "non",
                           "Type": "minéralisé / intérêt" if u["mine"] else "stérile", "Remarque": u["remarque"]})
    # numerotation et controles QA/QC
    out, n_ech, n_ctrl = [], 0, 0
    for r in lignes:
        n_ech += 1
        out.append({"Echantillon": f"{prefixe}{len(out) + 1:04d}", **r})
        if qaqc_tous and n_ech % int(qaqc_tous) == 0:
            out.append({"Echantillon": f"{prefixe}{len(out) + 1:04d}", "HoleID": hole, "From": np.nan, "To": np.nan,
                        "Longueur": np.nan, "Litho": "", "Zone_interet": "", "Type": "contrôle QA/QC",
                        "Remarque": qaqc_cycle[n_ctrl % len(qaqc_cycle)]})
            n_ctrl += 1
    return pd.DataFrame(out, columns=["Echantillon", "HoleID", "From", "To", "Longueur", "Litho", "Zone_interet",
                                      "Type", "Remarque"])
