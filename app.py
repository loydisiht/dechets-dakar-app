"""
Application de démonstration : détection de déchets urbains.

Les modèles YOLOv8 (n et s), entraînés sur TACO regroupé en 4 classes, sont exportés au
format ONNX et exécutés avec ONNX Runtime sur processeur, sans PyTorch.

Lancement en local :  streamlit run app.py
"""
import os
import time

import cv2
import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image, ImageOps

CLASSES = ["plastique", "metal", "papier_carton", "verre"]
COULEURS = [(220, 40, 40), (230, 190, 30), (30, 190, 220), (60, 200, 60)]  # RGB, même ordre que CLASSES
TAILLE = 640                      # taille d'entrée des modèles (640 x 640)
DOSSIER = os.path.dirname(os.path.abspath(__file__))
MODELES = {
    "YOLOv8n (le plus rapide)": "yolov8n.onnx",
    "YOLOv8s (plus gros, plus lent)": "yolov8s.onnx",
    "YOLOv8s fine-tuné Dakar (meilleur)": "yolov8s_dakar.onnx",
    "YOLOv8s fine-tuné Dakar 2 (anciens + nouveaux)": "yolov8s_dakar2.onnx",
}


# ----------------------------------------------------------------------------
# Chargement du modèle (mis en cache : il n'est chargé qu'une fois)
# ----------------------------------------------------------------------------
@st.cache_resource
def charger_modele(fichier):
    return ort.InferenceSession(os.path.join(DOSSIER, fichier), providers=["CPUExecutionProvider"])


# ----------------------------------------------------------------------------
# Prétraitement : l'image est mise à l'échelle sans déformation puis centrée
# sur un carré gris de 640 x 640 (technique du « letterbox »)
# ----------------------------------------------------------------------------
def letterbox(image_rgb, taille=TAILLE):
    h, w = image_rgb.shape[:2]
    echelle = min(taille / h, taille / w)
    nh, nw = int(round(h * echelle)), int(round(w * echelle))
    redim = cv2.resize(image_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((taille, taille, 3), 114, dtype=np.uint8)
    pad_x, pad_y = (taille - nw) // 2, (taille - nh) // 2
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = redim
    return canvas, echelle, pad_x, pad_y


# ----------------------------------------------------------------------------
# Suppression des doublons (NMS) : quand plusieurs boîtes se chevauchent trop
# (IoU élevé), on garde seulement celle qui a la meilleure confiance
# ----------------------------------------------------------------------------
def nms(boites, scores, seuil_iou):
    ordre = scores.argsort()[::-1]            # du score le plus haut au plus bas
    gardees = []
    while ordre.size > 0:
        i = ordre[0]
        gardees.append(i)
        if ordre.size == 1:
            break
        reste = ordre[1:]
        x1 = np.maximum(boites[i, 0], boites[reste, 0])
        y1 = np.maximum(boites[i, 1], boites[reste, 1])
        x2 = np.minimum(boites[i, 2], boites[reste, 2])
        y2 = np.minimum(boites[i, 3], boites[reste, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)        # aire commune
        aire_i = (boites[i, 2] - boites[i, 0]) * (boites[i, 3] - boites[i, 1])
        aire_r = (boites[reste, 2] - boites[reste, 0]) * (boites[reste, 3] - boites[reste, 1])
        iou = inter / (aire_i + aire_r - inter + 1e-9)                       # aire commune / aire totale
        ordre = reste[iou <= seuil_iou]
    return gardees


# ----------------------------------------------------------------------------
# Détection : prétraitement, passage dans le modèle, décodage des boîtes
# ----------------------------------------------------------------------------
def detecter(session, image_rgb, seuil_conf=0.25, seuil_iou=0.45):
    h, w = image_rgb.shape[:2]
    canvas, echelle, pad_x, pad_y = letterbox(image_rgb)
    entree = canvas.astype(np.float32) / 255.0                       # valeurs entre 0 et 1
    entree = np.transpose(entree, (2, 0, 1))[None]                   # forme (1, 3, 640, 640)
    sortie = session.run(None, {session.get_inputs()[0].name: entree})[0]
    pred = sortie[0].T                                               # (8400, 4 + nombre de classes)

    scores_classes = pred[:, 4:]
    confiance = scores_classes.max(axis=1)
    classes = scores_classes.argmax(axis=1)
    garde = confiance >= seuil_conf                                  # on écarte les détections peu sûres
    pred, confiance, classes = pred[garde], confiance[garde], classes[garde]
    if len(pred) == 0:
        return []

    # Le modèle donne (centre x, centre y, largeur, hauteur) dans le carré 640 x 640.
    # On passe en (x1, y1, x2, y2) puis on revient aux coordonnées de la photo d'origine.
    cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    boites = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
    boites[:, [0, 2]] = (boites[:, [0, 2]] - pad_x) / echelle
    boites[:, [1, 3]] = (boites[:, [1, 3]] - pad_y) / echelle
    boites[:, [0, 2]] = boites[:, [0, 2]].clip(0, w)
    boites[:, [1, 3]] = boites[:, [1, 3]].clip(0, h)

    # NMS séparé pour chaque classe : on décale les boîtes de classes différentes
    # pour qu'elles ne se chevauchent jamais
    decalage = classes[:, None] * 10000.0
    indices = nms(boites + decalage, confiance, seuil_iou)
    return [(boites[i], int(classes[i]), float(confiance[i])) for i in indices]


# ----------------------------------------------------------------------------
# Dessin des boîtes sur la photo
# ----------------------------------------------------------------------------
def dessiner(image_rgb, detections):
    image = image_rgb.copy()
    epaisseur = max(2, int(round(max(image.shape[:2]) / 400)))
    taille_texte = max(0.5, max(image.shape[:2]) / 1400)
    for (x1, y1, x2, y2), c, conf in detections:
        couleur = COULEURS[c]
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(image, p1, p2, couleur, epaisseur)
        texte = f"{CLASSES[c]} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(texte, cv2.FONT_HERSHEY_SIMPLEX, taille_texte, 1)
        y_texte = max(p1[1], th + 4)
        cv2.rectangle(image, (p1[0], y_texte - th - 4), (p1[0] + tw + 4, y_texte), couleur, -1)
        cv2.putText(image, texte, (p1[0] + 2, y_texte - 3), cv2.FONT_HERSHEY_SIMPLEX,
                    taille_texte, (0, 0, 0), 1, cv2.LINE_AA)
    return image


# ----------------------------------------------------------------------------
# Interface Streamlit
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Détection de déchets urbains", layout="wide")
st.title("Détection intelligente de déchets urbains")
st.caption(
    "Mémoire de L3 DSBD, ISI Dakar. Modèles YOLOv8 entraînés sur TACO (4 classes), "
    "exécutés au format ONNX sur processeur."
)

disponibles = {nom: f for nom, f in MODELES.items() if os.path.exists(os.path.join(DOSSIER, f))}
if not disponibles:
    st.error("Aucun modèle trouvé : place yolov8n.onnx et/ou yolov8s.onnx dans le même dossier que app.py.")
    st.stop()

with st.sidebar:
    st.header("Réglages")
    cles = list(disponibles.keys())
    defaut = next((i for i, nom in enumerate(cles) if disponibles[nom] == "yolov8s_dakar2.onnx"), 0)
    choix = st.selectbox("Modèle", cles, index=defaut)

    seuil_conf = st.slider("Seuil de confiance", 0.05, 0.90, 0.25, 0.05,
                           help="Plus il est bas, plus le modèle propose de détections (et de fausses alertes).")
    seuil_iou = st.slider("Seuil de doublons (IoU)", 0.10, 0.90, 0.45, 0.05,
                          help="Au-delà de ce chevauchement, deux boîtes de même classe sont fusionnées.")
    st.markdown("**Classes** : " + ", ".join(CLASSES))

source = st.radio("Source de la photo", ["Téléverser une photo", "Prendre une photo"], horizontal=True)
if source == "Téléverser une photo":
    fichier = st.file_uploader("Dépose une photo de rue", type=["jpg", "jpeg", "png"])
else:
    fichier = st.camera_input("Prends une photo")

if fichier is not None:
    image = ImageOps.exif_transpose(Image.open(fichier)).convert("RGB")
    image.thumbnail((1600, 1600))                      # limite la taille pour garder une page fluide
    image_rgb = np.array(image)

    session = charger_modele(disponibles[choix])
    debut = time.perf_counter()
    detections = detecter(session, image_rgb, seuil_conf, seuil_iou)
    duree_ms = (time.perf_counter() - debut) * 1000

    col_a, col_b = st.columns(2)
    col_a.subheader("Photo d'origine")
    col_a.image(image_rgb, width="stretch")
    col_b.subheader("Détections")
    col_b.image(dessiner(image_rgb, detections), width="stretch")

    m1, m2 = st.columns(2)
    m1.metric("Objets détectés", len(detections))
    m2.metric("Temps de traitement", f"{duree_ms:.0f} ms")

    if detections:
        comptes = {nom: sum(1 for _, c, _ in detections if c == i) for i, nom in enumerate(CLASSES)}
        st.table({"Classe": list(comptes.keys()), "Nombre": list(comptes.values())})
    else:
        st.info("Aucune détection avec ce seuil de confiance. Essaie de baisser le seuil dans le menu de gauche.")

with st.expander("À propos et limites"):
    st.markdown(
        """
        - Les modèles sont entraînés sur le jeu **TACO** (photos de plusieurs pays), regroupé en 4 classes.
        - Sur des photos de rues de Dakar, les performances sont **nettement plus faibles** que sur TACO
          (AP50 moyen d'environ 0,10 sur plastique et papier_carton).
        - Le modèle rate de nombreux petits objets, fusionne parfois plusieurs objets d'un tas en une seule boîte
          et échoue souvent dans la pénombre.
        - Les classes **metal** et **verre** sont peu représentées : leurs résultats sont peu fiables.
        - Les photos sont traitées en mémoire pendant la session et ne sont pas enregistrées par l'application.
        """
    )
