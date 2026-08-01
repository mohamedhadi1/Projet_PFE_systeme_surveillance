from ultralytics import YOLO
import cv2
import numpy as np
import torch
from pathlib import Path
from core.database import normalize_forbidden_object_name

RACINE_PROJET = Path(__file__).resolve().parents[1]
MODELE_COCO = RACINE_PROJET / "models" / "yolov8n.pt"

# Modèle YOLO11 personnalisé entraîné pour les objets interdits d'examen.
# Garder ce chemin configurable simplifie le remplacement du modèle entraîné.
MODEL_PATH = "models/best_objets_interdits_yolo11.pt"
MODELE_PERSONNALISE = RACINE_PROJET / MODEL_PATH

_MODELES_CACHE = None

# ─────────────────────────────────────────────────────────────────────────────
# Classes YOLO concernées
# ─────────────────────────────────────────────────────────────────────────────
CLASSE_PERSONNE    = 0    # "person"

# Classes acceptées après mapping YOLO -> BD.
CLASSES_OBJETS_MODELE = [
    "calculator",
    "earphones",
    "smartphone",
]
CLASSES_OBJETS_INTERDITS = [
    "smartphone",
    "phone",
    "cell_phone",
    "mobile",
    "ecouteur",
    "ecouteurs",
    "headphones",
    "earphones",
    "earbuds",
    "calculator",
    "calculatrice",
]
LABELS_AFFICHAGE_OBJETS = {
    "calculator": "Calculatrice",
    "calculatrice": "Calculatrice",
    "earphones": "Ecouteurs",
    "headphones": "Ecouteurs",
    "earbuds": "Ecouteurs",
    "ecouteur": "Ecouteurs",
    "ecouteurs": "Ecouteurs",
    "smartphone": "Smartphone",
    "phone": "Smartphone",
    "cell_phone": "Smartphone",
    "mobile": "Smartphone",
}
SEUILS_CONFIANCE_OBJETS = {
    "calculator": 0.35,
    "calculatrice": 0.35,
    "earphones": 0.35,
    "headphones": 0.35,
    "earbuds": 0.35,
    "ecouteur": 0.35,
    "ecouteurs": 0.35,
    "smartphone": 0.35,
    "phone": 0.35,
    "cell_phone": 0.35,
    "mobile": 0.35,
}

# ─────────────────────────────────────────────────────────────────────────────
# Seuils optimisés  
# ─────────────────────────────────────────────────────────────────────────────
CONF_PERSONNE   = 0.5   # Confiance minimale pour valider une personne
CONFIDENCE_THRESHOLD = min(SEUILS_CONFIANCE_OBJETS.values())
CONF_OBJETS_INTERDITS = CONFIDENCE_THRESHOLD
IOU_GLOBAL      = 0.45   # Suppression des doublons (NMS)

# Filtres de taille pour les personnes (évite membres isolés)
MIN_HAUTEUR_RATIO_PERSONNE = 0.08   # 8 % de la hauteur de l'image
MIN_LARGEUR_RATIO_PERSONNE = 0.05   # 5 % de la largeur de l'image

# Filtres de taille pour les objets interdits.
MIN_LARGEUR_OBJET_PX = 12
MIN_HAUTEUR_OBJET_PX = 12
MIN_SURFACE_RATIO_OBJET = 0.00005


def _selectionner_device():
    """Utilise MPS sur Mac Apple Silicon si disponible, sinon le CPU."""
    if torch.backends.mps.is_available():
        print("[INFO] Accélération matérielle MPS activée.")
        return "mps"
    print("[INFO] MPS non disponible, utilisation du CPU.")
    return "cpu"


def _charger_modele(chemin_modele, device, chemin_yolo=None, afficher_classes=False):
    """Charge un modèle YOLO et le place sur le device choisi."""
    chemin_modele = Path(chemin_modele)

    if not chemin_modele.exists():
        raise FileNotFoundError(
            f"Modèle YOLO introuvable : {chemin_modele}. "
            "Vérifiez que le fichier existe ou modifiez MODEL_PATH dans core/detection_yolo.py."
        )

    try:
        model = YOLO(chemin_yolo or str(chemin_modele))
        model.to(device)
        if afficher_classes:
            print("YOLO prohibited model classes:", model.names)
        return model
    except Exception as exc:
        raise RuntimeError(
            f"Impossible de charger le modèle YOLO : {chemin_modele}. "
            "Vérifiez que le fichier .pt est valide et compatible avec ultralytics.YOLO."
        ) from exc


def charger_modele_yolo():
    """Charge les modèles YOLO nécessaires au projet (COCO + modèle personnalisé)."""
    global _MODELES_CACHE

    if _MODELES_CACHE is not None:
        return _MODELES_CACHE

    device = _selectionner_device()
    chemin_objets = MODELE_PERSONNALISE
    modele_personnes = _charger_modele(MODELE_COCO, device)

    modele_objets = None
    modele_personnalise_disponible = False
    if not chemin_objets.exists():
        print(f"Model file not found: {MODEL_PATH}")
    else:
        print(f"[INFO] Modèle objets interdits chargé : {chemin_objets}")
        # Forbidden-object YOLO11 model: calculator, earphones, smartphone.
        modele_objets = _charger_modele(chemin_objets, device, afficher_classes=True)
        modele_personnalise_disponible = True

    _MODELES_CACHE = {
        "personnes": modele_personnes,
        "objets_interdits": modele_objets,
        "modele_personnalise_disponible": modele_personnalise_disponible,
        "chemin_objets_interdits": chemin_objets,
    }

    return _MODELES_CACHE


def _extraire_modele_personnes(model):
    if isinstance(model, dict):
        return model["personnes"]
    return model


def _extraire_modele_objets(model=None):
    if model is None:
        model = charger_modele_yolo()
    if isinstance(model, dict):
        return model.get("objets_interdits")
    return model


def _normaliser_nom_classe(nom_classe):
    """Normalise les noms de classe YOLO pour accepter les variantes simples."""
    return str(nom_classe).strip().lower().replace(" ", "_")


def label_affichage_objet(nom_classe):
    nom_normalise = _normaliser_nom_classe(nom_classe)
    return LABELS_AFFICHAGE_OBJETS.get(nom_normalise, str(nom_classe))


def nom_bdd_objet(nom_classe):
    return normalize_forbidden_object_name(_normaliser_nom_classe(nom_classe).replace("_", " "))


def _mapping_classes_modele_personnalise(modele_objets):
    """
    Construit le mapping des classes interdites depuis les noms réels du modèle.
    Aucun ordre de classes n'est supposé manuellement.
    """
    noms_modele = getattr(modele_objets, "names", {}) or {}
    mapping_classes = {}

    if hasattr(noms_modele, "items"):
        items_noms = noms_modele.items()
    else:
        items_noms = enumerate(noms_modele)

    for classe_id, nom_classe in items_noms:
        nom_normalise = _normaliser_nom_classe(nom_classe)
        if nom_normalise in CLASSES_OBJETS_INTERDITS:
            mapping_classes[int(classe_id)] = nom_normalise

    return mapping_classes


def _nom_classe_depuis_modele(modele_objets, classe_id):
    noms_modele = getattr(modele_objets, "names", {}) or {}
    try:
        class_name = noms_modele[int(classe_id)]
    except (KeyError, IndexError, TypeError):
        return None
    return _normaliser_nom_classe(class_name)


def _bbox_objet_est_fiable(x1, y1, x2, y2, largeur_frame, hauteur_frame):
    largeur_box = max(0, x2 - x1)
    hauteur_box = max(0, y2 - y1)
    surface_box = largeur_box * hauteur_box
    surface_min = largeur_frame * hauteur_frame * MIN_SURFACE_RATIO_OBJET

    return (
        largeur_box >= MIN_LARGEUR_OBJET_PX
        and hauteur_box >= MIN_HAUTEUR_OBJET_PX
        and surface_box >= surface_min
    )


def detecter_personnes(model, frame):
    hauteur_frame, largeur_frame = frame.shape[:2]
    min_h = hauteur_frame * MIN_HAUTEUR_RATIO_PERSONNE
    min_w = largeur_frame * MIN_LARGEUR_RATIO_PERSONNE

    modele_personnes = _extraire_modele_personnes(model)

    resultats = modele_personnes.predict(
        source=frame,
        classes=[CLASSE_PERSONNE],
        conf=CONF_PERSONNE,
        iou=IOU_GLOBAL,
        verbose=False
    )

    resultat = resultats[0]

    if resultat.boxes is not None and len(resultat.boxes) > 0:
        boxes = resultat.boxes.xyxy.cpu().numpy()
        indices_valides = [
            i for i, box in enumerate(boxes)
            if (box[2] - box[0]) >= min_w and (box[3] - box[1]) >= min_h
        ]
        if len(indices_valides) < len(boxes):
            resultat = resultat[indices_valides]

    return resultat


# ─────────────────────────────────────────────────────────────────────────────
# Détection dynamique des objets interdits (Correction incluse)
# ─────────────────────────────────────────────────────────────────────────────
def detecter_objets_interdits(frame, conf=CONF_OBJETS_INTERDITS, ids_objets_db=None):
    """
    Détecte les objets interdits avec le modèle YOLO11 personnalisé.
    Retourne class name, confidence score et coordonnées bbox pour chaque alerte.
    """
    model = None
    if ids_objets_db is None:
        ids_objets_db = []

    # Permet detecter_objets_interdits(frame, conf=0.35) sans casser l'appel
    # existant detecter_objets_interdits(model_yolo, frame, liste_objets_interdits).
    if not hasattr(frame, "shape") and hasattr(conf, "shape"):
        model = frame
        frame = conf
        ids_objets_db = ids_objets_db or []
        conf = CONF_OBJETS_INTERDITS
    elif not isinstance(conf, (int, float)):
        conf = CONF_OBJETS_INTERDITS

    if frame is None or not hasattr(frame, "shape"):
        print("[YOLO DEBUG] Détection objets interdits ignorée: frame OpenCV invalide")
        return []

    hauteur_frame, largeur_frame = frame.shape[:2]
    
    # Extraction propre du modèle à utiliser
    modele_objets = _extraire_modele_objets(model)
    if modele_objets is None:
        print(f"Model file not found: {MODEL_PATH}")
        return []

    # Le modèle personnalisé ne contient que les objets interdits attendus.
    mapping_classes = _mapping_classes_modele_personnalise(modele_objets)

    if not mapping_classes:
        print(f"[YOLO DEBUG] Aucune classe interdite reconnue dans model.names: {getattr(modele_objets, 'names', {})}")
        return []

    # Inférence avec le modèle YOLO11 objets interdits et le seuil configuré.
    resultats = modele_objets.predict(
        source=frame,
        conf=conf,
        iou=IOU_GLOBAL,
        verbose=False
    )

    objets_detectes = []

    if not resultats or resultats[0].boxes is None:
        return objets_detectes

    resultat = resultats[0]
    boxes  = resultat.boxes.xyxy.cpu().numpy()
    confs  = resultat.boxes.conf.cpu().numpy()
    clss   = resultat.boxes.cls.cpu().numpy().astype(int)

    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = map(int, box)
        classe_id = int(clss[i])
        confidence_objet = float(confs[i])
        classe = _nom_classe_depuis_modele(modele_objets, classe_id)
        label = label_affichage_objet(classe) if classe else "unknown"
        nom_objet_bdd = nom_bdd_objet(classe) if classe else None

        print(
            "[YOLO DEBUG] "
            f"class_id={classe_id}, "
            f"class_name={classe}, "
            f"display_name={label}, "
            f"nom_bdd={nom_objet_bdd}, "
            f"confidence={confidence_objet:.2f}, "
            f"box=({x1}, {y1}, {x2}, {y2})"
        )

        if classe not in CLASSES_OBJETS_INTERDITS or not nom_objet_bdd:
            print(
                "[YOLO DEBUG] Détection rejetée: class not allowed "
                f"class_id={classe_id}, class_name={classe}"
            )
            continue

        seuil_classe = SEUILS_CONFIANCE_OBJETS[classe]
        if confidence_objet < seuil_classe:
            print(
                "[YOLO DEBUG] Détection rejetée: confidence too low "
                f"class_id={classe_id}, class_name={classe}, display_name={label}, "
                f"confidence={confidence_objet:.2f}, threshold={seuil_classe:.2f}, "
                f"box=({x1}, {y1}, {x2}, {y2})"
            )
            continue

        # Filtrage de sécurité sur la taille de la Bounding Box
        if not _bbox_objet_est_fiable(x1, y1, x2, y2, largeur_frame, hauteur_frame):
            print(
                "[YOLO DEBUG] Détection rejetée: bounding box too small "
                f"class_id={classe_id}, class_name={classe}, display_name={label}, "
                f"confidence={confidence_objet:.2f}, box=({x1}, {y1}, {x2}, {y2})"
            )
            continue

        print(
            "[YOLO DEBUG] Détection acceptée: "
            f"class_id={classe_id}, class_name={classe}, display_name={label}, nom_bdd={nom_objet_bdd}, "
            f"confidence={confidence_objet:.2f}, box=({x1}, {y1}, {x2}, {y2})"
        )

        objets_detectes.append({
            "class_name": classe,
            "display_name": label,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "classe": classe,
            "label": label,
            "display_label": label,
            "nom_objet": nom_objet_bdd,
            "confidence": confidence_objet,
            "conf": confidence_objet,
            "bbox": (x1, y1, x2, y2),
            "box": (x1, y1, x2, y2),
            "class_id": classe_id,
        })

    return objets_detectes
