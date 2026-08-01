import cv2
import numpy as np
import json
import mysql.connector
import os
from insightface.app import FaceAnalysis
from numpy.linalg import norm
from dotenv import load_dotenv
import time
from datetime import datetime
import threading
from core.detection_yolo import (
    charger_modele_yolo,
    detecter_personnes,
    detecter_objets_interdits,
    CONFIDENCE_THRESHOLD,
)
from core.database import DatabaseManager, parse_forbidden_object_ids

load_dotenv()


def _indices_camera_a_tester():
    index_env = os.getenv("CAMERA_INDEX", "").strip()
    indices = []

    if index_env:
        try:
            indices.append(int(index_env))
        except ValueError:
            print(f"[WEBCAM] CAMERA_INDEX invalide: {index_env!r}")

    for index in (0, 1, 2):
        if index not in indices:
            indices.append(index)

    return indices


def _ouvrir_webcam():
    backend = cv2.CAP_AVFOUNDATION if hasattr(cv2, "CAP_AVFOUNDATION") else cv2.CAP_ANY

    for index in _indices_camera_a_tester():
        cap = cv2.VideoCapture(index, backend)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                print(f"[WEBCAM] Camera Mac ouverte avec l'index {index}")
                return cap, index

        cap.release()

    raise RuntimeError(
        "Impossible d'ouvrir la camera du Mac avec les index 0, 1 ou 2. "
        "Vérifiez l'autorisation caméra pour Terminal/Python, fermez Zoom/Meet/FaceTime, "
        "ou définissez CAMERA_INDEX avec le bon numéro."
    )


# ─────────────────────────────────────────────────────────────────────────────
# 1. RÉCUPÉRATION DES VISAGES DEPUIS MYSQL
# ─────────────────────────────────────────────────────────────────────────────
def charger_encodages_connus():
    try:
        conn = mysql.connector.connect(
            host=os.getenv("DB_HOST", "localhost"),
            port=int(os.getenv("DB_PORT", 8889)),
            user=os.getenv("DB_USER", "root"),
            password=os.getenv("DB_PASS", ""),
            database=os.getenv("DB_NAME", "surveillance_examens")
        )
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT cne, nom, prenom, encodage_visage FROM eleve WHERE encodage_visage IS NOT NULL")
        lignes = cursor.fetchall()
        conn.close()

        visages_connus = []
        for ligne in lignes:
            encodage_liste = json.loads(ligne['encodage_visage'])
            encodage_np = np.array(encodage_liste, dtype=np.float32)
            visages_connus.append({
                'cne': ligne['cne'],
                'nom_complet': f"{ligne['prenom']} {ligne['nom']}",
                'encodage': encodage_np
            })

        print(f"{len(visages_connus)} visages chargés depuis la base de données.")
        return visages_connus

    except Exception as e:
        print(f"Erreur de connexion à la base de données : {e}")
        return []


# ─────────────────────────────────────────────────────────────────────────────
# 2. COMPARAISON DE VISAGES
# ─────────────────────────────────────────────────────────────────────────────
def calculer_similarite(encodage_camera, encodage_bdd):
    produit_scalaire = np.dot(encodage_camera, encodage_bdd)
    norme_camera = norm(encodage_camera)
    norme_bdd    = norm(encodage_bdd)
    if norme_camera == 0 or norme_bdd == 0:
        return 0.0
    return produit_scalaire / (norme_camera * norme_bdd)


# ─────────────────────────────────────────────────────────────────────────────
# 3. ENREGISTREMENT ALERTES MYSQL
# ─────────────────────────────────────────────────────────────────────────────
def _connexion_bdd():
    return mysql.connector.connect(
        host=os.getenv("DB_HOST", "localhost"),
        port=int(os.getenv("DB_PORT", 8889)),
        user=os.getenv("DB_USER", "root"),
        password=os.getenv("DB_PASS", ""),
        database=os.getenv("DB_NAME", "surveillance_examens")
    )


def enregistrer_alerte_bdd(description, id_session, type_alerte="Intrus Detecte", id_objet=None, chemin_image=None):
    """Enregistre une alerte dans la table `alerte` liée à l'id_session actif."""
    try:
        conn = _connexion_bdd()
        cursor = conn.cursor()
        date_heure_actuelle = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        sql = """
            INSERT INTO alerte
                (id_session, type_alerte, date_heure, description, id_eleve, id_objet, chemin_image)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
        """
        valeurs = (id_session, type_alerte, date_heure_actuelle, description, None, id_objet, chemin_image)
        cursor.execute(sql, valeurs)
        conn.commit()
        conn.close()
        print(f"[MYSQL] Alerte '{type_alerte}' enregistrée avec image à {date_heure_actuelle}")
    except Exception as e:
        print(f"Erreur MySQL : {e}")


def _filtrer_objets_selectionnes(db_manager, id_session, objets_detectes):
    objets_valides = []
    for objet in objets_detectes:
        nom_detecte = objet.get("nom_objet") or objet.get("display_label") or objet.get("label") or objet.get("class_name")
        autorise, id_objet, nom_objet = db_manager.is_object_allowed_for_alert(id_session, nom_detecte)
        print(
            "[YOLO OBJET] "
            f"detecte={nom_detecte}, normalise={nom_objet}, id_objet={id_objet}, "
            f"session_active={id_session}, decision={'alerte' if autorise else 'ignore'}"
        )
        if autorise:
            objet["id_objet"] = id_objet
            objet["nom_objet"] = nom_objet
            objet["display_label"] = nom_objet
            objets_valides.append(objet)
    return objets_valides


# ─────────────────────────────────────────────────────────────────────────────
# 4. GÉNÉRATEUR DE FRAMES PRINCIPAL (pour Streamlit)
# ─────────────────────────────────────────────────────────────────────────────
def generer_frames(visages_connus, app, stop_event, id_session, liste_objets_interdits=[]):
    """
    Générateur qui capture la webcam frame par frame.

    Applique en parallèle :
      - Reconnaissance faciale (InsightFace)
      - Comptage de personnes      (YOLO – classe 0)
      - Détection objets interdits (YOLO – Dynamique)  ← NOUVEAU

    Retourne un tuple :
        (frame_rgb, alerte_intrus, message_intrus,
         nombre_eleves, objets_interdits_detectes)

    stop_event : threading.Event() — mettre stop_event.set() pour arrêter.
    """
    # ── Paramètres ────────────────────────────────────────────────────────────
    SEUIL_SIMILARITE   = 0.5
    DELAI_ALERTE       = 5       # secondes entre deux alertes BDD (intrus)
    DELAI_ALERTE_OBJET = 10      # secondes entre deux alertes BDD (objet)
    TEMPS_CONFIRMATION = 1.5     # secondes avant de déclencher l'alerte intrus
    ids_objets_session = parse_forbidden_object_ids(liste_objets_interdits)
    db_manager = DatabaseManager()
    print(f"[SESSION] id_session={id_session}, liste_objets_interdits={ids_objets_session}")

# ── Chargement YOLO ───────────────────────────────────────────────────────
    print("Chargement du modèle YOLO...")
    model_yolo = charger_modele_yolo()

    SKIP_FRAMES_YOLO   = 10   # on réexécute YOLO toutes les 30 frames (~1 s à 30 fps)
    dernieres_boxes_yolo   = []
    derniers_objets_interdits = []
    nombre_eleves = 0

    # ── Webcam Mac locale ─────────────────────────────────────────────────────
    cap, camera_index = _ouvrir_webcam()
    print(f"[WEBCAM] Surveillance demarree avec la camera Mac index {camera_index}")

    # ── État ──────────────────────────────────────────────────────────────────
    dernier_temps_alerte       = 0
    dernier_temps_alerte_objet = 0
    temps_debut_inconnu        = None
    dernier_temps_vu           = time.time()

    frame_count          = 0
    faces_actuelles      = []
    traitement_en_cours  = False

    def analyser_frame(frame_reduite):
        nonlocal faces_actuelles, traitement_en_cours
        faces_actuelles     = app.get(frame_reduite)
        traitement_en_cours = False

    # ─────────────────────────────────────────────────────────────────────────
    try:
        while not stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            objets_interdits_detectes = list(derniers_objets_interdits)

            # ── Comptage personnes toutes les SKIP_FRAMES_YOLO frames ─────────
            if frame_count % SKIP_FRAMES_YOLO == 0:
                # --- Personnes ---
                resultats_yolo = detecter_personnes(model_yolo, frame)
                dernieres_boxes_yolo = resultats_yolo.boxes.xyxy.cpu().numpy()
                nombre_eleves        = len(dernieres_boxes_yolo)

                
                # Inférence séparée et optimisée selon la configuration de la session.
                # Si la session n'a aucun objet sélectionné, aucune alerte objet n'est possible.
                if ids_objets_session:
                    objets_detectes_bruts = detecter_objets_interdits(model_yolo, frame, ids_objets_session)
                    derniers_objets_interdits = _filtrer_objets_selectionnes(
                        db_manager,
                        id_session,
                        objets_detectes_bruts,
                    )
                else:
                    derniers_objets_interdits = []
                objets_interdits_detectes = list(derniers_objets_interdits)

            # ── InsightFace toutes les 20 frames (thread) ─────────────────────
            if frame_count % 20 == 0 and not traitement_en_cours:
                frame_petite = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
                traitement_en_cours = True
                threading.Thread(
                    target=analyser_frame, args=(frame_petite,), daemon=True
                ).start()

            inconnu_detecte   = False
            alerte_declenchee = False
            message_alerte    = ""

            # ── Dessin : cadres personnes (YOLO orange) ───────────────────────
            for box in dernieres_boxes_yolo:
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 165, 0), 2)
                cv2.putText(frame, "Eleve", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 165, 0), 1)

            cv2.putText(frame, f"Nombre total: {nombre_eleves}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 165, 0), 2)

            # ── Dessin : objets interdits détectés par le modèle YOLO11 personnalisé ──
            # Boîte rouge épaisse et label lisible avec fond rempli pour garder
            # le texte visible quelle que soit la luminosité de la vidéo.
            for objet in objets_interdits_detectes:
                bbox = objet.get("bbox") or objet.get("box")
                if not bbox:
                    continue

                x1, y1, x2, y2 = map(int, bbox)
                label = (
                    objet.get("display_label")
                    or objet.get("label")
                    or objet.get("class_name")
                    or objet.get("classe")
                )
                if label not in {"Smartphone", "Ecouteurs", "Calculatrice"}:
                    continue
                confidence = float(objet.get("confidence", objet.get("conf", 0.0)))
                texte = f"{label} {confidence:.2f}"

                couleur_alerte = (0, 0, 255)
                couleur_texte = (255, 255, 255)
                police = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.9
                epaisseur_texte = 2
                marge = 6

                cv2.rectangle(frame, (x1, y1), (x2, y2), couleur_alerte, 3)

                (largeur_texte, hauteur_texte), baseline = cv2.getTextSize(
                    texte, police, font_scale, epaisseur_texte
                )
                hauteur_fond = hauteur_texte + baseline + (marge * 2)
                largeur_fond = largeur_texte + (marge * 2)

                # Placer le label au-dessus de la boîte si possible, sinon
                # l'afficher à l'intérieur de la boîte, en haut.
                label_y1 = y1 - hauteur_fond
                if label_y1 < 0:
                    label_y1 = y1
                    label_y2 = min(y2, y1 + hauteur_fond)
                else:
                    label_y2 = y1

                label_x1 = max(0, x1)
                label_x2 = min(frame.shape[1] - 1, label_x1 + largeur_fond)

                cv2.rectangle(frame, (label_x1, label_y1), (label_x2, label_y2), couleur_alerte, -1)
                cv2.putText(
                    frame,
                    texte,
                    (label_x1 + marge, label_y2 - baseline - marge),
                    police,
                    font_scale,
                    couleur_texte,
                    epaisseur_texte
                )

            # Pas de bannière rouge pour les objets interdits : seuls les
            # rectangles YOLO dessinés sur la vidéo sont affichés.
            if objets_interdits_detectes:
                temps_actuel = time.time()
                if (temps_actuel - dernier_temps_alerte_objet) > DELAI_ALERTE_OBJET:
                    # 1. Sauvegarde de la frame (Preuve visuelle)
                    os.makedirs("data/preuves_alertes", exist_ok=True)
                    nom_img = f"data/preuves_alertes/objet_{int(temps_actuel)}.jpg"
                    cv2.imwrite(nom_img, frame) 
                    
                    # 2. Enregistrement BDD avec le vrai id_objet de la table objet_interdit.
                    premier_objet = derniers_objets_interdits[0]
                    alerte_creee = db_manager.create_forbidden_object_alert(
                        id_session=id_session,
                        object_name=premier_objet.get("nom_objet") or premier_objet.get("display_label"),
                        chemin_image=nom_img,
                        id_eleve=None,
                    )
                    if alerte_creee:
                        dernier_temps_alerte_objet = temps_actuel

            # ── Reconnaissance faciale (InsightFace) ──────────────────────────
            for face in faces_actuelles:
                bbox             = (face.bbox * 4).astype(int)
                encodage_actuel  = face.embedding
                meilleur_nom     = "Inconnu"
                meilleure_sim    = -1

                for visage_bdd in visages_connus:
                    sim = calculer_similarite(encodage_actuel, visage_bdd['encodage'])
                    if sim > meilleure_sim:
                        meilleure_sim = sim
                        meilleur_nom  = visage_bdd['nom_complet']

                if meilleure_sim >= SEUIL_SIMILARITE:
                    texte  = f"{meilleur_nom} ({meilleure_sim:.2f})"
                    couleur = (0, 255, 0)
                else:
                    texte   = "Inconnu"
                    couleur = (0, 0, 255)
                    inconnu_detecte = True

                cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), couleur, 2)
                cv2.putText(frame, texte, (bbox[0], bbox[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, couleur, 2)

            # ── Gestion confirmation intrus ────────────────────────────────────
            if inconnu_detecte:
                dernier_temps_vu = time.time()
                if temps_debut_inconnu is None:
                    temps_debut_inconnu = time.time()
                elif (time.time() - temps_debut_inconnu) >= TEMPS_CONFIRMATION:
                    alerte_declenchee = True
            else:
                if (time.time() - dernier_temps_vu) > 1.0:
                    temps_debut_inconnu = None

            # ── Bandeau rouge intrus ───────────────────────────────────────────
            if alerte_declenchee:
                largeur = frame.shape[1]
                cv2.rectangle(frame, (0, 0), (largeur, 60), (0, 0, 255), -1)
                cv2.putText(frame, "!!! ALERTE : INTRUS DETECTE !!!",
                            (largeur // 2 - 200, 40),
                            cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 2)
                message_alerte = "Intrus détecté !"

                temps_actuel = time.time()
                if (temps_actuel - dernier_temps_alerte) > DELAI_ALERTE:
                    # 1. Sauvegarde de la frame (Preuve visuelle)
                    os.makedirs("data/preuves_alertes", exist_ok=True)
                    nom_img = f"data/preuves_alertes/intrus_{int(temps_actuel)}.jpg"
                    cv2.imwrite(nom_img, frame)
                    
                    # 2. Enregistrement BDD
                    enregistrer_alerte_bdd(
                        "Un visage inconnu a ete detecte par la camera.",
                        id_session=id_session,
                        type_alerte="Intrus Detecte",
                        chemin_image=nom_img
                    )
                    dernier_temps_alerte = temps_actuel

            # Conversion BGR → RGB pour Streamlit
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            yield (
                frame_rgb,
                alerte_declenchee,
                message_alerte,
                nombre_eleves,
                objets_interdits_detectes,
            )

    finally:
        cap.release()


# ─────────────────────────────────────────────────────────────────────────────
# 5. CHARGEMENT DU MODÈLE INSIGHTFACE (mis en cache par Streamlit dans main.py)
# ─────────────────────────────────────────────────────────────────────────────
def charger_modele():
    app = FaceAnalysis(name='buffalo_l')
    app.prepare(ctx_id=0, det_size=(640, 640))
    return app
