import streamlit as st
from streamlit_option_menu import option_menu
import base64
import mysql.connector
import bcrypt
from core import database as db
import pandas as pd
from dotenv import load_dotenv
import cv2
import time
import os
import re
import numpy as np
from datetime import datetime
from insightface.app import FaceAnalysis
from core import moteur_video as rl
from fpdf import FPDF
import plotly.graph_objects as go



load_dotenv()

db_manager = db.DatabaseManager()
DATASET_PATH = "data/faces_dataset"
EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def email_valide(email):
    """Valide un email avec un contrôle simple côté interface."""
    return bool(EMAIL_REGEX.match(email.strip()))


@st.cache_resource
def charger_modele_visage():
    """Charge InsightFace une seule fois pour éviter de le réinitialiser à chaque soumission."""
    app = FaceAnalysis(name="buffalo_l")
    app.prepare(ctx_id=0, det_size=(640, 640))
    return app

def get_image_base64(chemin_image):
    """Fonction bach tkonverti tsawer l base64 bach ykhedmo f HTML dyal Streamlit"""
    try:
        with open(chemin_image, "rb") as f:
            return base64.b64encode(f.read()).decode()
    except Exception as e:
        return ""
def encoder_photos_uploadees(fichiers):
    """Retourne l'encodage facial moyen calculé depuis les photos envoyées."""
    app = charger_modele_visage()
    encodages = []
    erreurs = []

    for fichier in fichiers:
        contenu = np.frombuffer(fichier.getvalue(), dtype=np.uint8)
        image = cv2.imdecode(contenu, cv2.IMREAD_COLOR)

        if image is None:
            erreurs.append(f"{fichier.name} : image illisible")
            continue

        visages = app.get(image)
        if len(visages) == 0:
            erreurs.append(f"{fichier.name} : aucun visage détecté")
            continue

        encodages.append(visages[0].embedding)

    if not encodages:
        return None, erreurs

    return np.mean(encodages, axis=0).tolist(), erreurs


def sauvegarder_photos_eleve(cne, fichiers):
    """Enregistre les photos de l'élève dans data/faces_dataset/<CNE>/."""
    dossier_eleve = os.path.join(DATASET_PATH, cne)
    os.makedirs(dossier_eleve, exist_ok=True)

    chemins = []
    for index, fichier in enumerate(fichiers, start=1):
        extension = os.path.splitext(fichier.name)[1].lower() or ".jpg"
        chemin = os.path.join(dossier_eleve, f"{cne}_{index}{extension}")
        with open(chemin, "wb") as sortie:
            sortie.write(fichier.getvalue())
        chemins.append(chemin)

    return chemins


def _pdf_escape(texte):
    """Encode un texte pour une chaîne PDF compatible avec les polices standards."""
    texte = "" if pd.isna(texte) else str(texte)
    texte = texte.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    return texte.encode("cp1252", errors="replace")


def _ajouter_ligne_pdf(elements, texte, x, y, taille=10, police="F1"):
    elements.append(
        b"BT /%s %d Tf 1 0 0 1 %.2f %.2f Tm (%s) Tj ET"
        % (police.encode("ascii"), taille, x, y, _pdf_escape(texte))
    )


def generer_pdf_eleves(df_eleves):
    """Génère un PDF contenant la liste affichée des élèves (Format Paysage)."""
    largeur_page, hauteur_page = 842, 595  # Format paysage bach y9edna l'espace
    marge_x, marge_y = 42, 42
    y_depart = hauteur_page - marge_y
    hauteur_ligne = 18
    lignes_par_page = 25

    colonnes_export = ["ID", "Nom", "Prénom", "CNE", "Filière", "Section", "Encodé"]
    df_export = df_eleves.reindex(columns=colonnes_export).fillna("")
    pages = []
    lignes = df_export.to_dict("records")

    for page_index, debut in enumerate(range(0, max(len(lignes), 1), lignes_par_page), start=1):
        contenu = []
        y = y_depart

        _ajouter_ligne_pdf(contenu, "Liste des eleves autorises", marge_x, y, 16, "F2")
        y -= 24
        _ajouter_ligne_pdf(
            contenu,
            f"Genere le {datetime.now().strftime('%d/%m/%Y %H:%M')} - Total: {len(lignes)}",
            marge_x,
            y,
            9,
        )
        y -= 28

        # En-têtes espacées pour le mode paysage
        _ajouter_ligne_pdf(contenu, "ID", marge_x, y, 9, "F2")
        _ajouter_ligne_pdf(contenu, "Nom", marge_x + 40, y, 9, "F2")
        _ajouter_ligne_pdf(contenu, "Prenom", marge_x + 150, y, 9, "F2")
        _ajouter_ligne_pdf(contenu, "CNE", marge_x + 260, y, 9, "F2")
        _ajouter_ligne_pdf(contenu, "Filiere", marge_x + 360, y, 9, "F2")
        _ajouter_ligne_pdf(contenu, "Section", marge_x + 600, y, 9, "F2")
        _ajouter_ligne_pdf(contenu, "Encode", marge_x + 700, y, 9, "F2")
        y -= 12
        contenu.append(b"%.2f %.2f m %.2f %.2f l S" % (marge_x, y, largeur_page - marge_x, y))
        y -= 18

        lignes_page = lignes[debut:debut + lignes_par_page]
        if not lignes_page:
            _ajouter_ligne_pdf(contenu, "Aucun eleve a exporter.", marge_x, y, 10)

        for ligne in lignes_page:
            _ajouter_ligne_pdf(contenu, ligne.get("ID", ""), marge_x, y, 9)
            _ajouter_ligne_pdf(contenu, ligne.get("Nom", ""), marge_x + 40, y, 9)
            _ajouter_ligne_pdf(contenu, ligne.get("Prénom", ""), marge_x + 150, y, 9)
            _ajouter_ligne_pdf(contenu, ligne.get("CNE", ""), marge_x + 260, y, 9)
            # Limiter la longueur de la filière l 40 caractères bach matfotch l blassa dyalha
            _ajouter_ligne_pdf(contenu, str(ligne.get("Filière", ""))[:40], marge_x + 360, y, 9)
            _ajouter_ligne_pdf(contenu, ligne.get("Section", ""), marge_x + 600, y, 9)
            _ajouter_ligne_pdf(contenu, ligne.get("Encodé", ""), marge_x + 700, y, 9)
            y -= hauteur_ligne

        _ajouter_ligne_pdf(contenu, f"Page {page_index}", largeur_page - 86, 24, 8)
        pages.append(b"\n".join(contenu))

    objets = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        None,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
    ]

    page_refs = []
    for contenu_page in pages:
        stream = b"<< /Length %d >>\nstream\n%s\nendstream" % (len(contenu_page), contenu_page)
        objets.append(stream)
        contenu_ref = len(objets)
        # Modification de MediaBox l [0 0 842 595] (Paysage)
        objets.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 842 595] "
            b"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> "
            b"/Contents %d 0 R >>" % contenu_ref
        )
        page_refs.append(len(objets))

    objets[1] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (
        b" ".join(b"%d 0 R" % ref for ref in page_refs),
        len(page_refs),
    )

    pdf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for index, objet in enumerate(objets, start=1):
        offsets.append(len(pdf))
        pdf.extend(b"%d 0 obj\n%s\nendobj\n" % (index, objet))

    xref_position = len(pdf)
    pdf.extend(b"xref\n0 %d\n" % (len(objets) + 1))
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(b"%010d 00000 n \n" % offset)

    pdf.extend(
        b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF"
        % (len(objets) + 1, xref_position)
    )
    return bytes(pdf)
def generer_rapport_alerte_pdf(alerte):
    """Génère un rapport PDF détaillé pour une alerte spécifique (Mise en page stricte)."""
    class PDF(FPDF):
        def header(self):
            self.set_font('Arial', 'B', 16)
            self.cell(0, 10, "RAPPORT D'INCIDENT - SYSTEME DE SURVEILLANCE", border=0, ln=1, align='C')
            self.ln(5)

    pdf = PDF()
    pdf.add_page()

    # Nettoyage strict des caractères pour éviter les erreurs d'encodage FPDF
    def clean_text(text):
        if text is None: return "N/A"
        return str(text).encode('latin-1', 'replace').decode('latin-1')

    # Informations de l'alerte
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(40, 10, "Date & Heure :", 0, 0)
    pdf.set_font("Arial", '', 12)
    pdf.cell(0, 10, clean_text(alerte.get('date_heure', '')), 0, 1)

    pdf.set_font("Arial", 'B', 12)
    pdf.cell(40, 10, "Type d'Alerte :", 0, 0)
    pdf.set_font("Arial", '', 12)
    pdf.cell(0, 10, clean_text(alerte.get('type_alerte', '')), 0, 1)

    pdf.set_font("Arial", 'B', 12)
    pdf.cell(40, 10, "Filiere :", 0, 0)
    pdf.set_font("Arial", '', 12)
    pdf.cell(0, 10, clean_text(alerte.get('filiere', 'Inconnue')), 0, 1)

    pdf.set_font("Arial", 'B', 12)
    pdf.cell(40, 10, "Section :", 0, 0)
    pdf.set_font("Arial", '', 12)
    pdf.cell(0, 10, clean_text(alerte.get('section', 'Inconnue')), 0, 1)

    pdf.ln(5)
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 10, "Description :", 0, 1)
    pdf.set_font("Arial", '', 12)
    pdf.multi_cell(0, 10, clean_text(alerte.get('description', '')))

    # Preuve visuelle (Image)
    chemin_img = alerte.get('chemin_image')
    if chemin_img and os.path.exists(chemin_img):
        pdf.ln(10)
        pdf.set_font("Arial", 'B', 12)
        pdf.cell(0, 10, "PREUVE VISUELLE :", 0, 1)
        pdf.ln(2)
        # On limite la largeur à 160mm pour que l'image rentre parfaitement dans la page A4
        pdf.image(chemin_img, w=160)
    else:
        pdf.ln(10)
        pdf.set_font("Arial", 'I', 12)
        pdf.cell(0, 10, "(Aucune preuve visuelle disponible sur le serveur)", 0, 1)

    # Retourne les bytes prêts à être téléchargés par Streamlit
    pdf_bytes = pdf.output(dest="S")

    if isinstance(pdf_bytes, str):
            pdf_bytes = pdf_bytes.encode("latin-1")
    else:
            pdf_bytes = bytes(pdf_bytes)

    return pdf_bytes


def _ids_alertes(alertes):
    return [alerte['id_alerte'] for alerte in alertes]


def _initialiser_selection_alertes(selection_key):
    if selection_key not in st.session_state:
        st.session_state[selection_key] = set()


def _mettre_a_jour_checkboxes_alertes(alertes, selection_key, checkbox_prefix, selectionner):
    ids_alertes = _ids_alertes(alertes)
    selection = set(st.session_state.get(selection_key, set()))

    if selectionner:
        selection.update(ids_alertes)
    else:
        selection.difference_update(ids_alertes)

    st.session_state[selection_key] = selection
    for id_alerte in ids_alertes:
        st.session_state[f"{checkbox_prefix}{id_alerte}"] = selectionner


def _vider_selection_alertes(selection_key, checkbox_prefix):
    st.session_state[selection_key] = set()
    for key in list(st.session_state.keys()):
        if key.startswith(checkbox_prefix):
            st.session_state[key] = False


def _afficher_actions_selection_alertes(
    alertes,
    selection_key,
    checkbox_prefix,
    select_all_key,
    deselect_all_key,
    delete_selected_key,
):
    _initialiser_selection_alertes(selection_key)
    ids_affiches = set(_ids_alertes(alertes))
    selection_affichee = st.session_state[selection_key].intersection(ids_affiches)

    col_select, col_deselect, col_delete = st.columns([1, 1, 1.4])
    with col_select:
        if st.button("Select all", key=select_all_key, use_container_width=True):
            _mettre_a_jour_checkboxes_alertes(alertes, selection_key, checkbox_prefix, True)
            st.rerun()
    with col_deselect:
        if st.button("Deselect all", key=deselect_all_key, use_container_width=True):
            _vider_selection_alertes(selection_key, checkbox_prefix)
            st.rerun()
    with col_delete:
        if st.button(
            "Supprimer sélectionnées",
            icon=":material/delete:",
            key=delete_selected_key,
            use_container_width=True,
            disabled=not selection_affichee,
        ):
            erreurs = []
            for id_alerte in selection_affichee:
                if not db_manager.supprimer_alerte(id_alerte):
                    erreurs.append(id_alerte)

            if erreurs:
                st.error(f"Erreur lors de la suppression des alertes : {', '.join(map(str, erreurs))}")
            else:
                _vider_selection_alertes(selection_key, checkbox_prefix)
                st.toast("Alertes sélectionnées supprimées.", icon=":material/delete_forever:")
                st.rerun()


def _afficher_checkbox_alerte(alerte, selection_key, checkbox_prefix):
    _initialiser_selection_alertes(selection_key)
    id_alerte = alerte['id_alerte']
    checkbox_key = f"{checkbox_prefix}{id_alerte}"

    if checkbox_key not in st.session_state:
        st.session_state[checkbox_key] = id_alerte in st.session_state[selection_key]

    cochee = st.checkbox(
        "Sélectionner",
        key=checkbox_key,
        label_visibility="collapsed",
    )

    selection = set(st.session_state[selection_key])
    if cochee:
        selection.add(id_alerte)
    else:
        selection.discard(id_alerte)
    st.session_state[selection_key] = selection

# --- CONFIGURATION DE LA PAGE ---
st.set_page_config(page_title="Système de Surveillance - Connexion", page_icon=":material/lock:", layout="centered" , initial_sidebar_state="expanded")
st.markdown('<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.1/font/bootstrap-icons.css">', unsafe_allow_html=True)

# --- INITIALISATION DE LA SESSION ---
if 'logged_in' not in st.session_state:
    st.session_state['logged_in'] = False
    st.session_state['role'] = None
    st.session_state['nom_complet'] = None
    st.session_state['email'] = None
    st.session_state['id_user'] = None

# --- AFFICHAGE DE LA PAGE DE CONNEXION ---
if not st.session_state['logged_in']:

    # --- CSS & BACKGROUND ---
    def set_bg_local(main_bg):
        try:
            with open(main_bg, "rb") as f:
                bin_str = base64.b64encode(f.read()).decode()

            st.markdown(
                f"""
                <style>
                .stApp {{
                    /* Filtre sombre et arrière-plan */
                    background-image: linear-gradient(to bottom, rgba(0, 0, 0, 0.85) 0%, rgba(0, 0, 0, 0.1) 50%, rgba(0, 0, 0, 0.85) 100%), url("data:image/png;base64,{bin_str}");
                    background-size: cover;
                    background-position: center;
                    background-attachment: fixed;
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif !important;
                }}

                [data-testid="stForm"] {{
                    background: rgba(255, 255, 255, 0.1) !important;
                    backdrop-filter: blur(20px) !important;
                    -webkit-backdrop-filter: blur(20px) !important;
                    padding: 35px 30px !important;
                    border-radius: 20px !important;
                    border: 1px solid rgba(255, 255, 255, 0.4) !important;
                    border-top: 1px solid rgba(255, 255, 255, 0.6) !important;
                    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37) !important;
                    margin-top: 2vh !important;
                }}

                [data-testid="stForm"] .stMarkdown {{
                    margin-bottom: -10px !important;
                }}

                [data-testid="stForm"] h2 {{
                    color: white !important;
                    white-space: nowrap !important;
                    font-weight: 700 !important;
                    font-size: 32px !important;
                    text-shadow: 0px 2px 5px rgba(0, 0, 0, 0.7) !important;
                }}

                [data-testid="stForm"] h3 {{
                    color: white !important;
                    font-weight: 600 !important;
                    font-size: 24px !important;
                    text-shadow: 0px 2px 4px rgba(0, 0, 0, 0.6) !important;
                }}

                [data-testid="stForm"] p, [data-testid="stForm"] label {{
                    color: rgba(255, 255, 255, 0.9) !important;
                    font-weight: 500 !important;
                    text-shadow: 0px 1px 3px rgba(0, 0, 0, 0.8) !important;
                }}

                [data-baseweb="input"] > div {{
                    background-color: transparent !important;
                    border: none !important;
                }}

                [data-baseweb="input"] input {{
                    color: white !important;
                    background-color: transparent !important;
                }}

                [data-baseweb="input"]:focus-within {{
                    border-color: rgba(255, 255, 255, 0.8) !important;
                    box-shadow: 0 0 8px rgba(255, 255, 255, 0.3) !important;
                    background-color: rgba(0, 0, 0, 0.35) !important;
                }}

                input::placeholder {{
                    color: rgba(255, 255, 255, 0.5) !important;
                }}

                /* Bouton de soumission principal */
                [data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"] {{
                    background-color: rgba(255, 255, 255, 0.15) !important;
                    border: 1px solid rgba(255, 255, 255, 0.5) !important;
                    color: white !important;
                    border-radius: 8px !important;
                    margin-top: 10px !important;
                    padding: 5px 0 !important;
                    transition: all 0.3s ease !important;
                    font-weight: 600 !important;
                    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2) !important;
                }}

                [data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"]:hover {{
                    background-color: rgba(255, 255, 255, 0.3) !important;
                    transform: translateY(-2px) !important;
                }}
                </style>
                """,
                unsafe_allow_html=True
            )
        except FileNotFoundError:
            st.error("Image d'arrière-plan introuvable")

    # Mise en place de l'image de fond
    set_bg_local('assets/image.png')

    # --- FORMULAIRE DE CONNEXION ---
    col1, col2, col3 = st.columns([1, 2.2, 1])

    with col2:
        with st.form("login_form"):
            st.markdown("<h2 style='text-align: center; margin-bottom: 0;'><i class='bi bi-lock-fill'></i> Authentification</h2>", unsafe_allow_html=True)
            st.markdown("<p style='text-align: center; font-size: 14px;'>Système intelligent pour salles d'examen</p>", unsafe_allow_html=True)
            st.markdown("<hr style='border: 1px solid rgba(255,255,255,0.2); margin: 10px 0;'>", unsafe_allow_html=True)
            st.markdown("<h3 style='font-size: 18px;'>Veuillez vous identifier</h3>", unsafe_allow_html=True)

            email_input = st.text_input("Adresse Email", placeholder="Entrez votre email")
            password_input = st.text_input("Mot de passe", type="password", placeholder="Entrez votre mot de passe")

            msg_placeholder = st.empty()
            submit_login = st.form_submit_button("Se connecter", type="primary", width="stretch")

        if submit_login:
            if email_input == "" or password_input == "":
                msg_placeholder.warning("Veuillez remplir tous les champs.")
            else:
                user_data = db_manager.authentifier_utilisateur(email_input, password_input)

                if user_data:
                    st.session_state['logged_in'] = True
                    st.session_state['id_user'] = user_data['id_user']
                    st.session_state['role'] = user_data['role'].lower()
                    st.session_state['nom_complet'] = f"{user_data['prenom']} {user_data['nom']}"
                    st.session_state['email'] = user_data['email']
                    st.session_state['chemin_photo'] = user_data.get('chemin_photo') or 'assets/profil.jpg'
                    st.rerun() 
                else:
                    msg_placeholder.error("Email ou mot de passe incorrect.")

# --- AFFICHAGE DES TABLEAUX DE BORD ---
else:
    # --- INJECTION DU CSS POUR LE DESIGN SOMBRE ---
    st.markdown("""
        <style>
        /* Arrière-plan global très sombre */
        .stApp {
            background-color: #0f111a !important; 
            color: #FFFFFF !important;
        }
        
    [data-testid="collapsedControl"], 
        [data-testid="stSidebarCollapsedControl"] {
            color: #FFFFFF !important;
            background-color: rgba(255, 255, 255, 0.1) !important; 
            border-radius: 8px !important;
            padding: 5px !important;
        }
        
        [data-testid="collapsedControl"] svg, 
        [data-testid="stSidebarCollapsedControl"] svg {
            fill: #FFFFFF !important; 
            color: #FFFFFF !important;
        }
                     
        header button {
            color: #FFFFFF !important;
            background-color: rgba(255, 255, 255, 0.05) !important;
            border-radius: 8px !important;
        }
        
        header button svg {
            fill: #FFFFFF !important; 
            stroke: #FFFFFF !important; 
        }

        /* --- STYLE PRO POUR LA SIDEBAR --- */
        [data-testid="stSidebar"] {
            background-color: #11131a !important; 
            border-right: 1px solid rgba(255,255,255,0.03) !important;
        }

        /* N7iydo ay fond rmidi zayed wra l'menu */
        [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
            background-color: transparent !important;
            gap: 0rem !important;
        }

        /* Style dyal bouton "Se déconnecter" 
        [data-testid="stSidebar"] button {
            background-color: rgba(239, 68, 68, 0.05) !important;
            border: 1px solid rgba(239, 68, 68, 0.2) !important;
            color: #f87171 !important; /* 7mer khfif */
            border-radius: 8px !important;
            font-weight: 500 !important;
            transition: all 0.3s ease !important;
            margin-top: 15px !important;
        }

        [data-testid="stSidebar"] button:hover {
            background-color: rgba(239, 68, 68, 0.15) !important;
            border-color: rgba(239, 68, 68, 0.4) !important;
            color: #ef4444 !important;
            transform: translateY(-1px) !important;
        }
        
        /* Layout des cartes KPI */
        .kpi-container {
            display: flex;
            justify-content: space-between;
            gap: 20px;
            margin-bottom: 30px;
            flex-wrap: wrap;
        }
        
        
        .kpi-card {
            background-color: #11131a; 
            border-radius: 12px;
            padding: 20px 20px 0 20px; /* Lte7t 0 bach l'graphe ylsse9 f l'qent */
            flex: 1;
            min-width: 210px;
            display: flex;
            flex-direction: column;
            position: relative;
            overflow: hidden;
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
            transition: transform 0.3s ease;
        }

        .kpi-card:hover {
            transform: translateY(-5px);
        }

        /* L'effet Neon/Glow 3la 7sab l'loun */
        .glow-green { border: 1px solid rgba(34, 197, 94, 0.4); box-shadow: 0 0 15px rgba(34, 197, 94, 0.1) inset; }
        .glow-purple { border: 1px solid rgba(168, 85, 247, 0.4); box-shadow: 0 0 15px rgba(168, 85, 247, 0.1) inset; }
        .glow-blue { border: 1px solid rgba(56, 189, 248, 0.4); box-shadow: 0 0 15px rgba(56, 189, 248, 0.1) inset; }
        .glow-red { border: 1px solid rgba(239, 68, 68, 0.4); box-shadow: 0 0 15px rgba(239, 68, 68, 0.1) inset; }

        /* L'entête dyal l'carte */
        .kpi-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 10px;
        }

        .kpi-title {
            font-size: 14px;
            color: #e2e8f0;
            font-weight: 500;
        }

        /* Design dyal l'pourcentage f l'qent */
        .kpi-badge {
            font-size: 11px;
            font-weight: 600;
            padding: 4px 8px;
            border-radius: 6px;
        }
        
        .badge-up { background: rgba(34, 197, 94, 0.15); color: #4ade80; }
        .badge-down { background: rgba(239, 68, 68, 0.15); color: #f87171; }
        .badge-neutral { background: rgba(56, 189, 248, 0.15); color: #38bdf8; }

        /* L'chiffre lkbir */
        .kpi-value {
            font-size: 32px;
            font-weight: 700;
            color: white;
            margin-bottom: 15px;
            text-align: left;
        }

        /* L'blassa dyal l'graphique SVG */
        .kpi-graph {
            width: calc(100% + 40px); /* Kanjebdo l'graphique bach yfot padding */
            height: 45px;
            margin-left: -20px; 
            margin-bottom: -5px; /* Bach yhbet yghti l'bordure ltehtaniya */
        }
        
        .kpi-graph svg {
            width: 100%;
            height: 100%;
            display: block;
        }

        /* Panel pour les graphiques */
        .chart-panel {
            background-color: #181b26;
            padding: 20px;
            border-radius: 14px;
            border: 1px solid rgba(255, 255, 255, 0.04);
            height: 100%;
        }
        /* ========================================= */
        /* STYLE PRO "SEGMENTED CONTROL" POUR TABS   */
        /* ========================================= */
        
        /* 1. L'Container li jame3hom (Background sombre b inset shadow) */
        [data-baseweb="tab-list"] {
            background-color: #11131a !important; 
            border-radius: 12px !important;
            padding: 6px !important;
            gap: 4px !important;
            border-bottom: none !important;
            display: inline-flex !important; /* Bach yakhod ghir l'9yass li 7taj */
            box-shadow: inset 0 2px 5px rgba(0, 0, 0, 0.4), 0 0 0 1px rgba(255,255,255,0.05) !important;
            margin-bottom: 15px !important;
        }

        /* 2. Nkhbiw sṭer li kayt7erk lte7t */
        [data-baseweb="tab-highlight"] {
            display: none !important;
        }

        /* 3. Les onglets inactifs (Kaybano bhal text 3adi west l'container) */
        [data-baseweb="tab"] {
            background-color: transparent !important;
            border-radius: 8px !important;
            padding: 8px 24px !important;
            border: none !important;
            color: #8b92a5 !important;
            font-weight: 500 !important;
            transition: all 0.2s ease-in-out !important;
            margin: 0 !important;
        }

        /* 4. Effet Hover (Mni doz 3lihom bl'souris) */
        [data-baseweb="tab"]:hover {
            color: #ffffff !important;
            background-color: rgba(255, 255, 255, 0.05) !important;
        }

        /* 5. L'onglet sélectionné (Actif) - Loun zre9 Pro bhal l'sidebar */
        [data-baseweb="tab"][aria-selected="true"] {
            background-color: #2563eb !important; 
            color: white !important;
            box-shadow: 0 4px 12px rgba(37, 99, 235, 0.4) !important; /* Glow zre9 lte7t */
            font-weight: 600 !important;
        }
        /* ========================================= */
        </style>
    """, unsafe_allow_html=True)
    
    with st.sidebar:
        # --- 1. AFFICHAGE DU LOGO & TITRE ---
        # ⚠️ Khassk t7et l'logo dyalk f dossier 'assets' b smiyt 'logo.png'
        logo_b64 = get_image_base64("assets/logo.png") 
        
        st.markdown(f"""
            <div style='display: flex; align-items: center; gap: 12px; margin-bottom: 30px; margin-top: 10px;'>
                <img src='data:image/png;base64,{logo_b64}' style='width: 45px;'>
                <div style='line-height: 1.2;'>
                    <span style='font-size: 18px; font-weight: 700; color: white;'>Système de</span><br>
                    <span style='font-size: 18px; font-weight: 700; color: white;'>Surveillance</span>
                </div>
            </div>
        """, unsafe_allow_html=True)

       # --- 2. AFFICHAGE DU PROFIL UTILISATEUR ---
        # On utilise le chemin dynamique stocké dans la session
        profil_path = st.session_state.get('chemin_photo', 'assets/profil.jpg')
        
        # Vérification au cas où l'image aurait été supprimée du dossier manuellement
        if not os.path.exists(profil_path):
            profil_path = "assets/profil.jpg"
            
        profil_b64 = get_image_base64(profil_path) 
        
        st.markdown(f"""
            <style>
            /* 1. Formater le widget file_uploader global */
            [data-testid="stSidebar"] div[data-testid="stFileUploader"] {{
                width: 52px !important;
                min-height: 52px !important;
                margin: 0 !important;
                padding: 0 !important;
            }}
            
            /* 2. CIBLER LE NOUVEAU DROPZONE (qui devient la photo cliquable) */
            [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {{
                width: 52px !important;
                height: 52px !important;
                min-height: 52px !important;
                padding: 0 !important;
                border-radius: 50% !important;
                background-image: url('data:image/jpeg;base64,{profil_b64}') !important;
                background-size: cover !important;
                background-position: center !important;
                border: 2px solid rgba(255, 255, 255, 0.1) !important;
                background-color: transparent !important;
                cursor: pointer !important;
                position: relative !important;
                overflow: hidden !important;
            }}

            /* 3. CACHER LES BOUTONS ET TEXTES PAR DÉFAUT DE STREAMLIT */
            [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] > div,
            [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button,
            [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] svg,
            [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] span {{
                display: none !important;
            }}

            /* 4. Effet Hover Pro (Filtre sombre + Icône Caméra) */
            [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]:hover {{
                border-color: #2563eb !important;
                box-shadow: 0 0 10px rgba(37, 99, 235, 0.4) !important;
            }}

            [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]::after {{
                content: '\\F22A'; /* Icône caméra de Bootstrap */
                font-family: 'bootstrap-icons';
                position: absolute;
                top: 0; left: 0; right: 0; bottom: 0;
                background: rgba(0, 0, 0, 0.6);
                color: white !important;
                display: flex;
                justify-content: center;
                align-items: center;
                font-size: 18px;
                border-radius: 50%;
                opacity: 0;
                transition: opacity 0.3s ease;
                pointer-events: none; /* Laisse passer le clic vers l'uploader */
            }}

            [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]:hover::after {{
                opacity: 1;
            }}

            /* 5. Cacher la petite barre de chargement après sélection du fichier */
            [data-testid="stSidebar"] div[data-testid="stUploadedFile"] {{
                display: none !important;
            }}
            
            /* Ajustement de la largeur de la première colonne pour coller le texte à l'image */
            [data-testid="stSidebar"] [data-testid="column"]:first-child {{
                min-width: 65px !important;
                max-width: 65px !important;
            }}
            </style>
        """, unsafe_allow_html=True)

        # Utilisation des colonnes pour un alignement parfait (Image à gauche, Infos à droite)
        col_img, col_info = st.columns([1, 3])
        
        with col_img:
            # Widget d'upload invisible qui prend la forme de l'image
            nouvelle_photo = st.file_uploader("", type=["png", "jpg", "jpeg"], label_visibility="collapsed", key="profil_upload")

        with col_info:
            # Informations utilisateur + Point vert (positionné correctement)
            st.markdown(f"""
                <div style='position: relative; margin-top: 8px; margin-left: -5px;'>
                    <h3 style='margin: 0; font-size: 14px; font-weight: 600; color: white;'>{st.session_state['nom_complet'].upper()}</h3>
                    <p style='margin: 0; font-size: 12px; color: #8b92a5;'>{st.session_state['role'].capitalize()}</p>
                    <div style='position: absolute; bottom: 0; left: -25px; width: 14px; height: 14px; background-color: #22c55e; border-radius: 50%; border: 2px solid #141722;'></div>
                </div>
            """, unsafe_allow_html=True)

        st.markdown("<hr style='border: 1px solid rgba(255,255,255,0.05); margin: 15px 0 20px 0;'>", unsafe_allow_html=True)

        # Logique de sauvegarde personnalisée avec Sécurité anti-boucle
        if nouvelle_photo is not None:
            # 1. Nsewbo ID unique l had tsawra bach n3rfoha wach jdida wla la
            photo_id = f"{nouvelle_photo.name}_{nouvelle_photo.size}"
            
            # 2. Nchofo wach had tsawra deja daret liha mise à jour wla yalah t-uploadat
            if st.session_state.get('last_processed_photo_id') != photo_id:
                
                id_actuel = st.session_state['id_user']
                nouveau_chemin = f"assets/profil_user_{id_actuel}.jpg"
                
                # Sauvegarder l'image
                with open(nouveau_chemin, "wb") as f:
                    f.write(nouvelle_photo.getbuffer())
                    
                # Modifier la base de données
                db_manager.mettre_a_jour_photo(id_actuel, nouveau_chemin)
                
                # Mettre à jour la session
                st.session_state['chemin_photo'] = nouveau_chemin
                
                # --- L'ASTUCE HIA HADI: Nmarkiw tsawra bli raha tsauvegardat ---
                st.session_state['last_processed_photo_id'] = photo_id
                
                st.toast("Photo de profil mise à jour !", icon="✅")
                time.sleep(0.5)
                st.rerun()
        
        # --- MENU LATÉRAL SELON LE RÔLE ---
        if st.session_state['role'] == 'administrateur':
            choix_menu = option_menu(
                menu_title=None,
                options=["Tableau de bord", "Utilisateurs", "Base des Élèves", "Objets Interdits", "Supervision", "Paramètres"],
                icons=['grid-1x2', 'people', 'person-badge', 'slash-circle', 'camera-video', 'gear'],
                default_index=0,
                styles={
                    "container": {
                        "padding": "0!important", 
                        "background-color": "#141722", 
                        "border": "none"
                    },
                    "icon": {
                        "color": "#8b92a5", 
                        "font-size": "18px"
                    }, 
                    "nav-link": {
                        "font-size": "14px", 
                        "text-align": "left", 
                        "margin":"8px 0", 
                        "color": "#a1a8c1", 
                        "--hover-color": "rgba(255, 255, 255, 0.03)", 
                        "border-radius": "10px",
                        "padding": "12px 15px",
                        "transition": "all 0.2s ease-in-out"
                    },
                    "nav-link-selected": {
                        "background-color": "rgba(37, 99, 235, 0.1)", 
                        "color": "#3b82f6", 
                        "font-weight": "600",
                        "border": "1px solid rgba(37, 99, 235, 0.3)", 
                        "box-shadow": "0 0 15px rgba(37, 99, 235, 0.1)" 
                    },
                }
            )

        elif st.session_state['role'] == 'surveillant':
            choix_menu = option_menu(
                menu_title=None,
                options=["Caméra en direct", "Historique", "Paramètres"],
                icons=['camera-video', 'clock-history', 'gear'],
                default_index=0,
                styles={
    "container": {"padding": "0!important", "background-color": "transparent"},
    "icon": {"color": "#8b92a5", "font-size": "18px"}, 
    "nav-link": {
        "font-size": "14px", 
        "text-align": "left", 
        "margin":"4px 0", 
        "color": "#8b92a5", 
        "--hover-color": "rgba(255,255,255,0.05)", 
        "border-radius": "8px",
        "padding": "12px"
    },
    "nav-link-selected": {
        "background-color": "#2563eb",
        "color": "white", 
        "font-weight": "600",
        "box-shadow": "0 4px 12px rgba(37, 99, 235, 0.3)" 
    },
}

            )

        # Bouton de déconnexion commun
        st.markdown("<br><br>", unsafe_allow_html=True)
        if st.button("Se déconnecter", width="stretch"):
            st.session_state['logged_in'] = False
            st.session_state['role'] = None
            st.session_state['nom_complet'] = None
            st.session_state['email'] = None
            st.session_state['id_user'] = None
            st.rerun()

    # --- CONTENU DES PAGES ---

    # 1. Vues Administrateur
    if st.session_state['role'] == 'administrateur':
        if choix_menu == "Tableau de bord":
            st.markdown("<h1 style='display: flex; align-items: center; gap: 15px;'><i class='bi bi-grid-1x2'></i> Vue d'ensemble du Système</h1>", unsafe_allow_html=True)
            st.markdown("<hr style='border: 1px solid rgba(255,255,255,0.1); margin: 10px 0 20px 0;'>", unsafe_allow_html=True)
            
            # --- 1. Récupération des données ---
            utilisateurs = db_manager.recuperer_utilisateurs()
            eleves = db_manager.recuperer_eleves()
            examens = db_manager.recuperer_examens_prepares()
            alertes = db_manager.recuperer_alertes("Toutes", "Toutes")
            
            nb_users = len(utilisateurs) if utilisateurs else 0
            nb_eleves = len(eleves) if eleves else 0
            nb_examens = len(examens) if examens else 0
            nb_alertes = len(alertes) if alertes else 0

            # --- 2. Métriques Globales (Cartes HTML Customisées + SVG) ---
            st.markdown(f"""
<div class="kpi-container">
<div class="kpi-card glow-green">
<div class="kpi-header"><span class="kpi-title">Comptes Actifs</span><span class="kpi-badge badge-up"><i class="bi bi-circle-fill" style="font-size: 8px; margin-right: 4px;"></i>En ligne</span></div>
<div class="kpi-value">{nb_users}</div>
<div class="kpi-graph">
<svg viewBox="0 0 100 30" preserveAspectRatio="none"><defs><linearGradient id="grad-green" x1="0%" y1="0%" x2="0%" y2="100%"><stop offset="0%" stop-color="#22c55e" stop-opacity="0.4"/><stop offset="100%" stop-color="#22c55e" stop-opacity="0.0"/></linearGradient></defs><path d="M0,25 C20,20 30,10 50,15 C70,20 80,5 100,10 L100,30 L0,30 Z" fill="url(#grad-green)"/><path d="M0,25 C20,20 30,10 50,15 C70,20 80,5 100,10" fill="none" stroke="#22c55e" stroke-width="2"/></svg>
</div>
</div>
<div class="kpi-card glow-purple">
<div class="kpi-header"><span class="kpi-title">Élèves Enregistrés</span><span class="kpi-badge" style="color: #c084fc; background: rgba(168, 85, 247, 0.15);"><i class="bi bi-check2-all" style="margin-right: 4px;"></i>À jour</span></div>
<div class="kpi-value">{nb_eleves}</div>
<div class="kpi-graph">
<svg viewBox="0 0 100 30" preserveAspectRatio="none"><defs><linearGradient id="grad-purple" x1="0%" y1="0%" x2="0%" y2="100%"><stop offset="0%" stop-color="#a855f7" stop-opacity="0.4"/><stop offset="100%" stop-color="#a855f7" stop-opacity="0.0"/></linearGradient></defs><path d="M0,20 C20,25 35,15 50,20 C65,25 80,10 100,5 L100,30 L0,30 Z" fill="url(#grad-purple)"/><path d="M0,20 C20,25 35,15 50,20 C65,25 80,10 100,5" fill="none" stroke="#a855f7" stroke-width="2"/></svg>
</div>
</div>
<div class="kpi-card glow-blue">
<div class="kpi-header"><span class="kpi-title">Examens Planifiés</span><span class="kpi-badge badge-neutral"><i class="bi bi-calendar-check" style="margin-right: 4px;"></i>À venir</span></div>
<div class="kpi-value">{nb_examens}</div>
<div class="kpi-graph">
<svg viewBox="0 0 100 30" preserveAspectRatio="none"><defs><linearGradient id="grad-blue" x1="0%" y1="0%" x2="0%" y2="100%"><stop offset="0%" stop-color="#38bdf8" stop-opacity="0.4"/><stop offset="100%" stop-color="#38bdf8" stop-opacity="0.0"/></linearGradient></defs><path d="M0,28 L70,28 C85,28 90,15 100,5 L100,30 L0,30 Z" fill="url(#grad-blue)"/><path d="M0,28 L70,28 C85,28 90,15 100,5" fill="none" stroke="#38bdf8" stroke-width="2"/></svg>
</div>
</div>
<div class="kpi-card glow-red">
<div class="kpi-header"><span class="kpi-title">Alertes Détectées</span><span class="kpi-badge badge-down"><i class="bi bi-exclamation-circle" style="margin-right: 4px;"></i>Récentes</span></div>
<div class="kpi-value">{nb_alertes}</div>
<div class="kpi-graph">
<svg viewBox="0 0 100 30" preserveAspectRatio="none"><defs><linearGradient id="grad-red" x1="0%" y1="0%" x2="0%" y2="100%"><stop offset="0%" stop-color="#ef4444" stop-opacity="0.4"/><stop offset="100%" stop-color="#ef4444" stop-opacity="0.0"/></linearGradient></defs><path d="M0,25 C30,25 40,5 60,5 L100,5 L100,30 L0,30 Z" fill="url(#grad-red)"/><path d="M0,25 C30,25 40,5 60,5 L100,5" fill="none" stroke="#ef4444" stroke-width="2"/></svg>
</div>
</div>
</div>
""", unsafe_allow_html=True)

            # --- 3. Graphiques Analytiques (Avec Plotly) ---
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("<h3 style='display: flex; align-items: center; gap: 10px; margin-bottom: 20px;'><i class='bi bi-graph-up'></i> Analyse des Données</h3>", unsafe_allow_html=True)
            
            col_g1, col_g2 = st.columns(2)
            
            with col_g1:
                if alertes:
                    df_alertes = pd.DataFrame(alertes)
                    df_alertes['Type'] = df_alertes['type_alerte'].apply(lambda x: 'Intrus' if 'Intrus' in x else 'Objet Interdit')
                    counts = df_alertes['Type'].value_counts()
                    total = counts.sum()
                    
                    # Astuce bach ntb3o tswira 100% : nssaybo label fih (Smiya + Nombre + Pourcentage)
                    custom_labels = [f"{label} &nbsp;&nbsp;&nbsp; {val} ({int(val/total*100)}%)" for label, val in zip(counts.index, counts.values)]

                    fig1 = go.Figure(data=[go.Pie(
                        labels=custom_labels,
                        values=counts.values,
                        hole=0.65, # Bach nreddouh Donut (Mdeuwer mn lwest)
                        marker=dict(colors=['#ef4444', '#3b82f6']), # L'7mer w L'zre9
                        textinfo='none', # Kankhbiw text mn lwest b7al tswira
                        hoverinfo='value'
                    )])
                    
                    fig1.update_layout(
                        title=dict(text="Répartition des Alertes", font=dict(color='white', size=15)),
                        paper_bgcolor='#181b26', # Loun dyal l'carte (Panel sombre)
                        plot_bgcolor='#181b26',
                        margin=dict(t=50, b=20, l=20, r=20),
                        legend=dict(
                            orientation="v", 
                            yanchor="middle", y=0.5, 
                            xanchor="left", x=0.9,
                            font=dict(color="#8b92a5", size=13)
                        ),
                        height=280
                    )
                    st.plotly_chart(fig1, use_container_width=True)
                else:
                    st.info("Aucune alerte enregistrée pour le moment.", icon=":material/info:")

            with col_g2:
                if eleves:
                    df_eleves = pd.DataFrame(eleves)
                    counts_filiere = df_eleves['filiere'].value_counts().reset_index()
                    counts_filiere.columns = ['Filière', 'Nombre']

                    fig2 = go.Figure(data=[go.Bar(
                        x=counts_filiere['Filière'],
                        y=counts_filiere['Nombre'],
                        marker_color='#4facfe', # Bleu claire b7al li f tswira
                        width=0.4 # Bach nre99o les barres chwiya
                    )])
                    
                    fig2.update_layout(
                        title=dict(text="🎓 Étudiants par Filière", font=dict(color='white', size=15)),
                        paper_bgcolor='#181b26',
                        plot_bgcolor='#181b26',
                        margin=dict(t=50, b=20, l=20, r=20),
                        xaxis=dict(showgrid=False, tickfont=dict(color='#8b92a5')),
                        yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', tickfont=dict(color='#8b92a5')),
                        height=280
                    )
                    st.plotly_chart(fig2, use_container_width=True)
                else:
                    st.info("Aucun élève dans la base de données.", icon=":material/info:")
            
            # --- 4. Historique et Agenda des Examens ---
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("### :material/calendar_month: Sessions d'Examen")
            
            
            examens_tous = db_manager.recuperer_tous_les_examens() 
            
            if examens_tous:
                df_examens = pd.DataFrame(examens_tous)
                
                # 1. Traduction des objets interdits
                catalogue = db_manager.recuperer_catalogue_objets()
                map_objets = {obj['id_objet']: obj['nom_objet'] for obj in catalogue}
                
                import json
                def traduire_ids_objets(valeur_json):
                    if not valeur_json or pd.isna(valeur_json):
                        return "Aucun"
                    try:
                        ids = json.loads(valeur_json) if isinstance(valeur_json, str) else valeur_json
                        noms = [map_objets.get(int(id_obj), "Inconnu") for id_obj in ids]
                        return ", ".join(noms)
                    except Exception:
                        return "Erreur format"
                
                df_examens['Objets Interdits'] = df_examens['liste_objets_interdits'].apply(traduire_ids_objets)
                
                # 2. Création des 3 Onglets avec les Material Icons
                tab_venir, tab_encours, tab_termines = st.tabs([
                    ":material/event_upcoming: À venir", 
                    ":material/videocam: En cours", 
                    ":material/check_circle: Terminés"
                ])
                
                colonne_statut_existe = 'statut' in df_examens.columns

                if colonne_statut_existe:
                    # Séparation stricte des données selon le statut exact
                    df_a_venir = df_examens[df_examens['statut'] == 'Planifiée']
                    df_en_cours = df_examens[df_examens['statut'] == 'En cours']
                    df_termines = df_examens[df_examens['statut'] == 'Terminée']
                else:
                    df_a_venir = df_en_cours = df_termines = pd.DataFrame()
                    st.error("Colonne 'statut' introuvable dans la base de données.", icon=":material/error:")

                with tab_venir:
                    if not df_a_venir.empty:
                        df_aff = df_a_venir[['module', 'filiere', 'section', 'Objets Interdits']].rename(
                            columns={'module': 'Module', 'filiere': 'Filière', 'section': 'Section'}
                        )
                        st.dataframe(df_aff, use_container_width=True, hide_index=True)
                    else:
                        st.info("Aucun examen n'est planifié dans le futur.", icon=":material/event_busy:")

                with tab_encours:
                    if not df_en_cours.empty:
                        df_aff = df_en_cours[['module', 'filiere', 'section', 'Objets Interdits']].rename(
                            columns={'module': 'Module', 'filiere': 'Filière', 'section': 'Section'}
                        )
                        st.dataframe(df_aff, use_container_width=True, hide_index=True)
                    else:
                        st.info("Aucun examen ne se déroule actuellement.", icon=":material/videocam_off:")

                with tab_termines:
                    if not df_termines.empty:
                        df_aff = df_termines[['module', 'filiere', 'section', 'Objets Interdits', 'statut']].rename(
                            columns={'module': 'Module', 'filiere': 'Filière', 'section': 'Section', 'statut': 'Statut'}
                        )
                        st.dataframe(df_aff, use_container_width=True, hide_index=True)
                    else:
                        st.info("L'historique des examens terminés est vide.", icon=":material/history:")

            else:
                st.info("La base de données des examens est actuellement vide.", icon=":material/folder_open:")
            
        elif choix_menu == "Utilisateurs":
            st.markdown("<h1 style='display: flex; align-items: center; gap: 15px;'><i class='bi bi-people'></i> Gestion des Utilisateurs</h1>", unsafe_allow_html=True)
            st.info("Espace dédié à l'ajout, la modification et la suppression des comptes surveillants et administrateurs.")
            st.markdown("<br>", unsafe_allow_html=True)
            # Formulaire d'ajout d'un nouvel utilisateur
            st.markdown("<h3 style='display: flex; align-items: center; font-size: 22px;'><i class='bi bi-person-plus-fill' style='margin-right: 12px;'></i> Ajouter un nouveau compte</h3>", unsafe_allow_html=True)

            with st.form("form_ajout_user", clear_on_submit=True):
                # Division en deux colonnes pour structurer l'interface
                col_form1, col_form2 = st.columns(2)

                with col_form1:
                    nom = st.text_input("Nom", placeholder="Entrer un nom")
                    email = st.text_input("Adresse Email", placeholder="exemple@gmail.com")

                with col_form2:
                    prenom = st.text_input("Prénom", placeholder="Entrer un Prénom")
                    password = st.text_input("Mot de passe", type="password")
                # Menu déroulant pour le choix du rôle afin d'éviter les erreurs de saisie
                role = st.selectbox("Rôle du compte", ["Surveillant", "Administrateur"])

                st.markdown("<br>", unsafe_allow_html=True)
                # Bouton de validation du formulaire
                submit_btn = st.form_submit_button("Créer le compte", type="primary", width="stretch")
                # Logique de traitement lors de la soumission
                if submit_btn:
                    nom_normalise = nom.strip()
                    prenom_normalise = prenom.strip()
                    email_normalise = email.strip().lower()

                    # Vérification que tous les champs obligatoires sont remplis
                    if nom_normalise and prenom_normalise and email_normalise and password:
                        if not email_valide(email_normalise):
                            st.error("Veuillez saisir une adresse email valide.")
                        else:
                            succes = db_manager.ajouter_utilisateur(
                                nom_normalise,
                                prenom_normalise,
                                email_normalise,
                                password,
                                role
                            )

                            if succes:
                                st.success(f"Le compte pour **{prenom_normalise} {nom_normalise}** ({role}) a été créé avec succès !")
                                st.session_state['action_utilisateur'] = None
                                st.session_state['email_utilisateur_selectionne'] = None
                            else:
                                st.error("Une erreur est survenue lors de la création du compte (L'email existe peut-être déjà).")
                    else:
                        st.error("Veuillez remplir tous les champs obligatoires.")

            # ==========================================
            # 2. AFFICHAGE DE LA LISTE DES UTILISATEURS
            # ==========================================

            st.markdown("<br><hr style='border: 1px solid rgba(255,255,255,0.1); margin: 20px 0;'><br>", unsafe_allow_html=True)

            st.markdown("<h3 style='display: flex; align-items: center; font-size: 22px;'><i class='bi bi-list-ul' style='margin-right: 12px;'></i> Liste des comptes existants</h3>", unsafe_allow_html=True)

            # Barre de recherche
            recherche = st.text_input("🔍 Rechercher un utilisateur", placeholder="Tapez un nom, un prénom ou un email...")

            liste_users = db_manager.recuperer_utilisateurs()

            if 'action_utilisateur' not in st.session_state:
                st.session_state['action_utilisateur'] = None
            if 'email_utilisateur_selectionne' not in st.session_state:
                st.session_state['email_utilisateur_selectionne'] = None

            utilisateurs_affiches = liste_users
            if utilisateurs_affiches:
                if recherche:
                    recherche_normalisee = recherche.lower()
                    utilisateurs_affiches = [
                        user for user in utilisateurs_affiches
                        if recherche_normalisee in str(user['id_user']).lower()
                        or recherche_normalisee in user['nom'].lower()
                        or recherche_normalisee in user['prenom'].lower()
                        or recherche_normalisee in user['email'].lower()
                        or recherche_normalisee in user['role'].lower()
                    ]
            else:
                utilisateurs_affiches = []

            if utilisateurs_affiches:
                col_id, col_nom, col_prenom, col_email, col_role, col_actions = st.columns([0.6, 1.2, 1.2, 2.4, 1.2, 1.8])
                col_id.markdown("**ID**")
                col_nom.markdown("**Nom**")
                col_prenom.markdown("**Prénom**")
                col_email.markdown("**Email**")
                col_role.markdown("**Rôle**")
                col_actions.markdown("**Actions**")

                for user in utilisateurs_affiches:
                    row_id = user['id_user']
                    col_id, col_nom, col_prenom, col_email, col_role, col_actions = st.columns([0.6, 1.2, 1.2, 2.4, 1.2, 1.8])
                    col_id.write(row_id)
                    col_nom.write(user['nom'])
                    col_prenom.write(user['prenom'])
                    col_email.write(user['email'])
                    col_role.write(user['role'])

                    action_modifier, action_supprimer = col_actions.columns(2)
                    if action_modifier.button(
                        " ",
                        icon=":material/edit:",
                        key=f"modifier_user_{row_id}",
                        help="Modifier ce compte",
                        width="stretch"
                    ):
                        st.session_state['action_utilisateur'] = 'modifier'
                        st.session_state['email_utilisateur_selectionne'] = user['email']
                        st.rerun()
                    if action_supprimer.button(
                        " ",
                        icon=":material/delete:",
                        key=f"supprimer_user_{row_id}",
                        help="Supprimer ce compte",
                        width="stretch"
                    ):
                        st.session_state['action_utilisateur'] = 'supprimer'
                        st.session_state['email_utilisateur_selectionne'] = user['email']
                        st.rerun()
            elif recherche:
                st.info("Aucun utilisateur ne correspond à votre recherche.")
            else:
                st.info("Aucun utilisateur n'est enregistré pour le moment.")

            email_selectionne = st.session_state['email_utilisateur_selectionne']
            user_actuel = next((u for u in liste_users if u['email'] == email_selectionne), None) if email_selectionne else None
            if st.session_state['action_utilisateur'] and not user_actuel:
                st.session_state['action_utilisateur'] = None
                st.session_state['email_utilisateur_selectionne'] = None
                st.warning("Le compte sélectionné n'existe plus ou n'est plus disponible.")

            if st.session_state['action_utilisateur'] == 'modifier' and user_actuel:
                st.markdown("<hr style='border: 1px dashed rgba(255,255,255,0.2);'>", unsafe_allow_html=True)
                st.markdown(f"### Modifier le compte de {user_actuel['prenom']} {user_actuel['nom']}")

                with st.form("form_modif"):
                    col1, col2 = st.columns(2)
                    with col1:
                        n_nom = st.text_input("Nouveau Nom", value=user_actuel['nom'])
                        n_prenom = st.text_input("Nouveau Prénom", value=user_actuel['prenom'])
                    with col2:
                        n_email = st.text_input("Nouvel Email", value=user_actuel['email'])
                        index_role = 0 if user_actuel['role'].lower() == "surveillant" else 1
                        n_role = st.selectbox("Nouveau Rôle", ["Surveillant", "Administrateur"], index=index_role)

                    col_valider, col_annuler = st.columns(2)
                    with col_valider:
                        enregistrer = st.form_submit_button("Enregistrer les modifications", type="primary", width="stretch")
                    with col_annuler:
                        annuler = st.form_submit_button("Annuler", width="stretch")

                    if enregistrer:
                        n_nom_normalise = n_nom.strip()
                        n_prenom_normalise = n_prenom.strip()
                        n_email_normalise = n_email.strip().lower()

                        if not n_nom_normalise or not n_prenom_normalise or not n_email_normalise:
                            st.error("Veuillez remplir tous les champs obligatoires.")
                        elif not email_valide(n_email_normalise):
                            st.error("Veuillez saisir une adresse email valide.")
                        else:
                            succes = db_manager.modifier_utilisateur(
                                email_actuel=user_actuel['email'],
                                nouveau_nom=n_nom_normalise,
                                nouveau_prenom=n_prenom_normalise,
                                nouvel_email=n_email_normalise,
                                nouveau_role=n_role
                            )

                            if succes:
                                st.success("Modifications enregistrées !")
                                if user_actuel['email'] == st.session_state.get('email'):
                                    st.session_state['email'] = n_email_normalise
                                    st.session_state['nom_complet'] = f"{n_prenom_normalise} {n_nom_normalise}"
                                    st.session_state['role'] = n_role.lower()
                                st.session_state['action_utilisateur'] = None
                                st.session_state['email_utilisateur_selectionne'] = None
                                st.rerun()
                            else:
                                st.error("Erreur lors de la modification. (Peut-être que l'email existe déjà)")
                    elif annuler:
                        st.session_state['action_utilisateur'] = None
                        st.session_state['email_utilisateur_selectionne'] = None
                        st.rerun()

            elif st.session_state['action_utilisateur'] == 'supprimer' and user_actuel:
                st.markdown("<hr style='border: 1px dashed rgba(255,255,255,0.2);'>", unsafe_allow_html=True)
                st.markdown(f"### Supprimer le compte de {user_actuel['prenom']} {user_actuel['nom']}")
                with st.form("form_suppr"):
                    st.warning(f"Attention : La suppression de {user_actuel['email']} est définitive.")
                    col_confirmer, col_annuler = st.columns(2)
                    with col_confirmer:
                        confirmer = st.form_submit_button("Confirmer la suppression", type="primary", width="stretch")
                    with col_annuler:
                        annuler = st.form_submit_button("Annuler", width="stretch")

                    if confirmer:
                        if user_actuel['email'] == st.session_state.get('email'):
                            st.error("Vous ne pouvez pas supprimer le compte actuellement connecté.")
                        else:
                            succes = db_manager.supprimer_utilisateur(user_actuel['email'])
                            if succes:
                                st.success("Compte supprimé avec succès !")
                                st.session_state['action_utilisateur'] = None
                                st.session_state['email_utilisateur_selectionne'] = None
                                st.rerun()
                            else:
                                st.error("Erreur lors de la suppression.")
                    elif annuler:
                        st.session_state['action_utilisateur'] = None
                        st.session_state['email_utilisateur_selectionne'] = None
                        st.rerun()

        elif choix_menu == "Base des Élèves":
            st.markdown("<h1 style='display: flex; align-items: center; gap: 15px;'><i class='bi bi-person-badge'></i> Base des Élèves Autorisés</h1>", unsafe_allow_html=True)
            st.info("Ajoutez les informations des étudiants et leurs photos de référence pour générer l'encodage facial.")

            st.markdown("<h3 style='display: flex; align-items: center; font-size: 22px;'><i class='bi bi-person-plus-fill' style='margin-right: 12px;'></i> Ajouter un élève</h3>", unsafe_allow_html=True)

            with st.form("form_ajout_eleve", clear_on_submit=True):
                col1, col2 = st.columns(2)
                with col1:
                    nom_eleve = st.text_input("Nom", placeholder="Entrer le nom")
                    cne_eleve = st.text_input("CNE", placeholder="Ex : P139196331")
                    filiere_eleve = st.selectbox("Filière", ["Génie Logiciel", "MIP", "BCG", "Mathématiques Appliquées"])
                with col2:
                    prenom_eleve = st.text_input("Prénom", placeholder="Entrer le prénom")
                    section_eleve = st.selectbox("Section", ["Section 1", "Section 2", "Section 3", "Unique"])

                photos_eleve = st.file_uploader(
                    "Photos de référence",
                    type=["jpg", "jpeg", "png"],
                    accept_multiple_files=True,
                    help="Ajoutez plusieurs photos nettes du même étudiant."
                )

                soumettre_eleve = st.form_submit_button("Ajouter l'élève et générer l'encodage", type="primary", width="stretch")

                if soumettre_eleve:
                    if not nom_eleve or not prenom_eleve or not cne_eleve:
                        st.error("Veuillez remplir le nom, le prénom et le CNE.")
                    elif not photos_eleve:
                        st.error("Veuillez ajouter au moins une photo de référence.")
                    else:
                        with st.spinner("Analyse des photos et génération de l'encodage facial..."):
                            encodage, erreurs_encodage = encoder_photos_uploadees(photos_eleve)

                        if encodage is None:
                            st.error("Aucun visage exploitable n'a été détecté.")
                        else:
                            chemins_photos = sauvegarder_photos_eleve(cne_eleve, photos_eleve)
                            succes = db_manager.ajouter_eleve(
                                nom=nom_eleve, prenom=prenom_eleve, cne=cne_eleve,
                                filiere=filiere_eleve, section=section_eleve,
                                chemin_image_reference=chemins_photos[0], encodage_visage=encodage
                            )
                            if succes:
                                st.success(f"L'élève **{prenom_eleve} {nom_eleve}** a été ajouté avec succès.")
                                st.session_state['action_eleve'] = None
                            else:
                                st.error("Impossible d'ajouter l'élève. Le CNE existe peut-être déjà.")

            # ==========================================
            # GESTION ET AFFICHAGE DE LA LISTE DES ELEVES
            # ==========================================
            st.markdown("<br><hr style='border: 1px solid rgba(255,255,255,0.1); margin: 20px 0;'><br>", unsafe_allow_html=True)
            st.markdown("<h3 style='display: flex; align-items: center; font-size: 22px;'><i class='bi bi-list-ul' style='margin-right: 12px;'></i> Liste des élèves autorisés</h3>", unsafe_allow_html=True)

            # Initialisation des variables de session pour les boutons
            if 'action_eleve' not in st.session_state:
                st.session_state['action_eleve'] = None
            if 'id_eleve_selectionne' not in st.session_state:
                st.session_state['id_eleve_selectionne'] = None

            # --- FILTRES ---
            col_filt1, col_filt2 = st.columns(2)
            with col_filt1:
                filtre_filiere = st.selectbox("Filtrer par filière", ["Toutes", "Génie Logiciel", "MIP", "BCG", "Mathématiques Appliquées"])
            with col_filt2:
                filtre_section = st.selectbox("Filtrer par section", ["Toutes", "Section 1", "Section 2", "Section 3", "Unique"])

            recherche_eleve = st.text_input("🔍 Rechercher un élève", placeholder="Nom, prénom ou CNE...")

            # Récupération et filtrage des données
            liste_eleves = db_manager.recuperer_eleves()
            eleves_affiches = []

            for eleve in liste_eleves:
                match_filiere = (filtre_filiere == "Toutes") or (eleve.get('filiere') == filtre_filiere)
                match_section = (filtre_section == "Toutes") or (eleve.get('section') == filtre_section)
                match_recherche = True
                if recherche_eleve:
                    rech = recherche_eleve.lower()
                    match_recherche = (rech in eleve['nom'].lower() or rech in eleve['prenom'].lower() or rech in eleve['cne'].lower())

                if match_filiere and match_section and match_recherche:
                    eleves_affiches.append(eleve)

            # --- BOUTON PDF (Basé sur la liste filtrée) ---
            if eleves_affiches:
                df_eleves = pd.DataFrame(eleves_affiches)
                df_eleves["est_encode"] = df_eleves["est_encode"].map({1: "Oui", 0: "Non", True: "Oui", False: "Non"})
                # S'assurer que les colonnes ont les bons noms pour l'export PDF
                df_eleves = df_eleves.rename(columns={"id_eleve": "ID", "nom": "Nom", "prenom": "Prénom", "cne": "CNE", "filiere": "Filière", "section": "Section", "est_encode": "Encodé"})

                pdf_eleves = generer_pdf_eleves(df_eleves)
                st.download_button(
                    label="Télécharger la liste filtrée en PDF",
                    data=pdf_eleves,
                    file_name=f"liste_eleves_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
                    mime="application/pdf",
                    width="stretch"
                )
            else:
                st.info("Aucun élève à exporter pour ces critères.")

            st.markdown("<br>", unsafe_allow_html=True)

            # --- AFFICHAGE SOUS FORME DE COLONNES (Avec Boutons) ---
            if eleves_affiches:
                # En-têtes
                c_id, c_nom, c_prenom, c_cne, c_fil, c_sec, c_actions = st.columns([0.5, 1, 1, 1, 1.2, 1, 1.5])
                c_id.markdown("**ID**")
                c_nom.markdown("**Nom**")
                c_prenom.markdown("**Prénom**")
                c_cne.markdown("**CNE**")
                c_fil.markdown("**Filière**")
                c_sec.markdown("**Section**")
                c_actions.markdown("**Actions**")

                # Lignes
                for eleve in eleves_affiches:
                    row_id = eleve['id_eleve']
                    c_id, c_nom, c_prenom, c_cne, c_fil, c_sec, c_actions = st.columns([0.5, 1, 1, 1, 1.2, 1, 1.5])

                    c_id.write(row_id)
                    c_nom.write(eleve['nom'])
                    c_prenom.write(eleve['prenom'])
                    c_cne.write(eleve['cne'])
                    c_fil.write(eleve.get('filiere') or "N/A")
                    c_sec.write(eleve.get('section') or "N/A")

                    # Boutons d'action
                    action_modifier, action_supprimer = c_actions.columns(2)
                    if action_modifier.button(" ", icon=":material/edit:", key=f"mod_el_{row_id}", help="Modifier l'élève", width="stretch"):
                        st.session_state['action_eleve'] = 'modifier'
                        st.session_state['id_eleve_selectionne'] = row_id
                        st.rerun()
                    if action_supprimer.button(" ", icon=":material/delete:", key=f"sup_el_{row_id}", help="Supprimer l'élève", width="stretch"):
                        st.session_state['action_eleve'] = 'supprimer'
                        st.session_state['id_eleve_selectionne'] = row_id
                        st.rerun()
            else:
                st.warning("La liste est vide pour ces filtres.")

            # --- LOGIQUE DES FORMULAIRES DE MODIFICATION / SUPPRESSION ---
            id_selectionne = st.session_state['id_eleve_selectionne']
            eleve_actuel = next((e for e in liste_eleves if e['id_eleve'] == id_selectionne), None) if id_selectionne else None

            if st.session_state['action_eleve'] == 'modifier' and eleve_actuel:
                st.markdown("<hr style='border: 1px dashed rgba(255,255,255,0.2);'>", unsafe_allow_html=True)
                st.markdown(f"### Modifier les informations de {eleve_actuel['prenom']} {eleve_actuel['nom']}")

                with st.form("form_modif_eleve"):
                    col1, col2 = st.columns(2)
                    with col1:
                        n_nom = st.text_input("Nom", value=eleve_actuel['nom'])
                        n_cne = st.text_input("CNE", value=eleve_actuel['cne'])

                        filieres = ["Génie Logiciel", "MIP", "BCG", "Mathématiques Appliquées"]
                        idx_f = filieres.index(eleve_actuel['filiere']) if eleve_actuel.get('filiere') in filieres else 0
                        n_fil = st.selectbox("Filière", filieres, index=idx_f)
                    with col2:
                        n_prenom = st.text_input("Prénom", value=eleve_actuel['prenom'])
                        st.text_input("Statut Encodage (Non modifiable ici)", value="Oui" if eleve_actuel['est_encode'] else "Non", disabled=True)

                        sections = ["Section 1", "Section 2", "Section 3", "Unique"]
                        idx_s = sections.index(eleve_actuel['section']) if eleve_actuel.get('section') in sections else 0
                        n_sec = st.selectbox("Section", sections, index=idx_s)

                    col_valider, col_annuler = st.columns(2)
                    with col_valider:
                        enregistrer = st.form_submit_button("Enregistrer les modifications", type="primary", width="stretch")
                    with col_annuler:
                        annuler = st.form_submit_button("Annuler", width="stretch")

                    if enregistrer:
                        succes = db_manager.modifier_eleve(eleve_actuel['id_eleve'], n_nom, n_prenom, n_cne, n_fil, n_sec)
                        if succes:
                            st.success("Modifications enregistrées !")
                            st.session_state['action_eleve'] = None
                            st.session_state['id_eleve_selectionne'] = None
                            st.rerun()
                        else:
                            st.error("Erreur lors de la modification.")
                    elif annuler:
                        st.session_state['action_eleve'] = None
                        st.session_state['id_eleve_selectionne'] = None
                        st.rerun()

            elif st.session_state['action_eleve'] == 'supprimer' and eleve_actuel:
                st.markdown("<hr style='border: 1px dashed rgba(255,255,255,0.2);'>", unsafe_allow_html=True)
                st.markdown(f"### Supprimer l'élève {eleve_actuel['prenom']} {eleve_actuel['nom']}")
                with st.form("form_suppr_eleve"):
                    st.warning(f"Attention : La suppression de l'élève ayant le CNE '{eleve_actuel['cne']}' est définitive.")
                    col_confirmer, col_annuler = st.columns(2)
                    with col_confirmer:
                        confirmer = st.form_submit_button("Confirmer la suppression", type="primary", width="stretch")
                    with col_annuler:
                        annuler = st.form_submit_button("Annuler", width="stretch")

                    if confirmer:
                        succes = db_manager.supprimer_eleve(eleve_actuel['id_eleve'])
                        if succes:
                            st.success("Élève supprimé avec succès !")
                            st.session_state['action_eleve'] = None
                            st.session_state['id_eleve_selectionne'] = None
                            st.rerun()
                        else:
                            st.error("Erreur lors de la suppression.")
                    elif annuler:
                        st.session_state['action_eleve'] = None
                        st.session_state['id_eleve_selectionne'] = None
                        st.rerun()

        elif choix_menu == "Objets Interdits":
            st.markdown("<h1 style='display: flex; align-items: center; gap: 15px;'><i class='bi bi-slash-circle'></i> Objets Interdits</h1>", unsafe_allow_html=True)
            st.info("Configuration de la liste des objets non autorisés dans la salle d'examen.")

            st.markdown("<h3 style='font-size: 20px;'>Planifier un examen (Règles de détection)</h3>", unsafe_allow_html=True)

            # Récupération du dictionnaire des objets depuis la DB
            catalogue = db_manager.recuperer_catalogue_objets()
            options_objets = {obj['id_objet']: obj['nom_objet'] for obj in catalogue}

            with st.form("form_config_examen", clear_on_submit=True):
                col1, col2 = st.columns(2)
                with col1:
                    module_ex = st.text_input("Module (ex: Analyse Numérique)")
                    filiere_ex = st.selectbox("Filière", ["Génie Logiciel", "MIP", "BCG", "Mathématiques Appliquées"])
                with col2:
                    section_ex = st.selectbox("Section", ["Section 1", "Section 2", "Section 3", "Unique"])

                # --- NOUVEAU : Sélection des dates et heures ---
                st.markdown("<h4 style='font-size: 16px; margin-top: 10px;'>Planification de l'examen</h4>", unsafe_allow_html=True)
                col_d1, col_d2, col_d3 = st.columns(3)
                with col_d1:
                    date_ex = st.date_input("Date de l'examen")
                with col_d2:
                    heure_debut = st.time_input("Heure de début", value=None)
                with col_d3:
                    heure_fin = st.time_input("Heure de fin", value=None)

                st.markdown("<br>", unsafe_allow_html=True)

                objets_selectionnes = st.multiselect(
                    "Objets strictement interdits pour cet examen :",
                    options=list(options_objets.keys()),
                    format_func=lambda x: options_objets[x]
                )

                soumettre_config = st.form_submit_button("Enregistrer la configuration", type="primary")

                if soumettre_config:
                    if not module_ex:
                        st.error("Veuillez saisir le nom du module.")
                    elif not heure_debut or not heure_fin:
                        st.error("Veuillez définir l'heure de début et l'heure de fin.")
                    else:
                        import json
                        json_objets = json.dumps(objets_selectionnes)

                        # Assemblage de la date et l'heure pour MySQL (Format YYYY-MM-DD HH:MM:SS)
                        dt_debut_str = f"{date_ex} {heure_debut}"
                        dt_fin_str = f"{date_ex} {heure_fin}"

                        succes = db_manager.preparer_session_examen(
                            st.session_state['id_user'],
                            module_ex, filiere_ex, section_ex, json_objets,
                            dt_debut_str, dt_fin_str
                        )
                        if succes:
                            st.success(f"L'examen de **{module_ex}** le {date_ex} a été configuré avec succès !")
                        else:
                            st.error("Erreur lors de la configuration de l'examen.")

        elif choix_menu == "Supervision":
            st.markdown("<h1 style='display: flex; align-items: center; gap: 15px;'><i class='bi bi-camera-video'></i> Alertes & Supervision</h1>", unsafe_allow_html=True)
            st.info("Centre de commandement : Historique global et gestion des preuves visuelles.", icon=":material/admin_panel_settings:")

            # --- 1. LES MÉTRIQUES (Tableau de bord tactique) ---
            alertes_globales = db_manager.recuperer_alertes("Toutes", "Toutes")

            if alertes_globales:
                total_alertes = len(alertes_globales)
                total_intrus = sum(1 for a in alertes_globales if "Intrus" in a['type_alerte'])
                total_objets = total_alertes - total_intrus

                col_m1, col_m2, col_m3 = st.columns(3)
                col_m1.metric(":material/notifications_active: Total Alertes", total_alertes)
                col_m2.metric(":material/person_alert: Intrus Détectés", total_intrus)
                col_m3.metric(":material/smartphone: Objets Interdits", total_objets)

            st.markdown("<hr style='border: 1px solid rgba(255,255,255,0.1); margin: 20px 0;'>", unsafe_allow_html=True)

            # --- 2. LES FILTRES (Le Radar) ---
            st.markdown("### :material/filter_alt: Filtrer les incidents")
            col_f1, col_f2, col_f3 = st.columns(3)
            with col_f1:
                filtre_type = st.selectbox("Type d'anomalie", ["Toutes", "Intrus", "Objet Interdit"])
            with col_f2:
                filtre_fil_admin = st.selectbox("Filière", ["Toutes", "Génie Logiciel", "MIP", "BCG", "Mathématiques Appliquées"], key="filt_fil_admin")
            with col_f3:
                filtre_sec_admin = st.selectbox("Section", ["Toutes", "Section 1", "Section 2", "Section 3", "Unique"], key="filt_sec_admin")

            # --- 3. RÉCUPÉRATION ET TRAITEMENT ---
            alertes_admin = db_manager.recuperer_alertes(filtre_fil_admin, filtre_sec_admin)

            alertes_filtrees = []
            if alertes_admin:
                for alerte in alertes_admin:
                    if filtre_type == "Intrus" and "Intrus" not in alerte['type_alerte']:
                        continue
                    if filtre_type == "Objet Interdit" and "Intrus" in alerte['type_alerte']:
                        continue
                    alertes_filtrees.append(alerte)

            # --- 4. LE RAPPORT VISUEL (Preuves et Actions) ---
            st.markdown("<br>", unsafe_allow_html=True)

            if not alertes_filtrees:
                st.success("Aucun incident ne correspond à vos critères de recherche.", icon=":material/check_circle:")
            else:
                _afficher_actions_selection_alertes(
                    alertes_filtrees,
                    selection_key="alertes_selectionnees_admin",
                    checkbox_prefix="check_admin_alerte_",
                    select_all_key="select_all_admin",
                    deselect_all_key="deselect_all_admin",
                    delete_selected_key="del_selected_admin",
                )
                st.markdown("<br>", unsafe_allow_html=True)

                for alerte in alertes_filtrees:
                    # Icône spécifique selon le type d'alerte pour l'expander
                    icone_pro = ":material/person_alert:" if "Intrus" in alerte['type_alerte'] else ":material/smartphone:"

                    filiere_aff = alerte.get('filiere') or "Inconnue"
                    section_aff = alerte.get('section') or "Inconnue"

                    titre = f"{alerte['date_heure']} - {alerte['type_alerte']} ({filiere_aff} - {section_aff})"

                    col_check, col_alerte = st.columns([0.12, 0.88])
                    with col_check:
                        _afficher_checkbox_alerte(
                            alerte,
                            selection_key="alertes_selectionnees_admin",
                            checkbox_prefix="check_admin_alerte_",
                        )

                    with col_alerte:
                        with st.expander(label=titre, icon=icone_pro):
                            # On divise en 3 colonnes : Description, Bouton PDF, Bouton Supprimer
                            col_desc, col_pdf, col_btn = st.columns([3.5, 1, 1])

                            with col_desc:
                                st.markdown(f"**:material/description: Description détaillée :** {alerte['description']}")
                                if alerte.get('nom_objet'):
                                    st.markdown(f"**Objet détecté :** {alerte['nom_objet']}")

                            with col_pdf:
                                pdf_bytes = generer_rapport_alerte_pdf(alerte)
                                st.download_button(
                                    label="Exporter",
                                    icon=":material/picture_as_pdf:",
                                    data=pdf_bytes,
                                    file_name=f"Incident_{alerte['id_alerte']}.pdf",
                                    mime="application/pdf",
                                    key=f"dl_admin_{alerte['id_alerte']}",
                                    use_container_width=True
                                )

                            with col_btn:
                                if st.button("Supprimer", icon=":material/delete:", key=f"del_admin_{alerte['id_alerte']}", use_container_width=True, help="Supprimer cette alerte"):
                                    succes = db_manager.supprimer_alerte(alerte['id_alerte'])
                                    if succes:
                                        st.toast("Alerte effacée de la base de données !", icon=":material/delete_forever:")
                                        time.sleep(1)
                                        st.rerun()
                                    else:
                                        st.error("Erreur lors de la suppression.", icon=":material/error:")

                            chemin_img = alerte.get('chemin_image')
                            if chemin_img and os.path.exists(chemin_img):
                                st.image(chemin_img, caption=f"Capture d'écran de l'incident à {alerte['date_heure']}", use_container_width=True)
                            else:
                                st.warning("Aucune preuve visuelle n'a été trouvée sur le serveur pour cette alerte.", icon=":material/warning:")

        elif choix_menu == "Paramètres":
            st.markdown("<h1 style='display: flex; align-items: center; gap: 15px;'><i class='bi bi-gear'></i> Paramètres du compte</h1>", unsafe_allow_html=True)
            st.markdown("<hr style='border: 1px solid rgba(255,255,255,0.1); margin: 10px 0 20px 0;'>", unsafe_allow_html=True)

            st.markdown("<h3 style='font-size: 20px;'>Sécurité et Mot de passe</h3>", unsafe_allow_html=True)

            # L'email de l'utilisateur connecté est déjà sauvegardé dans st.session_state
            email_actuel = st.session_state['email']

            with st.form("form_parametres", clear_on_submit=True):
                # 1. Demander l'ancien mot de passe pour vérifier l'identité
                ancien_mdp = st.text_input("Mot de passe actuel", type="password", placeholder="Entrez votre mot de passe actuel")

                # 2. Demander le nouveau mot de passe deux fois pour éviter les fautes de frappe
                col1, col2 = st.columns(2)
                with col1:
                    nouveau_mdp = st.text_input("Nouveau mot de passe", type="password", placeholder="Nouveau mot de passe")
                with col2:
                    confirmer_mdp = st.text_input("Confirmer le nouveau mot de passe", type="password", placeholder="Retapez le nouveau mot de passe")

                st.markdown("<br>", unsafe_allow_html=True)
                submit_param = st.form_submit_button("Mettre à jour le mot de passe", type="primary")

                if submit_param:
                    if not ancien_mdp or not nouveau_mdp or not confirmer_mdp:
                        st.warning("Veuillez remplir tous les champs.")
                    elif nouveau_mdp != confirmer_mdp:
                        st.error("Les nouveaux mots de passe ne correspondent pas.")
                    else:
                        # ÉTAPE 1 : Vérifier si l'ancien mot de passe est correct
                        # On réutilise la fonction d'authentification  pour vérifier !
                        user_valide = db_manager.authentifier_utilisateur(email_actuel, ancien_mdp)

                        if user_valide:
                            # ÉTAPE 2 : Si c'est le bon utilisateur, on met à jour le mot de passe
                            succes = db_manager.modifier_mot_de_passe(email_actuel, nouveau_mdp)

                            if succes:
                                st.success("Votre mot de passe a été mis à jour avec succès !")
                            else:
                                st.error("Erreur de la base de données lors de la mise à jour.")
                        else:
                            st.error("Le mot de passe actuel est incorrect. Modification refusée.")

    # 2. Vues Surveillant
    elif st.session_state['role'] == 'surveillant':
        if choix_menu == "Caméra en direct":
            st.markdown("<h1 style='display: flex; align-items: center; gap: 15px;'><i class='bi bi-camera-video'></i> Surveillance en direct</h1>", unsafe_allow_html=True)
            st.info("Flux vidéo en temps réel et détection des anomalies.")
            st.markdown("<br>", unsafe_allow_html=True)

            if 'camera_active' not in st.session_state:
                st.session_state['camera_active'] = False

            # ── Sélection de l'examen préconfiguré ────────────────────────────────────────
            examens_prets = db_manager.recuperer_examens_prepares()

            if not examens_prets:
                st.warning("Aucun examen n'a été planifié par l'administrateur. Veuillez contacter la scolarité.")
            else:
                # Création d'un dictionnaire pour l'affichage dans le selectbox
                options_examens = {
                    ex['id_session']: f"{ex['module']} - {ex['filiere']} ({ex['section']})"
                    for ex in examens_prets
                }

                session_choisie_id = st.selectbox(
                    ":material/school: Sélectionner l'examen à surveiller",
                    options=list(options_examens.keys()),
                    format_func=lambda x: options_examens[x]
                )

                # Récupération de la liste JSON des objets interdits pour cette session précise
                session_details = next((ex for ex in examens_prets if ex['id_session'] == session_choisie_id), None)
                objets_interdits_db = db.parse_forbidden_object_ids(
                    session_details['liste_objets_interdits'] if session_details else None
                )

                col_cfg1, col_cfg2 = st.columns([1, 2])
                with col_cfg1:
                    nombre_attendu = st.number_input(
                        "👥 Nombre d'élèves attendus",
                        min_value=0, max_value=500, value=0, step=1
                    )

                col1, col2, col3 = st.columns([1, 1.5, 1])
                with col1:
                    if st.button("Activer la Caméra", icon=":material/videocam:", type="primary", width="stretch"):
                        # L'examen passe en cours (pour enregistrer qui surveille), mais reste disponible
                        db_manager.demarrer_surveillance_preconfiguree(session_choisie_id, st.session_state['id_user'])

                        st.session_state['id_session_active'] = session_choisie_id
                        st.session_state['camera_active'] = True
                        st.session_state['objets_interdits_actuels'] = objets_interdits_db

                with col2:
                    if st.button("Arrêter la Caméra", icon=":material/stop_circle:", width="stretch"):
                        # On coupe juste le flux vidéo localement. L'examen RESTE OUVERT.
                        st.session_state['camera_active'] = False
                        st.rerun()

                with col3:
                    if st.button("Actualiser", icon=":material/refresh:", width="stretch"):
                        st.rerun()

                # --- Flux vidéo ---
                if st.session_state['camera_active'] and 'id_session_active' in st.session_state:
                    import threading

                    @st.cache_resource
                    def get_modele():
                        return rl.charger_modele()

                    @st.cache_resource
                    def get_visages():
                        return rl.charger_encodages_connus()

                    # 1. LES VARIABLES DOIVENT ÊTRE DÉCLARÉES ICI
                    app_model = get_modele()
                    visages_connus = get_visages()

                    alerte_placeholder   = st.empty()
                    comptage_placeholder = st.empty()
                    frame_placeholder    = st.empty()

                    # 2. DÉCLARATION DU STOP_EVENT
                    stop_event = threading.Event()

                    # 3. LE BLOC TRY...EXCEPT...FINALLY
                    try:
                        for frame_rgb, alerte, message, nb_detectes, objets_detectes in rl.generer_frames(
                            visages_connus,
                            app_model,
                            stop_event,
                            st.session_state['id_session_active'],
                            st.session_state['objets_interdits_actuels']
                        ):

                            # Affichage du flux vidéo
                            frame_placeholder.image(frame_rgb, channels="RGB", width="stretch")

                            # Mise à jour du compteur
                            if nb_detectes != nombre_attendu:
                                comptage_placeholder.error(f":material/group_remove: Décalage : {nb_detectes} détectés / {nombre_attendu} attendus")
                            else:
                                comptage_placeholder.success(f":material/groups: Compte bon : {nb_detectes} personnes")

                            # Affichage des alertes
                            if alerte:
                                alerte_placeholder.error(f":material/warning: {message}")
                            else:
                                alerte_placeholder.empty()

                    except Exception as e:
                        st.error(f"Erreur inattendue : {e}")

                    finally:
                        # 4. LE SET() DOIT ÊTRE ALIGNÉ AVEC TRY ET EXCEPT
                        stop_event.set()

        elif choix_menu == "Historique":
            st.markdown("<h1 style='display: flex; align-items: center; gap: 15px;'><i class='bi bi-clock-history'></i> Historique des Alertes</h1>", unsafe_allow_html=True)
            st.info("Consultez les événements de la session d'examen en cours ainsi que les preuves visuelles.")

            # --- Filtres ---
            st.markdown("<br>", unsafe_allow_html=True)
            col_filt1, col_filt2 = st.columns(2)
            with col_filt1:
                filtre_fil = st.selectbox("Filtrer par filière", ["Toutes", "Génie Logiciel", "MIP", "BCG", "Mathématiques Appliquées"])
            with col_filt2:
                filtre_sec = st.selectbox("Filtrer par section", ["Toutes", "Section 1", "Section 2", "Section 3", "Unique"])

            # Récupérer les alertes depuis la base de données avec les filtres
            alertes = db_manager.recuperer_alertes(filtre_fil, filtre_sec)

            if not alertes:
                st.success("Aucune anomalie détectée pour cette classe.")
            else:
                _afficher_actions_selection_alertes(
                    alertes,
                    selection_key="alertes_selectionnees_surv",
                    checkbox_prefix="check_alerte_",
                    select_all_key="select_all_surv",
                    deselect_all_key="deselect_all_surv",
                    delete_selected_key="del_selected_surv",
                )
                st.markdown("<br>", unsafe_allow_html=True)

                for alerte in alertes:
                    if "Intrus" in alerte['type_alerte']:
                        icone_pro = ":material/warning:"
                    else:
                        icone_pro = ":material/smartphone:"

                    # On gère le cas où l'alerte n'a pas de session liée (anciennes alertes par ex)
                    filiere_aff = alerte.get('filiere') if alerte.get('filiere') else "Inconnue"
                    section_aff = alerte.get('section') if alerte.get('section') else "Inconnue"

                    titre = f"{alerte['date_heure']} - {alerte['type_alerte']} ({filiere_aff} - {section_aff})"

                    col_check, col_alerte = st.columns([0.12, 0.88])
                    with col_check:
                        _afficher_checkbox_alerte(
                            alerte,
                            selection_key="alertes_selectionnees_surv",
                            checkbox_prefix="check_alerte_",
                        )

                    with col_alerte:
                        with st.expander(label=titre, icon=icone_pro):
                            # On divise en 3 colonnes ici aussi
                            col_desc, col_pdf, col_btn = st.columns([3.5, 1, 1])

                            with col_desc:
                                st.markdown(f"**Description :** {alerte['description']}")
                                if alerte.get('nom_objet'):
                                    st.markdown(f"**Objet détecté :** {alerte['nom_objet']}")

                            with col_pdf:
                                pdf_bytes = generer_rapport_alerte_pdf(alerte)
                                st.download_button(
                                    label="Exporter",
                                    icon=":material/picture_as_pdf:",
                                    data=pdf_bytes,
                                    file_name=f"Incident_{alerte['id_alerte']}.pdf",
                                    mime="application/pdf",
                                    key=f"dl_surv_{alerte['id_alerte']}",
                                    use_container_width=True
                                )

                            with col_btn:
                                if st.button("", icon=":material/delete:", key=f"del_{alerte['id_alerte']}", use_container_width=True):
                                    succes = db_manager.supprimer_alerte(alerte['id_alerte'])
                                    if succes:
                                        st.toast("L'alerte et la capture ont été supprimées !", icon=":material/check_circle:")
                                        time.sleep(1)
                                        st.rerun()
                                    else:
                                        st.error("Erreur lors de la suppression.")

                            # Récupérer et afficher l'image
                            chemin_img = alerte.get('chemin_image')

                            if chemin_img and os.path.exists(chemin_img):
                                st.image(chemin_img, caption=f"Capture d'écran de l'alerte à {alerte['date_heure']}", width="stretch")
                            else:
                                st.warning("Aucune preuve visuelle n'est associée à cette alerte.")

        elif choix_menu == "Paramètres":
            st.markdown("<h1 style='display: flex; align-items: center; gap: 15px;'><i class='bi bi-gear'></i> Paramètres du compte</h1>", unsafe_allow_html=True)
            st.markdown("<hr style='border: 1px solid rgba(255,255,255,0.1); margin: 10px 0 20px 0;'>", unsafe_allow_html=True)

            st.markdown("<h3 style='font-size: 20px;'>Sécurité et Mot de passe</h3>", unsafe_allow_html=True)

            # L'email de l'utilisateur connecté est déjà sauvegardé dans st.session_state
            email_actuel = st.session_state['email']

            with st.form("form_parametres", clear_on_submit=True):
                # 1. Demander l'ancien mot de passe pour vérifier l'identité
                ancien_mdp = st.text_input("Mot de passe actuel", type="password", placeholder="Entrez votre mot de passe actuel")

                # 2. Demander le nouveau mot de passe deux fois pour éviter les fautes de frappe
                col1, col2 = st.columns(2)
                with col1:
                    nouveau_mdp = st.text_input("Nouveau mot de passe", type="password", placeholder="Nouveau mot de passe")
                with col2:
                    confirmer_mdp = st.text_input("Confirmer le nouveau mot de passe", type="password", placeholder="Retapez le nouveau mot de passe")

                st.markdown("<br>", unsafe_allow_html=True)
                submit_param = st.form_submit_button("Mettre à jour le mot de passe", type="primary")

                if submit_param:
                    if not ancien_mdp or not nouveau_mdp or not confirmer_mdp:
                        st.warning("Veuillez remplir tous les champs.")
                    elif nouveau_mdp != confirmer_mdp:
                        st.error("Les nouveaux mots de passe ne correspondent pas.")
                    else:
                        # ÉTAPE 1 : Vérifier si l'ancien mot de passe est correct
                        # On réutilise la fonction d'authentification  pour vérifier !
                        user_valide = db_manager.authentifier_utilisateur(email_actuel, ancien_mdp)

                        if user_valide:
                            # ÉTAPE 2 : Si c'est le bon utilisateur, on met à jour le mot de passe
                            succes = db_manager.modifier_mot_de_passe(email_actuel, nouveau_mdp)

                            if succes:
                                st.success("Votre mot de passe a été mis à jour avec succès !")
                            else:
                                st.error("Erreur de la base de données lors de la mise à jour.")
                        else:
                            st.error("Le mot de passe actuel est incorrect. Modification refusée.")
