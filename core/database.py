import mysql.connector
import bcrypt
import os
import json
from dotenv import load_dotenv
from datetime import datetime

load_dotenv()

FORBIDDEN_OBJECT_NAMES = ("Smartphone", "Ecouteurs", "Calculatrice")


def normalize_forbidden_object_name(name):
    """Mappe les noms YOLO acceptés vers objet_interdit.nom_objet."""
    normalized = str(name or "").strip().lower().replace("_", " ").replace("-", " ")
    normalized = " ".join(normalized.split())
    mapping = {
        "smartphone": "Smartphone",
        "phone": "Smartphone",
        "cell phone": "Smartphone",
        "mobile": "Smartphone",
        "ecouteur": "Ecouteurs",
        "ecouteurs": "Ecouteurs",
        "headphones": "Ecouteurs",
        "earphones": "Ecouteurs",
        "earbuds": "Ecouteurs",
        "calculator": "Calculatrice",
        "calculatrice": "Calculatrice",
    }
    return mapping.get(normalized)


def parse_forbidden_object_ids(value):
    """Parse le JSON liste_objets_interdits et retourne une liste d'IDs int."""
    if not value:
        return []
    try:
        ids = json.loads(value) if isinstance(value, str) else value
        if not isinstance(ids, list):
            return []
        return [int(id_objet) for id_objet in ids if str(id_objet).strip().isdigit()]
    except (TypeError, ValueError, json.JSONDecodeError) as e:
        print(f"Erreur parsing liste_objets_interdits : {e}")
        return []


class DatabaseManager:
    def __init__(self):
        """Initialisation des paramètres depuis l'environnement local."""
        self.config = {
            "host": os.getenv("DB_HOST", "localhost"),
            "port": int(os.getenv("DB_PORT", 8889)),
            "user": os.getenv("DB_USER", "root"),
            "password": os.getenv("DB_PASS", ""),
            "database": os.getenv("DB_NAME", "surveillance_examens")
        }

    def _get_connection(self):
        """Méthode privée pour créer une nouvelle connexion."""
        return mysql.connector.connect(**self.config)

    def authentifier_utilisateur(self, email, password_saisi):
        """Vérifie les identifiants et retourne les infos utilisateur si OK."""
        try:
            conn = self._get_connection()
            cursor = conn.cursor(dictionary=True)
            
            query = "SELECT * FROM utilisateur WHERE email = %s"
            cursor.execute(query, (email,))
            user = cursor.fetchone()
            cursor.close()
            conn.close()
            
            if user:
                # Vérification du hachage
                if bcrypt.checkpw(password_saisi.encode('utf-8'), user['mot_de_passe'].encode('utf-8')):
                    return user
            return None
        except Exception as e:
            print(f"Erreur d'authentification : {e}")
            return None

    def modifier_mot_de_passe(self, email, nouveau_mdp_clair):
        """Hache le nouveau mot de passe et l'enregistre."""
        try:
            
            salt = bcrypt.gensalt()
            nouveau_mdp_hash = bcrypt.hashpw(nouveau_mdp_clair.encode('utf-8'), salt).decode('utf-8')
            
            conn = self._get_connection()
            cursor = conn.cursor()
            
            query = "UPDATE utilisateur SET mot_de_passe = %s WHERE email = %s"
            cursor.execute(query, (nouveau_mdp_hash, email))
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            print(f"Erreur lors de la mise à jour : {e}")
            return False

    def ajouter_utilisateur(self, nom, prenom, email, mdp_clair, role):
        """Exemple d'une nouvelle fonction pour la gestion des comptes."""
        try:
            nom = nom.strip()
            prenom = prenom.strip()
            email = email.strip().lower()

            salt = bcrypt.gensalt()
            mdp_hash = bcrypt.hashpw(mdp_clair.encode('utf-8'), salt).decode('utf-8')
            
            conn = self._get_connection()
            cursor = conn.cursor()
            query = "INSERT INTO utilisateur (nom, prenom, email, mot_de_passe, role) VALUES (%s, %s, %s, %s, %s)"
            cursor.execute(query, (nom, prenom, email, mdp_hash, role))
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            print(f"Erreur ajout utilisateur : {e}")
            return False
    
    def modifier_utilisateur(self, email_actuel, nouveau_nom, nouveau_prenom, nouvel_email, nouveau_role):
        """Modifie les informations d'un utilisateur existant (sans toucher au mot de passe)."""
        try:
            email_actuel = email_actuel.strip().lower()
            nouveau_nom = nouveau_nom.strip()
            nouveau_prenom = nouveau_prenom.strip()
            nouvel_email = nouvel_email.strip().lower()

            conn = self._get_connection()
            cursor = conn.cursor()
            query = """
                UPDATE utilisateur 
                SET nom = %s, prenom = %s, email = %s, role = %s 
                WHERE email = %s
            """
            cursor.execute(query, (nouveau_nom, nouveau_prenom, nouvel_email, nouveau_role, email_actuel))
            conn.commit()
            
            # Vérifier si une ligne a bien été modifiée
            modifie = cursor.rowcount > 0 
            conn.close()
            return modifie
        except Exception as e:
            print(f"Erreur lors de la modification de l'utilisateur : {e}")
            return False

    def supprimer_utilisateur(self, email):
        """Supprime un utilisateur de la base de données en utilisant son email."""
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            query = "DELETE FROM utilisateur WHERE email = %s"
            cursor.execute(query, (email,))
            conn.commit()
            
            # Vérifier si une ligne a bien été supprimée
            supprime = cursor.rowcount > 0
            conn.close()
            return supprime
        except Exception as e:
            print(f"Erreur lors de la suppression de l'utilisateur : {e}")
            return False
    def recuperer_utilisateurs(self):
        """Récupère tous les utilisateurs de la base de données."""
        try:
            conn = self._get_connection()
            # dictionary=True bach nqdro nqraw les colonnes b s-smiyat dyalhom
            cursor = conn.cursor(dictionary=True) 
            cursor.execute("""
                SELECT id_user, nom, prenom, email, role
                FROM utilisateur
                ORDER BY nom, prenom
            """)
            resultat = cursor.fetchall()
            conn.close()
            return resultat
        except Exception as e:
            print(f"Erreur lors de la récupération des utilisateurs : {e}")
            return []

    def ajouter_eleve(self, nom, prenom, cne, filiere, section, chemin_image_reference=None, encodage_visage=None):
        """Ajoute un élève avec sa filière, section et encodage."""
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            query = """
                INSERT INTO eleve (nom, prenom, cne, filiere, section, chemin_image_reference, encodage_visage)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
            """
            encodage_json = json.dumps(encodage_visage) if encodage_visage is not None else None
            cursor.execute(query, (nom, prenom, cne, filiere, section, chemin_image_reference, encodage_json))
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            print(f"Erreur ajout élève : {e}")
            return False

    def recuperer_eleves(self):
        """Récupère les élèves avec leur filière et section."""
        try:
            conn = self._get_connection()
            cursor = conn.cursor(dictionary=True)
            cursor.execute("""
                SELECT id_eleve, nom, prenom, cne, filiere, section, chemin_image_reference,
                       encodage_visage IS NOT NULL AS est_encode
                FROM eleve
                ORDER BY filiere, section, nom
            """)
            resultat = cursor.fetchall()
            conn.close()
            return resultat
        except Exception as e:
            print(f"Erreur lors de la récupération des élèves : {e}")
            return []
    def supprimer_eleve(self, id_eleve):
        """Supprime un élève de la base de données."""
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            query = "DELETE FROM eleve WHERE id_eleve = %s"
            cursor.execute(query, (id_eleve,))
            conn.commit()
            
            supprime = cursor.rowcount > 0
            conn.close()
            return supprime
        except Exception as e:
            print(f"Erreur lors de la suppression de l'élève : {e}")
            return False

    def modifier_eleve(self, id_eleve, nom, prenom, cne, filiere, section):
        """Modifie les informations d'un élève existant."""
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            query = """
                UPDATE eleve 
                SET nom = %s, prenom = %s, cne = %s, filiere = %s, section = %s 
                WHERE id_eleve = %s
            """
            cursor.execute(query, (nom, prenom, cne, filiere, section, id_eleve))
            conn.commit()
            
            modifie = cursor.rowcount > 0 
            conn.close()
            return modifie
        except Exception as e:
            print(f"Erreur lors de la modification de l'élève : {e}")
            return False

    def recuperer_alertes(self, filiere_filtre=None, section_filtre=None):
        """Récupère l'historique des alertes en filtrant par filière et section."""
        try:
            conn = self._get_connection()
            cursor = conn.cursor(dictionary=True)
            
            query = """
                SELECT
                    a.id_alerte,
                    a.type_alerte,
                    a.date_heure,
                    a.description,
                    a.id_session,
                    a.id_eleve,
                    a.id_objet,
                    a.chemin_image,
                    s.module,
                    s.filiere,
                    s.section,
                    oi.nom_objet
                FROM alerte a
                LEFT JOIN session_surveillance s ON a.id_session = s.id_session
                LEFT JOIN objet_interdit oi ON a.id_objet = oi.id_objet
                WHERE 1=1
            """
            params = []
            if filiere_filtre and filiere_filtre != "Toutes":
                query += " AND s.filiere = %s"
                params.append(filiere_filtre)
            if section_filtre and section_filtre != "Toutes":
                query += " AND s.section = %s"
                params.append(section_filtre)
                
            query += " ORDER BY a.date_heure DESC"
            
            cursor.execute(query, params)
            resultat = cursor.fetchall()
            conn.close()
            return resultat
        except Exception as e:
            print(f"Erreur lors de la récupération des alertes : {e}")
            return []
    def supprimer_alerte(self, id_alerte):
        """Supprime une alerte de la base de données et supprime l'image associée du disque."""
        try:
            conn = self._get_connection()
            cursor = conn.cursor(dictionary=True)
            
            
            cursor.execute("SELECT chemin_image FROM alerte WHERE id_alerte = %s", (id_alerte,))
            alerte = cursor.fetchone()
            
            
            if alerte and alerte.get('chemin_image'):
                chemin_img = alerte['chemin_image']
                if os.path.exists(chemin_img):
                    os.remove(chemin_img) 
                    
            
            cursor.execute("DELETE FROM alerte WHERE id_alerte = %s", (id_alerte,))
            conn.commit()
            
            supprime = cursor.rowcount > 0
            conn.close()
            return supprime
        except Exception as e:
            print(f"Erreur lors de la suppression de l'alerte : {e}")
            return False
    def creer_session_surveillance(self, id_user, filiere, section, module="Session directe", liste_objets_interdits=None):
        """Crée une nouvelle session et retourne son ID."""
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            date_debut = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            objets_json = json.dumps(parse_forbidden_object_ids(liste_objets_interdits))
            query = """
                INSERT INTO session_surveillance
                    (module, date_heure_debut, id_user, filiere, section, liste_objets_interdits, statut)
                VALUES (%s, %s, %s, %s, %s, %s, 'En cours')
            """
            cursor.execute(query, (module, date_debut, id_user, filiere, section, objets_json))
            conn.commit()
            id_session = cursor.lastrowid
            conn.close()
            return id_session
        except Exception as e:
            print(f"Erreur création session : {e}")
            return None

    def recuperer_catalogue_objets(self):
        """Récupère la liste globale des objets interdits pour la configuration de l'Admin."""
        return self.get_all_forbidden_objects()

    def ensure_forbidden_objects_catalog(self, cursor):
        """Ajoute les objets interdits gérés par YOLO s'ils manquent en BD."""
        for nom_objet in FORBIDDEN_OBJECT_NAMES:
            cursor.execute(
                """
                INSERT INTO objet_interdit (nom_objet)
                SELECT %s
                WHERE NOT EXISTS (
                    SELECT 1 FROM objet_interdit WHERE nom_objet = %s
                )
                """,
                (nom_objet, nom_objet),
            )

    def get_all_forbidden_objects(self):
        """Récupère uniquement les objets présents en BD et gérés par la détection."""
        try:
            conn = self._get_connection()
            cursor = conn.cursor(dictionary=True)
            self.ensure_forbidden_objects_catalog(cursor)
            conn.commit()
            placeholders = ", ".join(["%s"] * len(FORBIDDEN_OBJECT_NAMES))
            cursor.execute(
                f"""
                SELECT id_objet, nom_objet
                FROM objet_interdit
                WHERE nom_objet IN ({placeholders})
                ORDER BY FIELD(nom_objet, 'Smartphone', 'Ecouteurs', 'Calculatrice'), nom_objet
                """,
                FORBIDDEN_OBJECT_NAMES,
            )
            resultats = cursor.fetchall()
            conn.close()
            return resultats
        except Exception as e:
            print(f"Erreur catalogue objets : {e}")
            return []

    def get_forbidden_object_id(self, name):
        """Retourne id_objet depuis objet_interdit.nom_objet après normalisation YOLO."""
        nom_objet = normalize_forbidden_object_name(name)
        if not nom_objet:
            return None
        try:
            conn = self._get_connection()
            cursor = conn.cursor(dictionary=True)
            cursor.execute(
                "SELECT id_objet FROM objet_interdit WHERE nom_objet = %s LIMIT 1",
                (nom_objet,),
            )
            row = cursor.fetchone()
            conn.close()
            return int(row["id_objet"]) if row else None
        except Exception as e:
            print(f"Erreur récupération id_objet '{nom_objet}' : {e}")
            return None

    def get_session_forbidden_object_ids(self, id_session):
        """Récupère et parse liste_objets_interdits pour la session active."""
        try:
            conn = self._get_connection()
            cursor = conn.cursor(dictionary=True)
            cursor.execute(
                "SELECT liste_objets_interdits FROM session_surveillance WHERE id_session = %s",
                (id_session,),
            )
            row = cursor.fetchone()
            conn.close()
            return parse_forbidden_object_ids(row["liste_objets_interdits"] if row else None)
        except Exception as e:
            print(f"Erreur récupération objets session {id_session} : {e}")
            return []

    def is_object_allowed_for_alert(self, id_session, object_name):
        """Vérifie que l'objet détecté existe en BD et est sélectionné dans la session."""
        nom_objet = normalize_forbidden_object_name(object_name)
        id_objet = self.get_forbidden_object_id(nom_objet)
        ids_session = self.get_session_forbidden_object_ids(id_session)
        autorise = bool(id_objet and ids_session and id_objet in ids_session)
        print(
            "[OBJET INTERDIT] "
            f"session_active={id_session}, detecte={object_name}, normalise={nom_objet}, "
            f"id_objet={id_objet}, ids_session={ids_session}, "
            f"decision={'alerte' if autorise else 'ignore'}"
        )
        return autorise, id_objet, nom_objet

    def create_forbidden_object_alert(self, id_session, object_name, chemin_image=None, id_eleve=None):
        """Insère une alerte Objet Interdit avec le vrai id_objet, si la session l'autorise."""
        autorise, id_objet, nom_objet = self.is_object_allowed_for_alert(id_session, object_name)
        if not autorise:
            return False
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO alerte
                    (type_alerte, date_heure, description, id_session, id_eleve, id_objet, chemin_image)
                VALUES ('Objet Interdit', NOW(), %s, %s, %s, %s, %s)
                """,
                (
                    f"Objet interdit détecté : {nom_objet}",
                    id_session,
                    id_eleve,
                    id_objet,
                    chemin_image,
                ),
            )
            conn.commit()
            conn.close()
            print(f"[MYSQL] Alerte Objet Interdit enregistrée: {nom_objet} id_objet={id_objet}")
            return True
        except Exception as e:
            print(f"Erreur création alerte objet interdit : {e}")
            return False

    def preparer_session_examen(self, id_user_admin, module, filiere, section, liste_objets_json, date_debut_str, date_fin_str):
        """L'Admin prépare une session avec des dates planifiées."""
        try:
            liste_objets_json = json.dumps(parse_forbidden_object_ids(liste_objets_json))
            conn = self._get_connection()
            cursor = conn.cursor()
            query = """
                INSERT INTO session_surveillance 
                (date_heure_debut, date_heure_fin, id_user, filiere, section, module, liste_objets_interdits, statut)
                VALUES (%s, %s, %s, %s, %s, %s, %s, 'Planifiée')
            """
            cursor.execute(query, (date_debut_str, date_fin_str, id_user_admin, filiere, section, module, liste_objets_json))
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            print(f"Erreur préparation session : {e}")
            return False

    def recuperer_examens_prepares(self):
        self.actualiser_statuts_examens()
        """Récupère les sessions planifiées ET celles déjà en cours pour que le surveillant puisse relancer la caméra."""
        try:
            conn = self._get_connection()
            cursor = conn.cursor(dictionary=True)
            cursor.execute("""
                SELECT id_session, module, filiere, section, liste_objets_interdits 
                FROM session_surveillance 
                WHERE statut IN ('Planifiée', 'En cours')
                ORDER BY date_heure_debut ASC
            """)
            resultats = cursor.fetchall()
            conn.close()
            return resultats
        except Exception as e:
            print(f"Erreur récupération examens : {e}")
            return []
    def recuperer_tous_les_examens(self):
        """Récupère l'historique complet des sessions pour le Dashboard Admin."""
        
        # 1. On actualise l'état temporel de la BDD d'abord !
        self.actualiser_statuts_examens() 
        
        try:
            conn = self._get_connection()
            cursor = conn.cursor(dictionary=True)
            cursor.execute("""
                SELECT id_session, module, filiere, section, liste_objets_interdits, statut, date_heure_debut 
                FROM session_surveillance 
                ORDER BY date_heure_debut DESC
            """)
            resultats = cursor.fetchall()
            conn.close()
            return resultats
        except Exception as e:
            print(f"Erreur récupération de tous les examens : {e}")
            return []
    def actualiser_statuts_examens(self):
        """Met à jour dynamiquement les statuts en fonction de l'heure actuelle (NOW)."""
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            # La logique métier SQL : 
            # - Si l'heure actuelle est avant le début -> Planifiée
            # - Si l'heure actuelle est entre le début et la fin -> En cours
            # - Si l'heure actuelle a dépassé la fin -> Terminée
            query = """
                UPDATE session_surveillance
                SET statut = CASE
                    WHEN NOW() < date_heure_debut THEN 'Planifiée'
                    WHEN NOW() >= date_heure_debut AND NOW() <= date_heure_fin THEN 'En cours'
                    WHEN NOW() > date_heure_fin THEN 'Terminée'
                    ELSE statut
                END
                WHERE date_heure_debut IS NOT NULL AND date_heure_fin IS NOT NULL
            """
            cursor.execute(query)
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"Erreur d'actualisation des statuts temporels : {e}")

    def demarrer_surveillance_preconfiguree(self, id_session, id_surveillant):
        """Le surveillant lance la session, on met le statut à 'En cours'."""
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            query = """
                UPDATE session_surveillance 
                SET statut = 'En cours', id_user = %s 
                WHERE id_session = %s
            """
            cursor.execute(query, (id_surveillant, id_session))
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            print(f"Erreur démarrage session : {e}")
            return False

    def terminer_session_surveillance(self, id_session):
        """Met fin à la session et met à jour le statut."""
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            # On récupère la date et l'heure actuelles
            date_reelle_fin = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            
            # On ajoute statut = 'Terminée' f la requête SQL
            query = """
                UPDATE session_surveillance 
                SET statut = 'Terminée', date_heure_fin = %s 
                WHERE id_session = %s
            """
            cursor.execute(query, (date_reelle_fin, id_session))
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            print(f"Erreur fin session : {e}")
            return False
        
    def mettre_a_jour_photo(self, id_user, chemin_photo):
        """Met à jour le chemin de la photo de profil d'un utilisateur spécifique."""
        try:
           
            conn = self._get_connection()
            cursor = conn.cursor()
            
            
            query = "UPDATE utilisateur SET chemin_photo = %s WHERE id_user = %s"
            cursor.execute(query, (chemin_photo, id_user))
            
            
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            print(f"Erreur lors de la mise à jour de la photo: {e}")
            return False
