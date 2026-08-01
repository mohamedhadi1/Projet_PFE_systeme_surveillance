import os
import cv2
from insightface.app import FaceAnalysis
import numpy as np
import json
import mysql.connector
from dotenv import load_dotenv

load_dotenv()

# 1. Configuration de la connexion à la base de données MySQL
db_config = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": int(os.getenv("DB_PORT", 8889)), 
    "user": os.getenv("DB_USER", "root"),
    "password": os.getenv("DB_PASS", ""), 
    "database": os.getenv("DB_NAME", "surveillance_examens")
}

# 2. Le chemin vers le dossier principal des images
DATASET_PATH = 'data/faces_dataset'

def generer_et_sauvegarder_encodages():
    try:
        # --- NOUVEAU : Chargement de InsightFace UNE SEULE FOIS ici ---
        print("Chargement du modèle InsightFace en cours (buffalo_l)...")
        app = FaceAnalysis(name='buffalo_l')
        app.prepare(ctx_id=0, det_size=(640, 640)) # ctx_id=0 pour CPU
        print("Modèle InsightFace chargé avec succès !")
        # -------------------------------------------------------------

        # Connexion à MySQL
        conn = mysql.connector.connect(**db_config)
        cursor = conn.cursor()
        print("Connexion à la base de données réussie !")

        # 3. Parcourir chaque sous-dossier (chaque CNE)
        for cne_folder in os.listdir(DATASET_PATH):
            folder_path = os.path.join(DATASET_PATH, cne_folder)
            
            # S'assurer que c'est bien un dossier
            if not os.path.isdir(folder_path):
                continue
                
            print(f"\n--- Traitement de l'étudiant avec CNE: {cne_folder} ---")
            
            encodages_etudiant = []
            
            # 4. Parcourir toutes les images de l'étudiant
            for filename in os.listdir(folder_path):
                if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(folder_path, filename)
                    
                    try:
                        # --- NOUVEAU : Encodage avec InsightFace Natif ---
                        
                        # Lire l'image avec OpenCV
                        img = cv2.imread(img_path)
                        
                        if img is None:
                            print(f" [Erreur] Impossible de lire l'image {filename}")
                            continue

                        # Détecter et encoder le visage
                        faces = app.get(img)
                        
                        if len(faces) > 0:
                            # On prend le premier visage trouvé
                            visage = faces[0]
                            # Extraction du vecteur (embedding de 512 dimensions)
                            encodages_etudiant.append(visage.embedding)
                            print(f" [OK] Visage encodé avec InsightFace depuis {filename}")
                        else:
                            print(f" [Attention] Aucun visage détecté dans {filename}")
                            
                        # -------------------------------------------------
                        
                    except Exception as e:
                        print(f" [Erreur Inattendue] Problème avec {filename} : {e}")
                        continue
            
            # 5. Si on a réussi à extraire des encodages, on les sauvegarde
            if len(encodages_etudiant) > 0:
                # Faire la moyenne de tous les encodages pour avoir un profil ultra-robuste
                moyenne_encodage = np.mean(encodages_etudiant, axis=0)
                
                # Convertir le numpy array en liste Python, puis en chaîne JSON
                encodage_json = json.dumps(moyenne_encodage.tolist())
                
                # 6. Mettre à jour la table ELEVE dans MySQL
                query = """
                    UPDATE eleve 
                    SET encodage_visage = %s 
                    WHERE cne = %s
                """
                cursor.execute(query, (encodage_json, cne_folder))
                
                # Vérifier si la mise à jour a touché une ligne (si l'étudiant existe)
                if cursor.rowcount > 0:
                    conn.commit()
                    print(f" => SUCCÈS : Encodage sauvegardé dans MySQL pour le CNE {cne_folder}")
                else:
                    print(f" => ERREUR : Aucun étudiant trouvé avec le CNE {cne_folder} dans la base de données. Ajoutez-le d'abord !")
            else:
                print(f" => ÉCHEC : Impossible de générer un encodage global pour {cne_folder}.")

        cursor.close()
        conn.close()
        print("\n=== Opération terminée avec succès ! ===")

    except mysql.connector.Error as err:
        print(f"Erreur de base de données : {err}")
    except Exception as e:
        print(f"Erreur inattendue : {e}")

if __name__ == "__main__":
    generer_et_sauvegarder_encodages()
