-- Migration compatible avec la base existante `surveillance_examens`.
-- Objectif final du catalogue objet_interdit :
-- Smartphone, Ecouteurs, Calculatrice uniquement pour les objets YOLO du projet.
-- Requiert MySQL 8+ pour JSON_TABLE.

USE surveillance_examens;

START TRANSACTION;

INSERT INTO objet_interdit (nom_objet)
SELECT 'Smartphone'
WHERE NOT EXISTS (
    SELECT 1 FROM objet_interdit WHERE nom_objet = 'Smartphone'
);

INSERT INTO objet_interdit (nom_objet)
SELECT 'Ecouteurs'
WHERE NOT EXISTS (
    SELECT 1 FROM objet_interdit WHERE nom_objet = 'Ecouteurs'
);

INSERT INTO objet_interdit (nom_objet)
SELECT 'Calculatrice'
WHERE NOT EXISTS (
    SELECT 1 FROM objet_interdit WHERE nom_objet = 'Calculatrice'
);

CREATE TEMPORARY TABLE tmp_objets_canoniques AS
SELECT nom_objet, MIN(id_objet) AS id_canonique
FROM objet_interdit
WHERE nom_objet IN ('Smartphone', 'Ecouteurs', 'Calculatrice')
GROUP BY nom_objet;

SET @id_calculatrice = (
    SELECT id_canonique
    FROM tmp_objets_canoniques
    WHERE nom_objet = 'Calculatrice'
);

-- Les anciennes alertes liées à Document deviennent des alertes Calculatrice.
UPDATE alerte a
JOIN objet_interdit oi ON a.id_objet = oi.id_objet
SET a.id_objet = @id_calculatrice
WHERE oi.nom_objet = 'Document'
  AND @id_calculatrice IS NOT NULL;

-- Les alertes liées à des doublons Smartphone/Ecouteurs/Calculatrice pointent
-- vers l'ID canonique afin de pouvoir supprimer les doublons sans erreur FK.
UPDATE alerte a
JOIN objet_interdit oi ON a.id_objet = oi.id_objet
JOIN tmp_objets_canoniques c ON c.nom_objet = oi.nom_objet
SET a.id_objet = c.id_canonique
WHERE a.id_objet <> c.id_canonique;

-- Reconstruit les listes JSON des sessions :
-- - Document -> Calculatrice
-- - doublons -> ID canonique
-- - autres IDs non gérés par YOLO ignorés
CREATE TEMPORARY TABLE tmp_sessions_objets AS
SELECT id_session, JSON_ARRAYAGG(id_objet) AS nouvelle_liste
FROM (
    SELECT DISTINCT
        s.id_session,
        CASE
            WHEN oi.nom_objet = 'Document' THEN @id_calculatrice
            WHEN oi.nom_objet IN ('Smartphone', 'Ecouteurs', 'Calculatrice') THEN c.id_canonique
            ELSE NULL
        END AS id_objet
    FROM session_surveillance s
    JOIN JSON_TABLE(
        CASE
            WHEN s.liste_objets_interdits IS NOT NULL AND JSON_VALID(s.liste_objets_interdits)
            THEN s.liste_objets_interdits
            ELSE JSON_ARRAY()
        END,
        '$[*]' COLUMNS (id_objet_json INT PATH '$')
    ) jt
    JOIN objet_interdit oi ON oi.id_objet = jt.id_objet_json
    LEFT JOIN tmp_objets_canoniques c ON c.nom_objet = oi.nom_objet
) objets_session
WHERE id_objet IS NOT NULL
GROUP BY id_session;

UPDATE session_surveillance s
JOIN tmp_sessions_objets t ON t.id_session = s.id_session
SET s.liste_objets_interdits = t.nouvelle_liste;

-- Supprime Document après migration des FK et des JSON.
DELETE FROM objet_interdit
WHERE nom_objet = 'Document';

-- Supprime les doublons des trois objets valides, en gardant l'ID canonique.
DELETE oi
FROM objet_interdit oi
JOIN tmp_objets_canoniques c ON c.nom_objet = oi.nom_objet
WHERE oi.id_objet <> c.id_canonique;

DROP TEMPORARY TABLE IF EXISTS tmp_sessions_objets;
DROP TEMPORARY TABLE IF EXISTS tmp_objets_canoniques;

COMMIT;

SELECT id_objet, nom_objet
FROM objet_interdit
WHERE nom_objet IN ('Smartphone', 'Ecouteurs', 'Calculatrice')
ORDER BY id_objet;
