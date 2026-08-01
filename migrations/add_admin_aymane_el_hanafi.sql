-- Ajoute l'administrateur Aymane El hanafi s'il n'existe pas encore.
-- Si l'email existe deja, aligne le nom, le prenom et le role.
INSERT INTO utilisateur (nom, prenom, email, mot_de_passe, role)
VALUES (
  'El hanafi',
  'Aymane',
  'aelhanafi22@gmail.com',
  '$2b$12$zxD2Mz7ImQSzXDkFogt7t.KAvQCdI5kDFLDVm1opswFaTfaj/5uvC',
  'Administrateur'
)
ON DUPLICATE KEY UPDATE
  nom = VALUES(nom),
  prenom = VALUES(prenom),
  mot_de_passe = VALUES(mot_de_passe),
  role = VALUES(role);
