# Projet_PFE_systeme_surveillance
# Projet de Fin d'Études (2026) : Système Intelligent pour Salles d'Examen

**Faculté des Sciences et Techniques (FST) Errachidia - Université Moulay Ismaïl (UMI)**

**Sous la supervision de :** Pr. Skouta  
**Équipe du projet :** Mohamed Hadi Ahmidan & Aymane Elhanafi

---

## Description du Projet
Ce projet consiste à développer un système de surveillance intelligent dédié aux salles d'examen. Il intègre une interface web moderne et des modèles d'Intelligence Artificielle (Computer Vision) pour assister les surveillants et les administrateurs dans la détection d'anomalies en temps réel.

---

## Module 1 : Interface Web & Gestion des Utilisateurs

Ce premier module se concentre sur la mise en place de la plateforme frontend, l'ergonomie (UI/UX) et la préparation de l'architecture backend pour la gestion des accès.

### Ce qui a été réalisé (Frontend - Streamlit)
- [x] Configuration de l'environnement de travail et structuration du projet.
- [x] Conception de l'interface graphique avec un design moderne (Effet Glassmorphism via Custom CSS).
- [x] Développement de la page d'authentification sécurisée (Rôles : Administrateur / Surveillant).
- [x] Création du tableau de bord (Dashboard) avec navigation latérale.
- [x] Interface **"Gestion des Utilisateurs"** :
  - Formulaire d'ajout de nouveaux comptes.
  - Tableau de données interactif avec barre de recherche.
  - Boutons d'actions rapides contextuels (Modifier / Supprimer).
- [x] Interface **"Paramètres"** (Consultation des profils, changement de mot de passe avec validation frontend, préférences système).
- [x] Préparation et exportation de la base de données (`surveillance_examens.sql`).

### Ce qu'il reste à faire (Backend & Base de Données)
- [ ] Connecter l'application Streamlit à la base de données (MySQL/SQLite).
- [ ] Remplacer la logique d'authentification statique par des requêtes SQL dynamiques.
- [ ] Implémenter le CRUD (Create, Read, Update, Delete) complet pour le module "Utilisateurs".
- [ ] Rendre le tableau d'affichage des comptes 100% dynamique (Synchronisation avec la BDD).
- [ ] Connecter le formulaire de changement de mot de passe au backend.

---

## Technologies Utilisées (Pour l'instant)
* **Frontend :** Python, Streamlit, Pandas, CSS
* **Base de données :** MySQL, DBeaver / phpMyAdmin
* **Versionnement :** Git & GitHub

*(La suite du projet intégrera OpenCV et YOLO pour le module de vision par ordinateur).*