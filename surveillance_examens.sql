-- MySQL dump 10.13  Distrib 8.0.19, for Win64 (x86_64)
--
-- Host: localhost    Database: surveillance_examens
-- ------------------------------------------------------
-- Server version	5.5.5-10.4.32-MariaDB

/*!40101 SET @OLD_CHARACTER_SET_CLIENT=@@CHARACTER_SET_CLIENT */;
/*!40101 SET @OLD_CHARACTER_SET_RESULTS=@@CHARACTER_SET_RESULTS */;
/*!40101 SET @OLD_COLLATION_CONNECTION=@@COLLATION_CONNECTION */;
/*!50503 SET NAMES utf8mb4 */;
/*!40103 SET @OLD_TIME_ZONE=@@TIME_ZONE */;
/*!40103 SET TIME_ZONE='+00:00' */;
/*!40014 SET @OLD_UNIQUE_CHECKS=@@UNIQUE_CHECKS, UNIQUE_CHECKS=0 */;
/*!40014 SET @OLD_FOREIGN_KEY_CHECKS=@@FOREIGN_KEY_CHECKS, FOREIGN_KEY_CHECKS=0 */;
/*!40101 SET @OLD_SQL_MODE=@@SQL_MODE, SQL_MODE='NO_AUTO_VALUE_ON_ZERO' */;
/*!40111 SET @OLD_SQL_NOTES=@@SQL_NOTES, SQL_NOTES=0 */;

--
-- Table structure for table `alerte`
--

DROP TABLE IF EXISTS `alerte`;
/*!40101 SET @saved_cs_client     = @@character_set_client */;
/*!50503 SET character_set_client = utf8mb4 */;
CREATE TABLE `alerte` (
  `id_alerte` int(11) NOT NULL AUTO_INCREMENT,
  `type_alerte` varchar(100) NOT NULL,
  `date_heure` datetime NOT NULL,
  `description` text DEFAULT NULL,
  `id_session` int(11) NOT NULL,
  `id_eleve` int(11) DEFAULT NULL,
  `id_objet` int(11) DEFAULT NULL,
  `chemin_image` varchar(255) DEFAULT NULL,
  PRIMARY KEY (`id_alerte`),
  KEY `id_session` (`id_session`),
  KEY `id_eleve` (`id_eleve`),
  KEY `id_objet` (`id_objet`),
  CONSTRAINT `alerte_ibfk_1` FOREIGN KEY (`id_session`) REFERENCES `session_surveillance` (`id_session`) ON DELETE CASCADE,
  CONSTRAINT `alerte_ibfk_2` FOREIGN KEY (`id_eleve`) REFERENCES `eleve` (`id_eleve`) ON DELETE SET NULL,
  CONSTRAINT `alerte_ibfk_3` FOREIGN KEY (`id_objet`) REFERENCES `objet_interdit` (`id_objet`) ON DELETE SET NULL
) ENGINE=InnoDB AUTO_INCREMENT=64 DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci;
/*!40101 SET character_set_client = @saved_cs_client */;

--
-- Dumping data for table `alerte`
--

LOCK TABLES `alerte` WRITE;
/*!40000 ALTER TABLE `alerte` DISABLE KEYS */;
/*!40000 ALTER TABLE `alerte` ENABLE KEYS */;
UNLOCK TABLES;

--
-- Table structure for table `eleve`
--

DROP TABLE IF EXISTS `eleve`;
/*!40101 SET @saved_cs_client     = @@character_set_client */;
/*!50503 SET character_set_client = utf8mb4 */;
CREATE TABLE `eleve` (
  `id_eleve` int(11) NOT NULL AUTO_INCREMENT,
  `nom` varchar(50) NOT NULL,
  `prenom` varchar(50) NOT NULL,
  `cne` varchar(20) NOT NULL,
  `filiere` varchar(100) DEFAULT NULL,
  `section` varchar(50) DEFAULT NULL,
  `chemin_image_reference` varchar(255) DEFAULT NULL,
  `encodage_visage` longtext CHARACTER SET utf8mb4 COLLATE utf8mb4_bin DEFAULT NULL CHECK (json_valid(`encodage_visage`)),
  PRIMARY KEY (`id_eleve`),
  UNIQUE KEY `cne` (`cne`)
) ENGINE=InnoDB AUTO_INCREMENT=6 DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci;
/*!40101 SET character_set_client = @saved_cs_client */;

--
-- Dumping data for table `eleve`
--


--
-- Table structure for table `objet_interdit`
--

DROP TABLE IF EXISTS `objet_interdit`;
/*!40101 SET @saved_cs_client     = @@character_set_client */;
/*!50503 SET character_set_client = utf8mb4 */;
CREATE TABLE `objet_interdit` (
  `id_objet` int(11) NOT NULL AUTO_INCREMENT,
  `nom_objet` varchar(100) NOT NULL,
  PRIMARY KEY (`id_objet`)
) ENGINE=InnoDB AUTO_INCREMENT=4 DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci;
/*!40101 SET character_set_client = @saved_cs_client */;

--
-- Dumping data for table `objet_interdit`
--

LOCK TABLES `objet_interdit` WRITE;
/*!40000 ALTER TABLE `objet_interdit` DISABLE KEYS */;
INSERT INTO `objet_interdit` VALUES (1,'Smartphone'),(2,'Ecouteurs'),(3,'Calculatrice');
/*!40000 ALTER TABLE `objet_interdit` ENABLE KEYS */;
UNLOCK TABLES;

--
-- Table structure for table `session_surveillance`
--

DROP TABLE IF EXISTS `session_surveillance`;
/*!40101 SET @saved_cs_client     = @@character_set_client */;
/*!50503 SET character_set_client = utf8mb4 */;
CREATE TABLE `session_surveillance` (
  `id_session` int(11) NOT NULL AUTO_INCREMENT,
  `module` varchar(100) NOT NULL,
  `date_heure_debut` datetime NOT NULL,
  `date_heure_fin` datetime DEFAULT NULL,
  `liste_objets_interdits` longtext CHARACTER SET utf8mb4 COLLATE utf8mb4_bin DEFAULT NULL CHECK (json_valid(`liste_objets_interdits`)),
  `statut` varchar(20) DEFAULT 'Planifiée',
  `id_user` int(11) NOT NULL,
  `filiere` varchar(100) DEFAULT NULL,
  `section` varchar(50) DEFAULT NULL,
  PRIMARY KEY (`id_session`),
  KEY `id_user` (`id_user`),
  CONSTRAINT `session_surveillance_ibfk_1` FOREIGN KEY (`id_user`) REFERENCES `utilisateur` (`id_user`) ON DELETE CASCADE
) ENGINE=InnoDB AUTO_INCREMENT=7 DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci;
/*!40101 SET character_set_client = @saved_cs_client */;

--
-- Dumping data for table `session_surveillance`
--


--
-- Table structure for table `utilisateur`
--

DROP TABLE IF EXISTS `utilisateur`;
/*!40101 SET @saved_cs_client     = @@character_set_client */;
/*!50503 SET character_set_client = utf8mb4 */;
CREATE TABLE `utilisateur` (
  `id_user` int(11) NOT NULL AUTO_INCREMENT,
  `nom` varchar(100) NOT NULL,
  `prenom` varchar(50) NOT NULL,
  `email` varchar(150) NOT NULL,
  `mot_de_passe` varchar(255) NOT NULL,
  `role` enum('Administrateur','Surveillant') NOT NULL DEFAULT 'Surveillant',
  PRIMARY KEY (`id_user`),
  UNIQUE KEY `email` (`email`)
) ENGINE=InnoDB AUTO_INCREMENT=5 DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci;
/*!40101 SET character_set_client = @saved_cs_client */;

--
-- Dumping data for table `utilisateur`
--



--
-- Dumping routines for database 'surveillance_examens'
--
/*!40103 SET TIME_ZONE=@OLD_TIME_ZONE */;

/*!40101 SET SQL_MODE=@OLD_SQL_MODE */;
/*!40014 SET FOREIGN_KEY_CHECKS=@OLD_FOREIGN_KEY_CHECKS */;
/*!40014 SET UNIQUE_CHECKS=@OLD_UNIQUE_CHECKS */;
/*!40101 SET CHARACTER_SET_CLIENT=@OLD_CHARACTER_SET_CLIENT */;
/*!40101 SET CHARACTER_SET_RESULTS=@OLD_CHARACTER_SET_RESULTS */;
/*!40101 SET COLLATION_CONNECTION=@OLD_COLLATION_CONNECTION */;
/*!40111 SET SQL_NOTES=@OLD_SQL_NOTES */;

-- Dump completed on 2026-05-28 19:00:02
