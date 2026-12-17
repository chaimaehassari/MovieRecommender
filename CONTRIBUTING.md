# CONTRIBUTING.md

## 1. Présentation du projet

- **Projet :** MovieRecommender
- **Équipe :** E9
- **Module :** Outils DevOps
- **Formation :** Master Big Data et Cloud Computing
- **Version précédente :** v1.0.1
- **Version cible :** v2.0.0
- **Version corrective :** v2.0.1
- **Namespace Kubernetes :** `e9-movierecommender`

## 2. Équipe et responsabilités

### Partie 2 — Git et GitFlow

| Membre | Fonctionnalité | Rôle |
|---|---|---|
| Chaimae Hassari | recommend | Release Manager |
| HNAINE Hiba | similarity | Documentaliste |
| TOUKIL Safaa | user-item-matrix | Développeuse |
| SOUIDA Fahd | evaluation | Intégrateur |
| EL GAZZOUZI Ayoub | ratings-ingest | Développeur |

### Partie 3 — Docker et Kubernetes

| Membre | Rôle |
|---|---|
| Chaimae Hassari | Release Manager (RM) |
| HNAINE Hiba | Documentaliste |
| TOUKIL Safaa | Intégratrice |
| SOUIDA Fahd | Responsable plateforme (Ops) |
| EL GAZZOUZI Ayoub | Développeur |

Tous les membres participent au développement, aux revues de code et à l'exploitation Kubernetes.

## 3. Responsabilités des rôles

### Release Manager — Chaimae Hassari

- Créer et gérer le milestone `v2.0.0`.
- Créer les labels `docker` et `k8s`.
- Coordonner la répartition des chantiers.
- Maintenir le fichier `CONTRIBUTING.md`.
- Gérer les branches `release/*` et `hotfix/*`.
- Créer les tags Git et les releases GitHub.
- Superviser la publication des images Docker de release sur GHCR.

### Intégratrice — TOUKIL Safaa

- Créer et assigner les issues GitHub.
- Suivre les Pull Requests et les dépendances entre les chantiers.
- Vérifier le fonctionnement de Docker Compose sur `develop` après chaque fusion.
- Coordonner l'intégration des différents composants.
- Coordonner l'anneau inter-équipes.

### Documentaliste — HNAINE Hiba

- Maintenir le fichier `README.md`.
- Mettre à jour le fichier `CHANGELOG.md`.
- Coordonner la rédaction de `docs/RUNBOOK.md`.
- Coordonner la rédaction de `docs/EXPLOITATION.md`.
- Collecter les preuves de réalisation.
- Préparer le rapport final.

### Responsable plateforme — SOUIDA Fahd

- Gérer le kubeconfig de l'équipe.
- Superviser la création du namespace Kubernetes.
- Créer le Secret Kubernetes.
- Vérifier l'état des ressources du cluster.
- Coordonner le déploiement Kubernetes.
- Attribuer les scénarios d'exploitation aux membres.

### Développeur — EL GAZZOUZI Ayoub

- Réaliser les chantiers techniques assignés.
- Tester les fonctionnalités développées.
- Participer aux Pull Requests et aux revues de code.
- Participer à la publication des images et à l'exploitation Kubernetes.

## 4. Répartition des chantiers — Partie 3

Chaque chantier correspond à une branche `feature/*`, une issue GitHub et une Pull Request.

| Chantier | Branche | Porteur | Relecteur | Dépendance |
|---|---|---|---|---|
| Chargement PostgreSQL | `feature/pg-load` | Ayoub | Chaimae | Aucune |
| API FastAPI | `feature/api` | Fahd | Ayoub | Aucune |
| Dockerfile API | `feature/docker-api` | Hiba | Safaa | api |
| Dockerfile Pipeline | `feature/docker-pipeline` | Ayoub | Chaimae | pg-load |
| Docker Compose | `feature/compose` | Safaa | Fahd | docker-api, docker-pipeline |
| Kubernetes PostgreSQL | `feature/k8s-db` | Chaimae | Hiba | Aucune |
| Kubernetes Application | `feature/k8s-app` | Chaimae | Hiba | k8s-db |
| Publication GHCR et Runbook | `feature/release-tooling` | Ayoub | Chaimae | docker-api, docker-pipeline |

Toutes les issues sont associées au milestone `v2.0.0`.

## 5. Ordre circulaire des revues

L'ordre circulaire proposé pour les revues des Pull Requests est le suivant :

```text
Chaimae → Hiba → Safaa → Fahd → Ayoub → Chaimae
```

| Auteur de la PR | Relecteur |
|---|---|
| Chaimae Hassari | HNAINE Hiba |
| HNAINE Hiba | TOUKIL Safaa |
| TOUKIL Safaa | SOUIDA Fahd |
| SOUIDA Fahd | EL GAZZOUZI Ayoub |
| EL GAZZOUZI Ayoub | Chaimae Hassari |

Cet ordre doit être confirmé conformément à celui de la Partie 2.

Chaque Pull Request doit être relue, approuvée et fusionnée par un autre membre de l'équipe.

## 6. Répartition des scénarios d'exploitation Kubernetes

| Scénario | Intitulé | Responsable |
|---|---|---|
| A | Répartition de charge (Load Balancing) | Hiba |
| B | Scaling | Safaa |
| C | Auto-réparation (Self-healing) | Fahd |
| D | Persistance des données | Ayoub |
| E | Rolling Update | Chaimae |
| F | Rollback | Chaimae |
| G | Image introuvable (ImagePullBackOff) | Fahd |
| H | Readiness Probe | Safaa |

Chaque membre doit exécuter personnellement au moins un scénario.

Pour chaque scénario, le fichier `docs/EXPLOITATION.md` doit contenir :

- Le nom de l'auteur.
- Les commandes exécutées.
- Un extrait des résultats obtenus.
- Une explication de 3 à 5 lignes en relation avec le cours.

## 7. Organisation des branches

- `main` : version stable du projet.
- `develop` : branche d'intégration.
- `feature/*` : développement des fonctionnalités.
- `release/*` : préparation d'une version.
- `hotfix/*` : correction urgente en production.

Les branches `feature/*` et `release/*` sont créées depuis `develop`.

Les branches `hotfix/*` sont créées depuis `main`.

## 8. Règles de contribution

1. Créer une branche de fonctionnalité depuis `develop`.
2. Utiliser des messages de commit conventionnels : `feat`, `fix`, `docs`, `test`, `refactor` ou `chore`.
3. Tester le code avant de proposer une Pull Request.
4. Ouvrir une Pull Request vers `develop` pour chaque branche `feature/*`.
5. Faire réviser chaque Pull Request par un autre membre.
6. Obtenir au moins une approbation avant la fusion.
7. Ne jamais fusionner sa propre Pull Request.
8. Ne jamais pousser directement sur `main` ou `develop`.
9. Associer chaque chantier à une issue GitHub.
10. Respecter l'ordre circulaire des revues.
11. Participer à au moins un chantier technique.
12. Exécuter personnellement au moins un scénario d'exploitation Kubernetes.

## 9. Règles de conteneurisation Docker

- Utiliser l'image de base `python:3.12-slim`.
- Exécuter les conteneurs applicatifs avec un utilisateur non root (UID 10001).
- Utiliser un fichier `.dockerignore`.
- Respecter l'ordre des instructions pour optimiser le cache Docker.
- Ne pas inclure de données en dehors de `data/sample/` dans les images.
- Maintenir une taille inférieure à 500 Mo pour l'image de l'API.
- Ne jamais utiliser le tag `latest`.
- Réserver le tag `dev` au développement local.
- Utiliser des tags SemVer pour les images publiées.
- Construire les images pour `linux/amd64` et `linux/arm64`.

## 10. Règles Kubernetes

- Utiliser le namespace `e9-movierecommender`.
- Ne jamais modifier les ressources des autres équipes.
- Ne pas définir le champ `namespace` dans les manifests, sauf dans `00-namespace.yaml`.
- Déployer l'API avec trois réplicas.
- Utiliser les probes de santé et de disponibilité conformément aux manifests applicatifs du TP.
- Définir les ressources CPU et mémoire des conteneurs applicatifs.
- Utiliser un PersistentVolumeClaim pour PostgreSQL.
- Exécuter le pipeline sous forme de Job Kubernetes.
- Créer les Secrets depuis la ligne de commande.

## 11. Sécurité et gestion des secrets

Il est strictement interdit de versionner dans Git :

- Les mots de passe.
- Les tokens GitHub.
- Les tokens GHCR.
- Les fichiers kubeconfig.
- Le fichier `.env`.
- Les Secrets Kubernetes contenant des identifiants.

Seul le fichier `.env.example`, contenant des valeurs factices, doit être versionné.

## 12. Gestion des versions

| Version | Description |
|---|---|
| `v1.0.1` | Version finale de la Partie 2 |
| `2.0.0-rc.1` | Première version candidate des images Docker |
| `2.0.0-rc.2` | Deuxième version candidate pour les tests Kubernetes |
| `v2.0.0` | Release stable de la Partie 3 |
| `v2.0.1` | Version corrective (hotfix) |

Les images Docker de release doivent être construites depuis les tags Git correspondants.

## 13. Documentation et livrables

- `README.md`
- `CONTRIBUTING.md`
- `CHANGELOG.md`
- `docs/RUNBOOK.md`
- `docs/EXPLOITATION.md`
- Preuves de réalisation et captures d'écran.
- `docs/rapport.pdf`