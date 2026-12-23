# Du clic au MP4 vérifié

## Décisions d’architecture

| Composant | Choix et justification |
|---|---|
| Interaction | Canevas HTML aux dimensions exactes de l’image de travail. Le navigateur convertit ses coordonnées CSS en pixels du canevas. Les points positifs et négatifs et les touches de pinceau persistent sur les images clés validées. |
| API | FastAPI sur 127.0.0.1. Le même identifiant de session relie import, images, masques et vidéos. Le navigateur ne transporte jamais la vidéo entre les étapes. |
| Concurrence | Un verrou interprocessus par répertoire de données et un seul worker de calcul à la fois. Les requêtes HTTP de lecture restent disponibles. Un travail trop long s’annule en arrêtant son arbre de processus. |
| Persistance | Une nouvelle tâche écrit dans un répertoire privé de révision. Le superviseur publie le résultat en remplaçant atomiquement l’état de la session. Une erreur ou une annulation conserve la révision publiée. |
| Mémoire | Images sources PNG sur disque, JPEG de travail à 960 px maximum, suivi par fenêtres, état SAM sur CPU, calcul de flux par paires. Les phases lourdes se terminent avec leur processus. |
| Export | PyAV encode le flux H.264 avec les horodatages source. FFmpeg remultiplexe toutes les pistes audio. Un contrôle décode les images et compare les paquets audio avant publication. |
| Mesure | Chronométrage par étape, FPS de reconstruction, RSS échantillonné de l’arbre worker et pics du gestionnaire CUDA. Les mesures GPU sont vides lorsque le traitement est sur CPU. |

![Architecture locale](architecture.svg)

## Pipeline et corrections

![Pipeline de traitement](pipeline.svg)

1. **Importer.** Identifier le conteneur, la piste vidéo principale, sa géométrie, les PTS, les durées et les pistes audio. Appliquer la rotation d’affichage pour que le pixel cliqué corresponde au sujet visible.
2. **Préparer.** Décoder en ordre de présentation, garder l’original et sauvegarder des images à taille native. Un proxy H.264/AAC permet la lecture si le codec de la source est indisponible dans le navigateur.
3. **Sélectionner.** Envoyer une image de référence et les prompts. Le prédicteur utilise le décodage d’un seul ID. L’union de composantes choisies forme un seul objet suivi.
4. **Segmenter.** En mode automatique, les logits au-dessus de zéro forment le masque. Les deux modes d’étendue sollicitent les trois propositions du décodeur image SAM et retiennent la plus large ou la plus petite parmi celles qui respectent tous les clics. Les traits de pinceau s’appliquent en dernier. Les pixels de fond explicitement protégés sur l’image clé sont retirés du masque après morphologie.
5. **Propager.** Chaque image appartient à l’intervalle de l’ancre la plus proche. À égale distance, l’ancre précédente est retenue. Propager vers le passé et vers le futur en inversant l’ordre de chargement si nécessaire. Le dernier masque amorce la fenêtre suivante.
6. **Inspecter.** Toute correction réussie invalide le suivi et le rendu dérivés. Le studio signale les masques vides et les rapports d’aire supérieurs à 1,8 ou inférieurs à 0,55. Un clic sur le numéro signalé ouvre cette image.
7. **Préparer le support d’effacement.** Raffinement supervisé facultatif sur les images propagées, érosion facultative, puis variante brute, fixe ou adaptative. Le bouton de prévisualisation applique le même calcul que la reconstruction.
8. **Reconstruire.** ProPainter exploite les deux directions du temps. Les fenêtres se recouvrent avec un contexte de part et d’autre. Seul le cœur est livré. Le moteur classique aligne les images voisines et comble les pixels sans donneur.
9. **Composer.** Reporter le calcul dans la zone du masque sur la grille de sortie. Les pixels extérieurs proviennent de la source à la résolution choisie. La quantification couleur et la compression H.264 peuvent ensuite changer légèrement des valeurs.
10. **Exporter.** Vérifier les PTS, le nombre d’images et la fin de piste. Comparer le nombre, les paramètres, la durée et l’empreinte des données compressées des pistes audio. L’audio peut conserver une durée différente de la piste vidéo si c’est le cas dans la source.

## Contrat des principales routes

| Route | Effet |
|---|---|
| POST /api/sessions | Import multipart sous la clé `video`, renvoie l’identifiant et la tâche |
| GET /api/sessions/{id} | État, progression, compteurs, métriques et erreurs utiles |
| GET /api/sessions/{id}/frame/{i} | Aperçu avec contours. `final=true` montre le dernier masque traité |
| POST /api/sessions/{id}/segment | Points `[x,y,label]`, pinceau `[x,y,label,rayon]`, index zéro, union et occultation |
| POST /api/sessions/{id}/track, /preview, /accept | Propager, inspecter les supports traités, puis valider |
| POST /api/sessions/{id}/render, /cancel | Reconstruire ou interrompre la tâche courante |
| GET /api/sessions/{id}/video/{kind} | `original`, `preview`, `result` ou `download` |

Le schéma OpenAPI complet est disponible à `http://127.0.0.1:7860/openapi.json` pendant l’exécution. Le dispositif conserve les sessions sur le disque local. Une nouvelle importation crée une session indépendante.
