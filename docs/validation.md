# Validation progressive et limites de reproduction

## Environnement exécuté

Linux x86-64, CPython 3.12.14, PyTorch 2.8.0+cpu, TorchVision 0.23.0+cpu, FFmpeg 7.1.5. Les quatre checkpoints et les fichiers Python/YAML sélectionnés des deux dépôts ont été vérifiés à partir de leurs empreintes. Une seconde installation dans un environnement Python propre a résolu les versions figées et passé le contrôle de compatibilité des dépendances. Les scripts PowerShell ont aussi été analysés avec le parseur PowerShell 7.5.2 sous Linux. Le script PowerShell d’installation Windows et CUDA sur le matériel du destinataire restent à exécuter. La compilation de bytecode et une résolution de dépendances interplateforme ne testent pas le pilote Windows.

## Recettes effectivement exécutées

| Étape | Vérification | Trace |
|---|---|---|
| Import | MP4 en ordre de présentation, fréquence variable, début décalé, rotation 90°, deux pistes audio et source silencieuse | examples/pipeline/tests.txt |
| Segmentation | Checkpoint SAM 2.1 Small, clic positif/négatif, alternatives de contour, correction et invalidation du suivi ancien | examples/pipeline/verification.json |
| Suivi | Référence intermédiaire, parcours dans les deux sens, ajout d’une deuxième image clé, propagation depuis la correction | examples/qualification/verification.json |
| Reconstruction | Vrais poids RAFT, complétion du flux et générateur. Applications des trois stratégies sur des scènes appariées | examples/ablation/par_image.csv |
| Export | Décodage des 6 et 17 images des deux recettes. PTS contrôlés et données compressées des pistes audio identiques à l’original | verification.json de chaque recette |
| Annulation | Lancement puis interruption d’un nouveau rendu. Le dernier fichier MP4 vérifié demeure disponible | cancellation_preserved_export |
| Navigateur | Chromium 158.0.8127.88, import réel par champ fichier, clic canevas, suivi, prévisualisation, validation, profil qualité, lecture des deux vidéos | examples/pipeline/navigateur.json |
| Objet réel | Cygne DAVIS sur huit images de source, un clic initial oracle, IoU de suivi moyenne 0,933, lecture comparative | examples/cygne/comparaison.mp4 |
| Apprentissage | Réseau entraîné, meilleur checkpoint sauvegardé et rechargé, mesures appariées et courbes | examples/refinement/ |
| Tests automatisés | Onze tests unitaires et média exécutés avec succès. La recette HTTP et celle du navigateur sont exécutées séparément | tests/ et scripts/smoke.py |

## Mesures CPU des deux parcours

| Mesure | Rapide, 192 × 128 | Haute qualité, 640 × 360 |
|---|---:|---:|
| Images / durée du MP4 | 6 / 0,750 s | 17 / 2,125 s |
| Import et proxy | 0,24 s | 0,80 s |
| Dernière propagation après correction | 26,94 s | 75,21 s |
| Reconstruction, chargement du moteur inclus | 9,91 s | 350,74 s |
| FPS de reconstruction | 0,606 | 0,048 |
| Export et vérification | 0,41 s | 1,03 s |
| Pic RSS du worker de rendu et de ses enfants | 848 Mio | 3078 Mio |
| IoU de la sélection ambiguë initiale | 0,097 | 0,011 |
| IoU du contour revu, même clic | 0,982 | 0,988 |
| PSNR dans la vraie silhouette, source occultée | 9,29 dB | 9,67 dB |
| PSNR dans la vraie silhouette, MP4 reconstruit décodé | 22,44 dB | 21,87 dB |

Ces mesures décrivent des exécutions CPU de tailles différentes. Le modèle, le système d'exploitation, les sessions concurrentes et les caches influencent le temps. Elles ne mesurent ni un facteur d’accélération GPU ni un avantage intrinsèque d’un profil. Le RSS échantillonné peut manquer un pic bref. Le pic de VRAM reste vide sur CPU.

## Défauts observés et corrections

- Un MP4 lisible et complet pouvait encore contenir presque tout l’objet rouge. Le clic au centre désignait un reflet. Les alternatives du décodeur image permettent de choisir le contour entier et la recette vérifie désormais l’IoU de l’ancre et un gain minimum de 1 dB de PSNR régional sur cette scène artificielle.
- Un essai CPU avec plusieurs traitements expérimentaux a été interrompu par le système. Le suivi est limité à huit images, le CPU utilise sa sélection de noyaux PyTorch et le GPU conserve le chemin SDPA math. Lors de la qualification haute définition du profil interne, la synthèse sur toute une fenêtre a également été interrompue. L’adaptateur borne désormais l’attention à huit images au plus par appel tout en gardant le contexte pour les flux. Le rendu haute qualité a repris à partir du suivi validé sur la même session, puis a passé les contrôles d’export et d’annulation.
- Certaines pistes AAC décalées ont un dernier paquet nominal plus long que la durée présentée. L’export restaure cette durée lors du remultiplexage et contrôle les données audio. Les listes d’édition MP4 peuvent aussi écarter des échantillons vidéo encodés. Le décompte tient compte des paquets marqués écartés. Une fin de piste ambiguë produit une erreur explicite.
- Sur le petit test des vrais masques SAM, le raffineur entraîné n’a apporté aucun gain mesuré. Le rendu final laisse l’utilisateur décider de son activation.

## Qualification restante sous Windows

Lancer les deux recettes décrites dans le README. Relever le modèle exact du GPU, la version du pilote via nvidia-smi, la version de Torch, le pic de mémoire réservée et le temps de reconstruction. Garder les JSON dans le dossier du projet et consigner la longueur, la résolution et le profil de chaque vidéo présentée. La consommation mesurée par nvidia-smi couvre également le bureau et les autres applications. Les mesures PyTorch concernent l’allocateur du worker.

L’évaluation livrée porte sur des clips courts. Elle ne garantit pas la récupération après de longues occultations, l’identité sur un changement de plan, ni la fidélité du décor jamais visible. Un protocole de suite pertinent réserverait davantage de séquences, rallongerait les plans, comparerait des temps de clic humain identiques et isolerait les contributions du rayon et du lissage.

Le moteur alternatif « Voisins alignés » a également passé le parcours HTTP complet sur six images, y compris correction, contrôle audio et annulation. Le PSNR régional du MP4 de démonstration atteint 27.00 dB. Les mesures figurent dans `examples/reference_classique/verification.json`. Une copie du code source extraite d’une archive dans un autre répertoire, avec les modèles installés séparément, a passé à nouveau les onze tests et la recette neuronale courte.
