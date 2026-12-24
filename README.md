# VisionErase AI Studio

**Conception d’un système intelligent de suppression interactive d’objets dans les vidéos avec reconstruction du fond temporellement cohérente.**

Un MP4, un clic positif, puis un masque que l’on peut revoir image par image. Le studio associe SAM 2.1 Small au suivi bidirectionnel, ProPainter à la reconstruction et un petit réseau entraîné sur DAVIS au raffinement optionnel. L’interface, le stockage et les calculs restent sur la machine. Une connexion Internet sert à installer les logiciels et les poids.

## Livrables de soutenance

**Rafik Mohamed Khalil et Ilias Farah** · 5IASDR G4

- [Rapport_projet_Rafik Mohamed Khalil et Ilias Farah_5IASDR G4.pdf](output/pdf/Rapport_projet_Rafik%20Mohamed%20Khalil%20et%20Ilias%20Farah_5IASDR%20G4.pdf)
- [Presentation_projet_Rafik Mohamed Khalil et Ilias Farah_5IASDR G4.pptx](output/soutenance/Version_Integrale/Presentation_projet_Rafik%20Mohamed%20Khalil%20et%20Ilias%20Farah_5IASDR%20G4.pptx)
- [Présentation HTML interactive](output/soutenance/Version_Integrale/VisionErase_3D_Integrale.html)

Chaque présentation contient 33 diapositives, dont 8 transitions qui introduisent les parties du plan.

## Architecture du système

![Architecture de VisionErase AI Studio reliant le navigateur, FastAPI, le stockage local, les modèles et l’export vidéo](docs/architecture.svg)

FastAPI enregistre la vidéo et les corrections de l’utilisateur dans une session locale. SAM 2.1 suit l’objet à partir des clics. Le traitement du masque délimite ensuite la zone à reconstruire. Selon la scène, le studio utilise ProPainter, les images voisines alignées ou un fond de référence. PyAV et FFmpeg assurent l’export et le contrôle de la chronologie.

[Consulter l’architecture détaillée](docs/architecture.md)

## Démarrer sous Windows 11

Prévoir Python **3.12 x64**, PowerShell, le pilote NVIDIA de la RTX, FFmpeg et FFprobe accessibles dans le PATH. Le studio utilise libx264. La version FFmpeg exécutée pendant les essais est 7.1.5. Le précontrôle teste aussi la présence de l’encodeur. Pour installer FFmpeg si nécessaire, utiliser `winget install --id Gyan.FFmpeg -e` puis rouvrir le terminal. Décompresser entièrement le ZIP dans un répertoire de travail, par exemple `D:\projects\VisionEraseAIStudio`.

```powershell
cd D:\projects\VisionEraseAIStudio
py -3.12 --version
nvidia-smi
ffmpeg -version
ffprobe -version

powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\Install.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\Test-Rapide.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\Lancer.ps1
```

Ouvrir **http://127.0.0.1:7860**. Pour utiliser un autre port, ajouter `-Port 7861` au lancement. Ces commandes fonctionnent sans activation de l’environnement virtuel. Le réglage d’exécution PowerShell s’applique uniquement au processus lancé.

L’installation crée `.venv`, installe les roues officielles `torch 2.8.0+cu128` et `torchvision 0.23.0+cu128`, applique la résolution Windows de `configs/windows-py312.lock`, exécute `pip check`, teste les noyaux et installe les dépôts et poids figés. Les sources extraites restent dans `assets/`. Les révisions et empreintes SHA-256 sont dans `configs/models.json`. Seuls les modules Python nécessaires des dépôts sont importés. Le projet utilise les opérateurs TorchVision de la roue binaire et désactive le post-traitement CUDA optionnel de SAM.

### Recette matérielle

| Commande depuis la racine | Résultat attendu |
|---|---|
| `powershell -ExecutionPolicy Bypass -File .\scripts\Verify.ps1` | Identité GPU, mémoire libre/totale, CUDA 12.8, attention SDPA math, convolution déformable FP16 et quatre poids vérifiés |
| `powershell -ExecutionPolicy Bypass -File .\scripts\Install-Models.ps1` | Installation ou vérification des deux dépôts et des checkpoints, reprise en relançant le script |
| `powershell -ExecutionPolicy Bypass -File .\scripts\Test-Rapide.ps1` | Tests unitaires et médias, parcours HTTP complet, correction, export et annulation. Résultats dans `outputs/recette` |
| `powershell -ExecutionPolicy Bypass -File .\scripts\Test-Rapide.ps1 -Etendu` | Ajoute un test haute qualité de 17 images à 640 × 360, passant plusieurs frontières de fenêtres. Lire `outputs/qualification/verification.json` |

**État de validation.** Les poids publiés ont été exécutés ensemble sur Linux x86-64, en Python 3.12, avec PyTorch 2.8.0 et TorchVision 0.23.0 CPU. Les résultats fournis proviennent des exécutions. Les roues Windows CPython 3.12 cu128 existent dans l’index officiel. L’exécution Windows avec le pilote du portable, les noyaux CUDA et le pic réel de VRAM reste à confirmer par les deux recettes. Voir `docs/validation.md`.

## Faire une première suppression

1. Cliquer sur **Ouvrir la démo** ou **Importer un MP4**. L’original reste intact. La session survit au rechargement de l’onglet.
2. Choisir une image nette sur la timeline. Cliquer sur le centre du sujet avec **Objet**, puis **Calculer le masque**. Le contour vert représente la prédiction. Pour une personne, vérifier particulièrement les jambes et les bras. Si le clic a sélectionné un détail, choisir **Objet entier · plus large** et recalculer sur le même clic. **Détail · plus petit** propose l’autre extrémité des contours SAM compatibles avec les points.
3. Si le sol est inclus, cliquer sur **Fond** puis sur le sol et recalculer. Pour une petite zone manquante, peindre avec **Pinceau +**. Pour ajouter un sac isolé, cocher **Ajouter au masque existant**, cliquer sur le sac et calculer de nouveau. Cette union suit une seule cible logique. Si le sac se sépare de la personne, ajouter une nouvelle image clé au moment de la séparation.
4. Cliquer sur **Propager le suivi**. Examiner le début, le milieu, la fin et les indices signalés. Une brusque variation d’aire ou un masque vide déclenche un signalement. Une erreur d’identité de taille constante peut passer inaperçue.
5. Sur une image incorrecte, utiliser le pinceau, recalculer le masque et relancer le suivi. Pour une disparition complète, confirmer **Objet occulté** puis ajouter aussi une image clé à sa réapparition.
6. Choisir la méthode de masque. **Prévisualiser les masques** permet d’inspecter l’effet de la dilatation avant le calcul neuronal. Le sélecteur sous les vidéos bascule entre le suivi brut et le dernier masque traité. Pour revenir sur une correction, reprendre l’étape 3.
7. Cliquer sur **Valider le suivi**, choisir le moteur, le profil et la résolution, puis **Reconstruire la vidéo**. Le compteur indique l’étape et les images terminées. Un calcul neuronal de fenêtre peut durer plusieurs secondes avant la mise à jour suivante.
8. Lire les deux vidéos, puis **Télécharger le MP4**. L’export apparaît après décodage de contrôle des images, vérification temporelle et comparaison des flux audio. Le second lecteur démarre en sourdine pour éviter l’écho.

## Profils d’inférence

| Paramètre | Rapide | Haute qualité | Haute qualité · contexte étendu |
|---|---:|---:|---:|
| Grand côté de l’inpainting | 432 px | 864 px | 864 px |
| Images livrées par bloc | 6 | 8 | 8 |
| Contexte supplémentaire par côté | 2 | 4 | 8 |
| Taille maximale de la fenêtre d’inpainting | 10 | 16 | 24 |
| Itérations RAFT | 8 | 16 | 16 |
| Recherche classique maximale par côté | 2 | 4 | 4 |

La synthèse du Transformer traite au plus huit images à la fois : pour les fenêtres longues, un cœur de quatre images a jusqu’à deux voisines et deux références distantes. Le flux conserve le contexte de toute la fenêtre. Le budget interne est également limité à 432 × 288 ou 864 × 480 pixels selon le profil, avant ajustement au multiple de huit.

La propagation SAM traite au plus **8 images** par état et ancre la fenêtre suivante avec le dernier masque. Les images et la mémoire du suivi sont déportées sur CPU. Les deux modèles lourds s’exécutent dans des processus distincts. RAFT estime chaque paire en FP32. Sur CUDA, la complétion de flux et ProPainter utilisent FP16. SAM utilise BF16 lorsque disponible et le backend mathématique SDPA de PyTorch sur GPU. Les images de travail plafonnent à 960 px sur le grand côté. La résolution native à l’export conserve les pixels sources hors masque avant compression H.264. Le contenu généré reste limité par la résolution d’inpainting.

Le moteur **Voisins alignés** utilise des points de fond, Lucas–Kanade, RANSAC et un remplissage Telea des trous résiduels. Il permet une comparaison CPU rapide. Pour un décor jamais révélé ou des étagères fines, inspecter la reconstruction aux frontières des masques et des fenêtres.

Le budget d’allocation PyTorch est limité à 8 Gio, avec une marge initiale de 2 Gio sur la mémoire libre. Le pilote, le bureau Windows et les allocations externes peuvent modifier la mémoire disponible. Une erreur arrête le worker. Le studio garde le dernier export complet. Un essai en mode rapide après fermeture d’un autre programme GPU est possible. Les augmentations de résolution se règlent uniquement dans `configs/studio.json` et doivent être remesurées.

## Entraîner et évaluer

Racine DAVIS attendue : `JPEGImages/480p`, `Annotations/480p`, `ImageSets/2017`. Si DAVIS existe déjà, passer directement son chemin à `--davis`.

```powershell
$pythonStudio = ".\.venv\Scripts\python.exe"
& $pythonStudio -m scripts.download_davis
& $pythonStudio -m training.train --davis .\data\DAVIS --out .\outputs\training --epochs 25 --per-sequence 16 --batch 4 --width 320
& $pythonStudio -m evaluation.davis_tracking --davis .\data\DAVIS --split val --frames 12 --sequences 5 --refiner .\outputs\training\best.pt --out .\outputs\suivi-val

# Préparer une fois les poids de mesure perceptuelle avant un benchmark hors ligne.
& $pythonStudio -m scripts.install_models --lpips
& $pythonStudio -m evaluation.benchmark --davis .\data\DAVIS --split val --engine propainter --frames 12 --lpips --out .\outputs\ablation-val

# Après avoir figé le protocole, utiliser le test réservé.
& $pythonStudio -m evaluation.benchmark --davis .\data\DAVIS --split test --engine propainter --frames 12 --lpips --out .\outputs\ablation-test
```

Le point de contrôle inclus dans `examples/refinement/best.pt` est un réseau de 14 989 paramètres entraîné ici. Cocher **Appliquer le raffineur DAVIS** pour l’essayer. Un nouveau `outputs/training/best.pt` devient prioritaire. Les images clés validées manuellement sont préservées lors de ce raffinement. L’évaluation du modèle utilise les mêmes entrées dégradées avant et après raffinement. Les métriques de reconstruction requièrent des fonds connus. Les vidéos personnelles passent par une évaluation visuelle et des mesures de performance.

### Fine-tuning expérimental de ProPainter sur DAVIS

Application au repos, le script ci-dessous entraîne les 260 035 paramètres du décodeur de ProPainter à partir des poids officiels. RAFT, la complétion de flot, l’encodeur et le Transformer restent gelés. Il superpose des objets texturés en mouvement aux images DAVIS pour disposer d’un fond de référence connu. Les séquences d’entraînement, de validation et de test interne utilisent les mêmes partitions que le raffineur.

```powershell
.\.venv\Scripts\python.exe -m training.finetune_propainter --davis .\data\DAVIS --out .\outputs\propainter_finetune --epochs 2 --frames 6 --width 432 --height 240
```

Le fichier `best_decoder.pt` est sélectionné sur la validation et `summary.json` compare les poids officiels et ajustés sur les séquences de test. L’interface propose **ProPainter · fine-tuning DAVIS (expérimental)** pour essayer ce checkpoint. Le moteur **ProPainter · neuronal** permet de reproduire le modèle officiel. Comparer les deux moteurs avec les mêmes masques, le même profil et la même résolution. Conserver les exports de chaque essai avant le rendu suivant.

Le profil **Haute qualité · contexte étendu** traite des fenêtres allant jusqu’à 24 images, avec un grand côté maximal de 864 px et un budget de 414 720 pixels. Sur la séquence `helicopter` (49 images, 854 × 480), l’essai combinant ce profil, le décodeur ajusté, une dilatation fixe de 8 px et le raffineur décoché a réduit les traces du gilet fluorescent, avec une consommation PyTorch réservée maximale de 3,95 Gio. Une partie de l’ombre restait visible. L’amélioration de ce réglage est à vérifier sur d’autres scènes.

Les exemples chiffrés, images, vidéos, journaux de test, CSV, courbes et poids sont dans `examples/`. Les expériences et les mesures de temps sont décrites dans `docs/science.md`. Utiliser la même résolution, les mêmes séquences, les mêmes masques, le même matériel et le même moteur pour comparer les trois variantes.

### Prétraitement d'image avant SAM 2.1

Le module `processing/preprocessing.py` fournit quatre filtres OpenCV (gaussien, médian, bilatéral et CLAHE sur la luminance). Le benchmark conserve les dimensions, les annotations, l'instance cible et le clic initial. Il compare chaque filtre à SAM seul, sur la même entrée JPEG. Cinq conditions sont étudiées sur chaque séquence, de l'image originale au bruit gaussien, au bruit sel et poivre, à la faible lumière et au flou de mouvement synthétiques.

Depuis PowerShell, dans la racine du projet et avec l'application au repos, lancer la validation sur les 12 séquences internes. Après examen et fixation des paramètres, lancer l'évaluation sur les 30 séquences de test interne.

```powershell
& .\.venv\Scripts\python.exe -m evaluation.preprocessing_benchmark --davis .\data\DAVIS --split val --frames 6 --out .\outputs\pretraitement-validation
& .\.venv\Scripts\python.exe -m evaluation.preprocessing_benchmark --davis .\data\DAVIS --split test --frames 6 --out .\outputs\pretraitement-test
```

Pour un contrôle rapide, ajouter `--sequences 1 --frames 3` (remplacer la valeur de `--frames`). Choisir un nouveau dossier de sortie pour chaque exécution. `--conditions` et `--methods` acceptent des listes de conditions et de filtres, avec `none` toujours inclus comme référence. Les partitions historiques utilisent la graine 68.

Les résultats comprennent `comparaison.csv` (IoU, Dice, précision, rappel, IoU de suivi, erreur temporelle du masque, coût du filtre et différence appariée d'IoU), `par_sequence.csv`, `par_image.csv`, les graphiques PNG et les images d'exemple avec leurs masques. L'erreur temporelle mesure la variation de l'erreur des masques après alignement par flot optique sur les images originales, dans la région commune de référence. Le protocole et l'état d'avancement sont consignés dans `protocole.json`. Les mesures concernent la segmentation et le suivi. L'étude de leur effet sur la reconstruction pourra ensuite exploiter les masques obtenus.

Dans le plan de travail du studio, choisir **Prétraitement avant SAM 2.1**. La case **Afficher l’image filtrée** permet de consulter l'aperçu. Après un changement de filtre, recalculer le masque avec un clic positif, puis propager et valider le suivi. Le réglage est enregistré dans la session au moment du calcul réussi. Les images clés déjà corrigées restent disponibles. SAM traite les images filtrées lorsqu'un filtre est choisi. Le fichier source, le traitement adaptatif des masques et la reconstruction exploitent les images d'origine. Le choix par défaut est **Aucun**.

## Organisation

| Répertoire | Responsabilité |
|---|---|
| `app/` | Interface locale HTML, CSS et JavaScript, gestes sur canevas, lecture et édition |
| `backend/` | API, session persistante, supervision, annulation, transaction de publication |
| `models/` | Adaptateurs SAM 2.1 et ProPainter, gestion de l’appareil |
| `processing/` | Décodage, géométrie, masques, reconstruction, multiplexage et contrôle |
| `training/` et `evaluation/` | Raffineur DAVIS, partitions, ablations appariées, métriques et figures |
| `configs/`, `scripts/` et `tests/` | Versions figées, installation et tests de recette |
| `data/`, `outputs/`, `examples/` | Données locales, travaux du studio, exemples livrés |
| `docs/` | Choix techniques sourcés, schémas, protocole, résultats et guide de soutenance |

## Dépannage ciblé

| Symptôme | Contrôle et action |
|---|---|
| Python 3.13 se lance | `py -0p` puis `py -3.12 --version`. Utiliser le script depuis la racine extraite. |
| Torch CPU ou architecture incompatible | Lire `outputs/environment.json`, vérifier `nvidia-smi`, le pilote et la roue cu128. Le précontrôle exécute une vraie convolution déformable. |
| Téléchargement interrompu | Relancer `Install-Models.ps1`. Un fichier temporaire doit passer le SHA-256 avant publication. |
| Aperçu noir ou codec source incompatible | Le navigateur tente l’original, puis le proxy H.264/AAC. Ouvrir le studio via son URL, laisser finir l’import. |
| Masque trop large ou incomplet | Ajouter un clic de fond, une zone de pinceau ou une nouvelle image clé. Comparer masque brut et rayon de dilatation. |
| Bibliothèque floue / texte inventé | Rechercher un passage où les livres réapparaissent, comparer les profils et la largeur du masque. Le texte caché sur toute la vidéo n’est pas observable. |
| Disque plein | Les frames PNG natives sont conservées pour l’export. Prévoir de l’espace local. Après avoir téléchargé le résultat et arrêté le serveur, archiver ou retirer le dossier de la session terminée dans `outputs/<identifiant>`. |
| Échec en cours de calcul | Consulter `outputs/<identifiant>/last_worker.log`. Les révisions réussies gardent `worker.log`, `commit.json` et les métriques. |
| Objet qui disparaît / coupe franche | Placer une image clé avant et après l’occultation ou la coupe. Vérifier les deux côtés de la frontière de propagation. |

Le périmètre testé concerne des MP4 SDR à pixels carrés avec rotation orthogonale. Les vidéos HDR et anamorphiques demandent une conversion SDR préalable. Le H.264 YUV420 est utilisé pour des dimensions paires, YUV444 pour des dimensions impaires avec une compatibilité lecteur plus variable. La réinsertion couvre toutes les pistes audio. Les sous-titres, chapitres, le HDR et les métadonnées caméra ne font pas partie des sorties. Le stockage de travail limite l’entrée à 2 Gio, 18 000 images et 8 847 360 pixels par image par défaut.

## Exemples et documents à ouvrir

- `docs/Dossier_de_soutenance.pdf` présente la démarche en six pages. `docs/dossier.html` est sa version imprimable et modifiable.
- `examples/qualification/original.mp4` et `resultat.mp4` montrent la scène de bibliothèque générée. Le test compare également le contour sélectionné et la reconstruction à des références connues.
- `examples/cygne/comparaison.mp4` et `comparaison.jpg` présentent une suppression sur huit vraies images de DAVIS. La référence de segmentation est disponible. L’arrière-plan sous le cygne est inconnu. Sur l’exemple, la disparition du cou est visible et une trace persiste sur l’eau au niveau du corps et du reflet.
- `examples/ablation/comparaison.csv` rassemble les trois méthodes sur les mêmes scènes. `par_image.csv`, `par_sequence.csv`, `performances.csv` et les MP4 permettent de retrouver le détail.
- `examples/refinement/courbes.png`, `paired_test.csv`, `paired_uncertainty.json` et `best.pt` documentent l’entraînement. `examples/suivi/suivi.csv` compare séparément le raffineur sur les masques réellement produits par SAM.
- `docs/demonstration.md` fournit le déroulé de l’oral et des réponses aux questions du jury. `docs/validation.md` recense les essais exécutés et la qualification restante sur GPU.

Pour répéter précisément le petit entraînement livré, utiliser `--epochs 7 --per-sequence 4 --width 192 --batch 4 --seed 68`. Pour recréer l’ablation publiée, utiliser `--split test --engine propainter --mode fast --frames 6 --lpips`. Pour recréer l’exemple réel, exécuter la commande suivante, application arrêtée :

```powershell
.\.venv\Scripts\python.exe -m evaluation.demo_naturelle --davis .\data\DAVIS --out .\outputs\exemple-cygne
```

Le test automatisé du navigateur est facultatif et ajoute Playwright à l’environnement de test. Depuis la racine :

```powershell
.\.venv\Scripts\python.exe -m pip install playwright==1.62.0
.\.venv\Scripts\python.exe -m playwright install chromium
.\.venv\Scripts\python.exe -m tests.browser_e2e
```

Ce test démarre sa propre API locale sur le port 8756 dans un répertoire temporaire. Le fichier de résultat inclut la version de Chromium, l’état des deux lecteurs et les erreurs JavaScript relevées.
