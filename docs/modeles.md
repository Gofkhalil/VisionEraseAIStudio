# Choix des modèles et compatibilité

## Comparaison technique

Les résultats A100, L20 ou iPhone publiés par les auteurs ont des protocoles distincts. Le choix porte ici sur les clics, le suivi d’une identité, l’installation locale et une enveloppe de 12 Go.

| Candidat et source | Architecture et apport | Décision pour le portable |
|---|---|---|
| [SAM 2.1 Small, Meta](https://github.com/facebookresearch/sam2) | Encodeur hiérarchique Hiera, encodeur de prompts, décodeur de masque et attention à la mémoire temporelle. Small compte 46 M de paramètres, contre 38,9 M pour Tiny et 80,8 M pour Base Plus. | Retenu pour la segmentation et le suivi via la même API. Small offre un compromis documenté, avec une révision et un fichier de configuration précis. Les FPS A100 du dépôt ne prédisent pas ceux du portable. |
| [EdgeTAM, CVPR 2025](https://github.com/facebookresearch/EdgeTAM) | Variante efficace de SAM 2 pour le suivi interactif, avec compression de la mémoire par attention. Les auteurs publient une démonstration mobile et des résultats DAVIS. | Bonne piste si la portabilité mobile devient prioritaire. La vitesse annoncée sur iPhone ne permet pas de classer les deux modèles sur la RTX. Poids publics sous Apache 2.0. |
| [Cutie, CVPR 2024](https://github.com/hkchengrex/Cutie) | Lecture de mémoire guidée par des requêtes d’objet, mémoire permanente dans l’interface. Le suivi consomme un masque d’amorçage. | Bonne alternative pour comparer le maintien d’identité sur de longues occultations. L’assemblage retenu utilise déjà le même prédicteur pour le clic et la propagation. Dépôt sous MIT, composants tiers à vérifier séparément. |
| [SAM 3 / 3.1, Meta](https://github.com/facebookresearch/sam3) | Détecteur et tracker à encodeur partagé pour SAM 3. SAM 3.1 ajoute Object Multiplex pour partager la mémoire entre objets. Poids à accès conditionnel. | Le besoin principal est une seule cible explicitement pointée. La branche 3.1 requiert un code correspondant aux nouveaux poids. Sa qualification Windows/12 Go apporterait un risque d’intégration supplémentaire. |
| [ProPainter, ICCV 2023](https://github.com/sczhou/ProPainter) | RAFT bidirectionnel, complétion récurrente du flux, propagation des pixels et des caractéristiques, Transformer vidéo à attention sparse guidée par les masques. | Retenu. Les poids sont disponibles et l’amont publie ses ordres de grandeur mémoire. L’adaptateur contrôle le nombre d’images *avant* le chargement. Licence NTU S-Lab 1.0, usage non commercial. |
| [DiffuEraser](https://github.com/lixiaowen-xw/DiffuEraser) | Diffusion conditionnée, branche inspirée de BrushNet, mouvement temporel et prior ProPainter. Capacité de synthèse intéressante sur de grands trous. | Les auteurs indiquent 12 Go à 640 × 360 pour 250 images sur L20, et 20 Go à 960 × 540. Leur installation documentée utilise Python 3.9.19. Marge trop faible pour le profil local visé. |
| [SVOR](https://huggingface.co/HigherHu/SVOR) | Diffusion entraînée avec défauts de masque et segmentation auxiliaire pendant le débruitage. L’approche traite aussi ombres et traces. | Candidat de recherche récent. La fiche consultée ne fournit pas une qualification Windows/RTX 5070 Ti Laptop correspondant à notre enveloppe. Aucune vitesse locale supposée. |
| **Voisins alignés + Telea** | Alignement robuste sur le fond visible et prélèvement de pixels observés, puis remplissage spatial du résidu. | Référence intégrée sur CPU, sans checkpoint. Adaptée à une scène relativement plane ou fixe. Une parallaxe, un premier plan dominant ou un fond jamais visible peuvent produire un mauvais donneur. |

## Recette figée de SAM 2.1 Small

- Source `facebookresearch/sam2` au commit `2b90b9f5ceec907a1c18123530e92e794ad901a4`, daté du 16 décembre 2024. Le dépôt recommande WSL pour Windows. L’extension CUDA amont concerne notamment un post-traitement facultatif. L’adaptateur utilise `apply_postprocessing=False`.
- Checkpoint officiel `sam2.1_hiera_small.pt`, 184 416 285 octets, configuration `configs/sam2.1/sam2.1_hiera_s.yaml`. Téléchargement depuis la révision Meta `ee5bba1d82bb8749febdf90f45e84b687142ba03` sur Hugging Face. Empreinte complète dans le manifeste.
- En mémoire, les seuls poids représentent environ 176 Mio sur disque. Les pyramides d’images, attentions et mémoires temporelles s’ajoutent aux poids. Aucun pic GPU de ce profil sur le portable n’a été mesuré ici. Le budget d’allocateur est de 8 Gio au maximum. Le test sur la machine donne le pic réellement réservé.
- Points forts : prompts négatifs, ancrage sur plusieurs images et corrections après suivi. Limites : un clic peut désigner une sous-partie. Une ancre vide en frontière de fenêtre peut faire perdre l’identité. Reprendre sur une image où le sujet est visible.
- Test minimal : `python -m scripts.smoke --neural --out outputs/smoke` dans l’environnement du studio. Le test utilise clic positif, clic négatif, référence intermédiaire, propagation dans les deux sens et correction à une autre image.

Documentation et licence du code et des checkpoints : [dépôt officiel](https://github.com/facebookresearch/sam2), [modèle Meta](https://huggingface.co/facebook/sam2.1-hiera-small), [article](https://arxiv.org/abs/2408.00714).

## Recette figée de ProPainter

- Source `sczhou/ProPainter` au commit `326782529a63d997cab80ab21439b92ed422b3d3`, daté du 27 octobre 2026. Les principales pondérations datent de la release `v0.1.0`. La mise à jour récente de la démonstration ne modifie pas cette identité des poids.
- Trois fichiers d’inférence : `raft-things.pth` (21 108 000 octets), `recurrent_flow_completion.pth` (20 348 681) et `ProPainter.pth` (157 780 510). Le quatrième poids de la release utilisé pour VFID n’est pas requis.
- L’estimation amont FP16 pour 50 frames est d’environ 2 Go à 320 × 240, 6 Go à 640 × 480 et 7 Go à 720 × 480. À 1280 × 720, elle atteint 19 Go. Taille, durée, architecture et paramètres de l’adaptateur diffèrent. L’attention du générateur reçoit au plus huit images par appel. Les fenêtres courtes, le RAFT par paire et le plafond de l’allocateur rendent le dimensionnement défendable sans garantie d’absence d’OOM.
- L’adaptateur importe les classes officielles et appelle directement les trois réseaux. Les noyaux `torchvision.ops.deform_conv2d` sont vérifiés sur le périphérique cible. Il prend les masques binaires exacts de l’ablation. La dilatation interne du script de démonstration amont ne s’ajoute pas à la nôtre.
- Avantage : propagation explicite lorsque le fond est révélé par le mouvement. Limites : hallucination ou flou derrière une longue occlusion, compromis de contexte aux frontières, ombres à sélectionner explicitement et détails fins limités par la résolution de travail. Le moteur ne peut pas identifier un titre de livre resté caché sur toutes les images.
- Test minimal : la recette neuronale vérifie une vidéo complète avec le même moteur que l’interface. Le test étendu évalue le profil haute qualité sur 640 × 360.

Sources : [README et tableau mémoire](https://github.com/sczhou/ProPainter#-memory-efficient-inference), [poids officiels](https://github.com/sczhou/ProPainter/releases/tag/v0.1.0), [licence](https://github.com/sczhou/ProPainter/blob/main/LICENSE), [article](https://arxiv.org/abs/2309.03897).

## PyTorch, Windows et repli WSL2

Le couple publié pour Linux et Windows est **torch 2.8.0, torchvision 0.23.0, CUDA 12.8**. Les entrées d’index CPython 3.12 win_amd64 ont été retrouvées pour les deux roues. Les empreintes publiées sont `0ad925202387f4e7314302a1b4f8860fa824357f9b1466d7992bf276370ebcff` et `20fa9c7362a006776630b00b8a01919fedcf504a202b81358d32c5aef39956fe`. Le support pratique dépend également du pilote. `scripts.check_env` exécute SDPA et la convolution déformable, puis le test d’intégration sollicite les quatre checkpoints.

Si le chargement des DLL pose problème sous Windows natif, une exécution locale dans WSL2 avec GPU NVIDIA visible peut utiliser Python 3.12, FFmpeg, une venv Linux, les deux roues cu128 puis `pip install -r requirements.txt`. Depuis la racine, lancer `python -m scripts.install_models`, `python -m scripts.check_env`, `python -m scripts.smoke --neural`, puis `python -m uvicorn backend.api:app --host 127.0.0.1 --port 7860`. L’essai Linux livré utilisait un CPU. Le passage WSL2 avec CUDA reste à qualifier sur le portable.

Sources : [versions officielles de PyTorch](https://pytorch.org/get-started/previous-versions/), [index torch](https://download.pytorch.org/whl/cu128/torch/), [index torchvision](https://download.pytorch.org/whl/cu128/torchvision/).
