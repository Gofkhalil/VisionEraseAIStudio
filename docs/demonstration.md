# Guide de démonstration et plan de soutenance

## Préparer la démonstration

1. Exécuter la recette rapide puis étendue sur le portable branché, en notant le pilote, la version PyTorch, les profils et les fichiers JSON générés. Utiliser les temps de ce portable dans la soutenance.
2. Choisir une courte scène avec un mouvement latéral et un arrière-plan ponctuellement visible. Pour une vidéo personnelle, éviter de montrer des personnes identifiables sans leur accord. La démo procédurale incluse est immédiatement exploitable.
3. Ouvrir la démo. Placer un point dans la grande surface rouge. Cliquer sur **Calculer le masque** et observer le contour. Un clic sur le petit reflet peut désigner uniquement ce reflet. Dans ce cas conserver le clic, choisir **Objet entier · plus large** et recalculer. Si le fond est englouti, ajouter un point négatif avant de propager.
4. Effectuer une correction sur une autre image, propager à nouveau, puis comparer les masques bruts et adaptatifs via **Prévisualiser les masques**. Valider le suivi, lancer le rendu et montrer le compteur réel.
5. Pendant le calcul, ouvrir une comparaison déjà produite dans `examples/ablation/`. Expliquer la provenance du fond connu. Après export, lancer les deux lecteurs puis télécharger le MP4. Ouvrir `verification.json` pour montrer le contrôle des PTS, des images et de l’audio.

## Proposition pour un oral de dix minutes

| Temps | Montrer | Message à défendre |
|---|---|---|
| 0:00–1:00 | Une vidéo avant/après | Le problème comprend la sélection de l’objet et l’estimation du décor caché. Une personne peut occulter des détails impossibles à identifier. |
| 1:00–2:15 | Schémas dans architecture.md | Un processus par étape lourde, des fenêtres temporelles et une révision publiée seulement après validation. |
| 2:15–4:15 | Clic, contours alternatifs, correction, suivi | Un point peut désigner un objet ou une sous-partie. La validation humaine permet de récupérer un mauvais contour. |
| 4:15–5:30 | Formule de rayon et prévisualisation | Expliquer le déplacement apparent, la confiance photométrique, la largeur du bord et le coût d’un masque trop large. |
| 5:30–6:45 | Courbes DAVIS et métriques appariées | Expliquer pourquoi les partitions sont constituées de vidéos entières et pourquoi l’IoU d’entrée est une référence exigeante. |
| 6:45–8:15 | Tableaux et vidéos de l’ablation | La dilatation fixe gagne en fidélité moyenne sur ce test. L’adaptatif réduit l’erreur temporelle moyenne. Donner un cas où il perd. |
| 8:15–9:15 | Export et rapport du portable | Séparer durée de calcul, fréquence vidéo source, FPS de traitement et empreinte mémoire. |
| 9:15–10:00 | Limites et suite expérimentale | Plus d’objets, de textures et d’occlusions. Tests appariés sur plusieurs longueurs de fenêtres et intervalles par séquence. |

## Questions probables

**Comment garantir que la bibliothèque reconstruite est exacte ?** Un livre visible dans une image voisine peut être recopié après estimation du mouvement. Si son titre est toujours occulté, l’algorithme ne peut proposer qu’une apparence plausible.

**Pourquoi une méthode fixe peut-elle battre une méthode adaptative ?** Les erreurs simulées sont étroites et leur distribution est proche d’une dilatation de quelques pixels. Une adaptation excessive restaure davantage de décor pour peu de gain sur la silhouette.

**Pourquoi entraîner un petit réseau ?** Le problème supervisé ciblé consiste à corriger une bordure perturbée à partir de la couleur et du masque initial. Ce réseau se compare à l’entrée brute sur les mêmes pixels et s’intègre comme option indépendante du moteur d’inpainting.

**Comment mesurer sans fond de référence ?** Pour quantifier la reconstruction, on ajoute artificiellement un objet sur un fond connu. Pour une scène réelle avec objet déjà présent, on fait une évaluation visuelle en mouvement et on mesure le temps et la mémoire.

**Quel est le risque principal sur une longue séquence ?** Une perte d’identité peut se transmettre entre fenêtres. Réduire la fenêtre borne la mémoire, mais réduit la portée temporelle. Les ancres après occultation limitent la dérive. Une étude ultérieure peut tester des images de référence distantes avec une sélection explicite des donneurs.

**Quelles sont les contributions du projet ?** L’algorithme de traitement adaptatif, l’entraînement et l’évaluation du raffineur, le protocole apparié et l’intégration interactive avec contrôles d’export. SAM et ProPainter sont des modèles préentraînés issus de leurs équipes respectives.
