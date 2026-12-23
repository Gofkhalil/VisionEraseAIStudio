# Contribution personnelle et protocole scientifique

## Question expérimentale

Un masque trop étroit laisse une trace de l’objet. Un masque trop large efface des pixels observés du décor que l’inpainting devra réinventer. Nous testons l’hypothèse qu’un rayon variant selon le mouvement, la netteté du bord et la stabilité du suivi améliore ce compromis. Les résultats de l’ablation et du raffinement supervisé répondent à deux questions distinctes.

## Trois traitements appariés

On note $M_t$ le masque binaire courant, $I_t$ l’image de travail, $D_r$ la dilatation par un disque elliptique OpenCV de rayon $r$, $E_r$ son érosion et $G_t$ les pixels explicitement protégés de l’image clé. Les rayons sont en pixels de la grille de travail. Dans l’ablation, l’érosion optionnelle vaut zéro et le raffineur est éteint. Le moteur et les images sont identiques.

1. **Original.** $A_t=M_t$.
2. **Fixe.** $A_t=D_3(M_t)$.
3. **Adaptatif.** Calculer le flot dense rétrograde $F_{t\rightarrow t-1}$ avec Farnebäck et reprojeter l’image précédente par $W_F$. Sur le masque courant, poser $v_t=\operatorname{med}_{M_t}\|F\|_2$, déplacement en pixels par image. C’est un indice de mouvement apparent incluant la caméra. Sur une vidéo VFR il ne représente pas une vitesse physique constante.
   
   L’incertitude géométrique vaut $u_t=1-\operatorname{IoU}(M_t,W_F(M_{t-1}))$. La bande de contour est $B_t=D_2(M_t)\setminus E_2(M_t)$. Le proxy de flou est $b_t=[1+\operatorname{med}_{B_t}\|\nabla I_t\|_2/64]^{-1}$ sur la luminance à l’échelle 0–255 et un gradient Sobel. Un bord uniforme peut aussi produire un score élevé.
   
   $r_t=\min(R,\operatorname{round}(0.5+2\min(v_t/12,1)+1.5b_t+2u_t))$, avec $R=5$ par défaut. Les coefficients sont des hypothèses de conception explicites. Si la médiane spatiale de l’erreur photométrique moyenne par canal dépasse ou égale 38, l’historique est ignoré. À l’initialisation, $v_t=u_t=0$.
   
   Pour éviter de recréer une traînée, l’historique lissé $S_{t-1}$ est admis uniquement à un pixel du masque courant et si l’écart photométrique local est inférieur à 16. Ainsi $S_t=M_t\cup[W_F(S_{t-1})\cap D_1(M_t)\cap\{e_t<16\}]$ sous la condition de cohérence globale. Sinon $S_t=M_t$. Le masque final vaut $A_t=D_{r_t}(S_t)\setminus G_t$. Les zones protégées sont également retirées de l’historique. Un masque courant vide reste vide.

Le fichier `mask_statistics.csv` de chaque rendu conserve déplacement, désaccord, proxy de flou et rayon. Les masques finaux sont des PNG binaires. Pour isoler l’effet individuel de la dilatation adaptative et du lissage, une expérience supplémentaire peut désactiver chacun séparément dans une branche expérimentale et utiliser uniquement la validation pour régler les coefficients.

## Apprentissage supervisé

Le raffineur reçoit trois canaux RGB normalisés dans [0,1] et un masque grossier. Il comporte un bloc de deux convolutions 3 × 3 à 12 canaux, un sous-échantillonnage ×2, deux convolutions à 24 canaux, une interpolation bilinéaire, une concaténation avec les détails haute résolution, un bloc à 12 canaux puis une tête 1 × 1. GroupNorm et SiLU suivent les convolutions des blocs. Il y a **14 989 paramètres**.

La tête prédit un résidu de logit ajouté à $2(2M-1)$. La prédiction est seuillée à zéro et restreinte à une bande de ±6 pixels autour du masque grossier. L’intérieur érodé est conservé. Cette contrainte limite les grandes dérives et limite aussi la possibilité de retrouver un membre entièrement absent. Les images clés manuelles restent prioritaires dans l’application.

**Données et divisions.** Le jeu officiel TrainVal de DAVIS 2017 contient, dans cette exécution, 60 séquences d’entraînement officielles et 30 de validation officielle. Les 60 sont divisées avec la graine 68 en 48 pour l’entraînement et 12 pour le réglage. Les 30 dernières constituent le test interne réservé. Les noms sont dans `splits.json`. L’évaluation officielle du challenge est un protocole différent. Les modèles préentraînés tiers peuvent avoir vu des données apparentées. L’indépendance garantie ici concerne notre apprentissage et nos réglages.

**Corruption et augmentation.** Choix d’une instance DAVIS, maintien du ratio par letterboxing, exclusion des pixels void (255) et du padding. Le masque d’entrée subit une érosion ou une dilatation de rayon 0 à 4 et une translation de ±2 pixels. L’entraînement ajoute retournement horizontal et variation de luminosité/contraste. La vue d’entraînement varie avec l’époque. Les dégradations de validation et de test restent fixées.

**Perte et sélection.** Somme de BCE avec logits sur pixels valides et de $1-\mathrm{Dice}_{soft}$, lissage de 1 au numérateur et au dénominateur. AdamW à 0,001, ReduceLROnPlateau sur l’IoU de validation, facteur 0,5 et patience de 2. Le meilleur poids est remplacé atomiquement selon cette même IoU. L’early stopping utilise par défaut 5 époques sans amélioration. L’AMP FP16 et GradScaler sont actifs sur CUDA. Le pilote livré a utilisé FP32 sur CPU.

**Pilote exécuté.** Sept époques, quatre images par séquence, largeur 192, lot 4, graine 68. Cela représente 192 exemples par époque d’apprentissage, 48 de validation et 120 de test. Le meilleur point de contrôle est celui de l’époque 3. Le code et les fichiers CSV permettent de répéter le protocole ou d’augmenter les données d’apprentissage.

| Masque sur les 120 exemples de test | IoU | Dice | Précision | Rappel |
|---|---:|---:|---:|---:|
| Entrée dégradée | 0,5346 | 0,6552 | 0,7653 | 0,7420 |
| Raffineur entraîné | 0,5442 | 0,6671 | 0,7593 | 0,7562 |

Le gain moyen d’IoU est de 0,0096, soit 0,96 point. Le rappel augmente, la précision baisse. Le fichier `paired_uncertainty.json` contient les deltas par séquence et un intervalle percentile obtenu en rééchantillonnant les 30 vidéos 5 000 fois. Une unité de bootstrap est une vidéo, pour conserver la dépendance entre ses images. Un résultat sur masques artificiellement dégradés demande une vérification supplémentaire sur des erreurs SAM réelles. Le script de suivi prend un argument `--refiner` pour cette comparaison appariée.

## Reconstruction avec une référence disponible

Des fonds réels sont extraits de trois séquences réservées, **bike-packing**, **blackswan** et **bmx-trees**. Une ellipse mobile est ajoutée aux images intactes pour simuler un objet avec une silhouette connue. Le test livré comprend six images par séquence à 256 × 160, les graines 101, 203 et 307, un masque grossier déterministe et le même moteur ProPainter en mode rapide. Le test mesure l’effet d’une erreur simulée de contour. La forme artificielle et les séquences courtes limitent la portée des conclusions sur des personnes réelles, les ombres et les occultations longues.

- **Segmentation.** IoU $=TP/(TP+FP+FN)$, Dice $=2TP/(2TP+FP+FN)$, précision $=TP/(TP+FP)$, rappel $=TP/(TP+FN)$. Les rapports à dénominateur nul prennent la convention 1. Les pixels void du suivi DAVIS sont exclus.
- **PSNR régional.** $-10\log_{10}(\mathrm{MSE}_{T_t})$ sur les RGB normalisés et la vraie silhouette $T_t$, identique pour les trois variantes. Pour une reconstruction exacte, le CSV marque `exact_roi`, garde la cellule numérique vide et enregistre le nombre de cas. Le tableau de moyenne emploie les valeurs finies.
- **SSIM régional.** Calculer la carte SSIM sur l’image complète, puis moyenner les valeurs dont le centre est dans la vraie silhouette. **LPIPS-Alex** porte sur le plein cadre normalisé en RGB [−1,1]. Les métriques plein cadre peuvent atténuer l’importance d’un petit objet.
- **Décor environnant.** MAE normalisée hors de la vraie silhouette, mesurée avant compression. Un masque trop large peut augmenter cette erreur même lorsque le trou paraît bien rempli.
- **Cohérence temporelle.** Poser $e_t=\hat I_t-I_t^*$, où $I_t^*$ est le fond connu. Calculer la MAE de $e_t-W_F(e_{t-1})$ dans la silhouette courante et dans l’emprise valide du recalage. Le flot est estimé sur les deux fonds propres. Le score est normalisé par 255. Une valeur basse traduit une erreur plus stable. Une erreur stable peut encore être visuellement incorrecte.
- **Agrégation.** Moyenne des images pour chaque séquence puis moyenne égale des séquences. Le premier instant est exclu des différences temporelles. Les temps de calcul sont mesurés, dépendants de la charge de la machine. Les CSV conservent la granularité image et séquence.

| Méthode | IoU masque | PSNR régional ↑ | SSIM régional ↑ | LPIPS ↓ | Erreur temporelle ↓ | MAE hors objet ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Original | 0,854 | 8,44 dB | 0,213 | 0,1278 | 0,2250 | 0,000000 |
| Fixe, 3 px | 0,925 | 23,51 dB | 0,736 | 0,0211 | 0,0508 | 0,000169 |
| Adaptatif et lissé | 0,854 | 23,43 dB | 0,717 | 0,0239 | 0,0392 | 0,000346 |

Sur ce pilote, la méthode fixe présente la meilleure fidélité moyenne. L’adaptatif obtient une erreur temporelle moyenne environ 23 % plus faible que la méthode fixe. L’avantage temporel se concentre sur **blackswan** : sur les deux autres séquences la méthode fixe gagne aussi sur ce critère. L’hypothèse d’une amélioration systématique sans effet sur le décor n’est donc pas établie. Sur des vidéos personnelles, réaliser une inspection en lecture continue, au ralenti et image par image. Le studio fournit les mesures de performance. Les PSNR/SSIM/LPIPS contre une scène réellement cachée restent indéfinis.

Références : [DAVIS 2017](https://davischallenge.org/davis2017/code.html), [article DAVIS 2017](https://arxiv.org/abs/1704.00675), [LPIPS et poids perceptuels](https://github.com/richzhang/PerceptualSimilarity), [SSIM dans scikit-image](https://scikit-image.org/docs/stable/api/skimage.metrics.html).

### Transfert aux vrais masques du tracker

Le suivi d’une instance réelle a été évalué sur les quatre premières images de chacune des mêmes trois séquences (12 images). On prend l’instance la plus grande dans la première annotation et on place un point au maximum de la transformée de distance interne. C’est un clic oracle, reproductible. Le test utilise le contour automatique, sans correction utilisateur. L’IoU moyenne est de 0,505, la précision de 0,992 et le rappel de 0,509. Le cygne est bien couvert, mais les deux scènes de vélo sont sous-segmentées. L’application du checkpoint entraîné aux images propagées a donné les mêmes métriques sur cet échantillon. Les comparaisons de masques réels figurent dans `examples/suivi/suivi.csv`. Pour le pilote avec masques dégradés, l’intervalle percentile du gain moyen d’IoU est [+0,0033 ; +0,0172]. Le faible gain observé sur les dégradations ne garantit donc pas une amélioration des masques SAM.

### Prétraitement photométrique avant SAM 2.1

Cinq méthodes (image originale, gaussien 5 × 5 avec sigma 1, médian 3 × 3, bilatéral diamètre 7 avec sigmas 40 et CLAHE sur la luminance Lab) ont été comparées sous cinq conditions. Les entrées sont lumineuses d'origine ou synthétiquement dégradées par bruit gaussien sigma 20, sel et poivre à 2 %, gamma 1,8 ou flou de mouvement horizontal de 9 pixels. Chaque méthode reçoit les mêmes six images, la même instance et le même clic positif initial. Les poids SAM sont identiques. Les partitions historiques sont utilisées (12 séquences de validation et 30 de test interne). Il s'agit de 1 050 suivis et 6 300 masques évalués, agrégés par séquence.

| Condition (test interne) | SAM seul | Gaussien | Médian | Bilatéral | CLAHE |
|---|---:|---:|---:|---:|---:|
| Original | 0,7962 | 0,8069 | 0,8156 | 0,7800 | 0,7994 |
| Bruit gaussien | 0,7163 | 0,8072 | 0,7547 | 0,7224 | 0,7292 |
| Sel et poivre | 0,6737 | 0,7658 | 0,8088 | 0,6655 | 0,6872 |
| Faible lumière | 0,8033 | 0,8009 | 0,7850 | 0,7504 | 0,7805 |
| Flou de mouvement | 0,7455 | 0,6999 | 0,7401 | 0,7214 | 0,7513 |

La validation privilégie le médian pour les images originales et le bruit sel et poivre, ainsi que SAM seul dans les trois autres conditions. Sur le test, le médian améliore l'IoU sous bruit sel et poivre de 0,6737 à 0,8088, avec un gain de 0,1351 (IC percentile 95 % [+0,0612, +0,2220]). L'erreur temporelle du masque diminue de 0,0343 à 0,0289. Le gain du filtre gaussien sur le bruit gaussien est une observation du test, car la validation avait sélectionné SAM seul sous cette condition. Les mesures portent sur les masques, avec des dégradations simulées.

Le studio offre ces quatre filtres et conserve l'image originale comme réglage par défaut. Les images filtrées servent à SAM. Le traitement adaptatif des masques et la reconstruction utilisent les images sources. Les résultats détaillés se trouvent dans `outputs/pretraitement-validation` et `outputs/pretraitement-test`. Les captures de la recette navigateur et le complément scientifique de soutenance se trouvent dans `output/soutenance/Pretraitement`.
