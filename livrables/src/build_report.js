// Written report (20-30 pages): node livrables/src/build_report.js  (after export_data.py)
const path = require("path");
const L = require("./lib");
const { d, P, H1, H2, H3, bullets, numbered, code, callout, figure, table, fr, pct, int } = L;
const data = require("./build/data.json");

const S = data.summaries, LAT = data.latency, R = data.robustness, CAM = data.gradcam, LOC = data.localization;
const NAME = {
  custom_cnn: "CNN personnalisé", resnet50_ft: "ResNet50 (fine-tuning)", mobilenetv2_ft: "MobileNetV2 (fine-tuning)",
  mobilenetv2_scratch: "MobileNetV2 (depuis zéro)", resnet50_probe: "ResNet50 (sonde linéaire)", mobilenetv2_probe: "MobileNetV2 (sonde linéaire)",
};
const CLS_FR = { crazing: "Craquelures (crazing)", inclusion: "Inclusion", patches: "Taches (patches)",
  pitted_surface: "Surface piquée (pitted surface)", "rolled-in_scale": "Calamine incrustée (rolled-in scale)", scratches: "Rayures (scratches)" };
const errs = (e) => S[e].err_seeds.join(" / ");
const small = (v, dec = 4) => (v < 10 ** -dec ? `< ${fr(10 ** -dec, dec)}` : fr(v, dec));
const FIG = (p) => `ai-engine/reports/${p}`;
const TEAM = "EL JABRI Lamiae et TEMMAR Inass";
const TEST = data.test;

// ---------------------------------------------------------------- cover + front matter
// Cover page, modelled on the EMSI report template (logos, rules, theme, authors, year).
const fs = require("fs");
const logo = (file, widthCm) => {
  const f = path.join(L.ROOT, "livrables", "figures", "logos", file);
  const b = fs.readFileSync(f);
  const w = b.readUInt32BE(16), h = b.readUInt32BE(20);
  return new d.ImageRun({ type: "png", data: b, transformation: { width: Math.round(widthCm * 37.795), height: Math.round((widthCm * 37.795 * h) / w) },
    altText: { title: file, description: file.replace(".png", "") + " logo", name: file } });
};
const noBorder = { style: d.BorderStyle.NONE, size: 0, color: "FFFFFF" };
const noBorders = { top: noBorder, bottom: noBorder, left: noBorder, right: noBorder };
const rule = (before = 0, after = 0) => new d.Paragraph({ spacing: { before, after }, border: { bottom: { style: d.BorderStyle.SINGLE, size: 8, color: "1B2430", space: 1 } }, children: [] });
const C_ = (text, size, opts = {}) => new d.Paragraph({ alignment: d.AlignmentType.CENTER, spacing: { before: opts.before ?? 0, after: opts.after ?? 0 },
  children: Array.isArray(text) ? text : [new d.TextRun({ text, size, bold: opts.bold, color: opts.color, font: opts.font })] });
const coverInfo = (label, value) => new d.TableRow({ children: [
  new d.TableCell({ borders: noBorders, width: { size: 2400, type: d.WidthType.DXA }, children: [new d.Paragraph({ alignment: d.AlignmentType.RIGHT, children: [new d.TextRun({ text: label, bold: true, size: 19 })] })] }),
  new d.TableCell({ borders: noBorders, width: { size: 6780, type: d.WidthType.DXA }, margins: { left: 120 }, children: [new d.Paragraph({ children: [new d.TextRun({ text: value, size: 19 })] })] }),
] });

const cover = [
  new d.Table({ width: { size: 9180, type: d.WidthType.DXA }, columnWidths: [4590, 4590], borders: { ...noBorders, insideHorizontal: noBorder, insideVertical: noBorder },
    rows: [new d.TableRow({ children: [
      new d.TableCell({ borders: noBorders, width: { size: 4590, type: d.WidthType.DXA }, verticalAlign: d.VerticalAlign.CENTER, children: [new d.Paragraph({ alignment: d.AlignmentType.LEFT, children: [logo("emsi.png", 5)] })] }),
      new d.TableCell({ borders: noBorders, width: { size: 4590, type: d.WidthType.DXA }, verticalAlign: d.VerticalAlign.CENTER, children: [new d.Paragraph({ alignment: d.AlignmentType.RIGHT, children: [logo("honoris.png", 2.6)] })] }),
    ] })] }),
  rule(240, 200),
  C_("Projet Deep Learning", 40, { bold: true }),
  C_("Rapport final", 30, { before: 100 }),
  C_("Réseaux de neurones convolutifs, apprentissage par transfert, Grad-CAM et application web", 24, { before: 50 }),
  C_("5ème année – Filière 5DDSI", 24, { before: 50, after: 160 }),
  rule(0, 0),
  C_("Sous le thème", 24, { before: 760 }),
  C_("Système intelligent de détection des défauts industriels", 44, { bold: true, color: L.C.accent, before: 200 }),
  C_("Industrial Vision AI : classification des défauts de surface de l'acier (NEU-CLS) avec un CNN, ResNet50 et MobileNetV2, localisation et contrôle qualité", 28, { bold: true, before: 200 }),
  C_("Réalisé par :", 24, { bold: true, before: 760 }),
  C_([new d.TextRun({ text: "EL JABRI ", size: 24 }), new d.TextRun({ text: "Lamiae", size: 24, smallCaps: true })], 24, { before: 120 }),
  C_([new d.TextRun({ text: "TEMMAR ", size: 24 }), new d.TextRun({ text: "Inass", size: 24, smallCaps: true })], 24, { before: 50 }),
  new d.Paragraph({ spacing: { before: 3300 }, children: [] }),
  new d.Table({ width: { size: 9180, type: d.WidthType.DXA }, columnWidths: [2400, 6780], borders: { ...noBorders, insideHorizontal: noBorder, insideVertical: noBorder },
    rows: [coverInfo("Dépôt Git :", "github.com/lamii21/Industrial-Vision-AI"),
           coverInfo("Pile technique :", "Python 3.12, PyTorch 2.14 et torchvision 0.29 (CUDA), OpenCV, FastAPI, SQLite, React et TypeScript"),
           coverInfo("Données :", "NEU-CLS (Northeastern University), 1 800 images, 6 classes de défauts")] }),
  rule(160, 120),
  C_("Année Universitaire 2026 – 2027", 26, { bold: true }),
  C_("École Marocaine des Sciences de l'Ingénieur (EMSI)", 19, { before: 60 }),
];

const abstract = [
  new d.Paragraph({ heading: d.HeadingLevel.HEADING_1, pageBreakBefore: true, children: [new d.TextRun("Résumé")] }),
  P("Ce projet traite la classification automatique des défauts de surface de tôles d'acier laminées à chaud, à partir du dataset NEU-CLS (1 800 images en niveaux de gris, six classes équilibrées). Nous avons construit une chaîne complète : préparation et contrôle des données (détection de doublons, découpage stratifié et groupé, verrouillage du jeu de test), un CNN personnalisé comme référence, puis une comparaison rigoureuse avec ResNet50 et MobileNetV2 préentraînés sur ImageNet."),
  P("La comparaison suit un **protocole expérimental écrit et gelé avant les résultats** : cinq expériences (comparaison à 100 % des données, ablation du préentraînement, efficacité en données, coût de déploiement, robustesse), trois graines par configuration, 42 entraînements déterministes, et une règle de sélection fixée à l'avance qui privilégie la qualité probabiliste (log-vraisemblance négative, comparée de façon appariée) puis la latence CPU."),
  P(`Sur la validation, le CNN personnalisé atteint ${pct(S.custom_cnn.acc, 2)} d'accuracy pour 0,39 M de paramètres ; les modèles préentraînés atteignent 100 % sur les trois graines, avec une NLL environ cent fois plus faible. La règle désigne **MobileNetV2 réentraîné en entier** comme modèle par défaut (2,2 M de paramètres, ${fr(LAT.mobilenetv2_ft.cpu_fp32_b1, 1)} ms par image sur CPU). Le préentraînement améliore nettement la qualité des probabilités et l'efficacité en données : avec 10 % des images, MobileNetV2 fait mieux que le CNN entraîné sur la totalité. Les trois modèles restent en revanche très sensibles au flou.`),
  ...(TEST ? [P(`**Évaluation finale :** sur le jeu de test (270 images), utilisé une seule fois après le gel de toutes les décisions, le modèle déployé obtient **${fr(TEST.deployed_model.accuracy, 4)}** d'accuracy (${TEST.deployed_model.n_errors} erreur(s) ; intervalle à 95 % du taux d'erreur [${fr(TEST.deployed_model.error_rate_ci95[0], 4)} ; ${fr(TEST.deployed_model.error_rate_ci95[1], 4)}]).`)] : []),
  P("L'interprétabilité est assurée par Grad-CAM, vérifiée par des tests (équivalence exacte avec CAM, test de randomisation) et évaluée quantitativement grâce aux boîtes de défauts de NEU-DET. Le modèle est intégré dans une application (API FastAPI, interface React, script temps réel `app.py` avec caméra), qui localise approximativement les défauts, génère des rapports de contrôle qualité, qui sépare strictement la **prédiction** du modèle de la **décision de conformité**, réservée à un opérateur qualité."),
  P("**Mots-clés :** inspection visuelle industrielle, NEU-CLS, CNN, apprentissage par transfert, MobileNetV2, ResNet50, Grad-CAM, calibration, reproductibilité, FastAPI, React.", { after: 200 }),
];

const toc = [
  new d.Paragraph({ heading: d.HeadingLevel.HEADING_1, pageBreakBefore: true, children: [new d.TextRun("Table des matières")] }),
  new d.TableOfContents("Table des matières", { hyperlink: true, headingStyleRange: "1-2" }),
];

// ---------------------------------------------------------------- 1. Introduction
const intro = [
  H1("1. Introduction"),
  H2("1.1 Contexte"),
  P("Le contrôle qualité visuel des produits sidérurgiques reste souvent manuel : des opérateurs examinent les bandes d'acier pour repérer craquelures, inclusions, taches ou rayures. Ce travail est répétitif, fatigant, et sa fiabilité dépend de l'attention de l'opérateur et des conditions d'éclairage. Les défauts non détectés se traduisent par des rebuts tardifs, des réclamations clients, voire des risques de sécurité lorsque la tôle est intégrée à une structure."),
  P("Les réseaux de neurones convolutifs (CNN) ont transformé la vision par ordinateur depuis 2012. Ils apprennent directement, à partir des pixels, les motifs qui distinguent les classes. Leur usage en inspection industrielle pose cependant des questions spécifiques : peu de données annotées, besoin de justifier les décisions, contraintes de latence sur des postes sans GPU, et responsabilité en cas d'erreur."),
  H2("1.2 Problématique et objectifs"),
  P("Le projet vise à construire un système d'aide à l'inspection capable de classer une image de surface d'acier dans l'une des six classes de défauts de NEU-CLS, d'expliquer sa prédiction, et de l'intégrer dans un outil utilisable par un opérateur. Les objectifs précis sont :"),
  ...bullets([
    "préparer les données sans fuite d'information entre apprentissage, validation et test ;",
    "établir une référence avec un CNN conçu et justifié couche par couche ;",
    "comparer ce CNN à deux architectures préentraînées (ResNet50, MobileNetV2) selon un protocole fixé avant les résultats, en mesurant aussi le coût, l'efficacité en données et la robustesse ;",
    "rendre les prédictions interprétables (Grad-CAM) et vérifier que cette interprétation est fiable ;",
    "livrer une application : import d'images ou caméra, inférence temps réel, localisation des défauts, rapports de contrôle qualité, avec une traçabilité des décisions.",
  ]),
  ...figure("livrables/figures/diagram_pipeline.png", 16.5, "Démarche du projet. Toutes les décisions sont prises sur la validation ; le test n'est utilisé qu'une fois, après le gel de toutes les décisions."),
  H2("1.3 Principe directeur : prédiction ≠ décision"),
  callout("Le modèle produit une **prédiction** (classe et probabilités). Il ne prend jamais la décision de conformité d'une pièce : ce statut est attribué par un opérateur qualité, qui peut confirmer ou corriger la classe. Ce principe structure l'application et la section éthique."),
  H2("1.4 Contributions et plan"),
  P("Nos contributions principales sont : une préparation des données contrôlée par 8 tests anti-fuite ; un protocole expérimental gelé, avec une règle de décision appariée qui combine la variabilité due aux images et celle due à l'entraînement ; 42 entraînements reproductibles au bit près ; une évaluation quantitative de Grad-CAM grâce aux boîtes NEU-DET ; et une application complète testée (150 tests du moteur, 11 tests de l'API et de `app.py`, 8 tests de l'interface), avec caméra en temps réel, localisation approximative des défauts et rapports de contrôle qualité."),
  P("La section 2 présente une courte revue de littérature. La section 3 décrit les données et leur préparation, la section 4 la méthode, la section 5 les résultats. Les sections 6 à 8 discutent les résultats, les limites et les enjeux éthiques ; la section 9 conclut."),
];

// ---------------------------------------------------------------- 2. Literature
const litt = [
  H1("2. Revue de littérature"),
  H2("2.1 Inspection des défauts de surface de l'acier"),
  P("Le dataset NEU a été publié par Song et Yan [1] pour la classification de défauts de bandes d'acier laminées à chaud. Les premières approches reposaient sur des descripteurs de texture conçus à la main, notamment des variantes de motifs binaires locaux (LBP) robustes au bruit, suivis d'un classifieur. La version NEU-DET ajoute des boîtes englobantes pour la détection [2], et des travaux ultérieurs ont étendu la tâche à la segmentation [3]. Avec l'arrivée des CNN, les performances de classification sur NEU-CLS ont fortement progressé : la littérature rapporte couramment des accuracies très élevées, ce qui fait de NEU-CLS un jeu relativement facile mais utile pour comparer des approches à coût et fiabilité différents."),
  H2("2.2 CNN, architectures profondes et architectures légères"),
  P("ResNet [4] introduit les connexions résiduelles, qui permettent d'entraîner des réseaux très profonds en facilitant la propagation du gradient ; ResNet50 (environ 25 M de paramètres) est une référence très utilisée. MobileNetV2 [5] vise au contraire les systèmes embarqués : convolutions séparables en profondeur, blocs résiduels inversés et goulots linéaires réduisent fortement le calcul (environ 0,3 GMAC à 224 px) pour une précision comparable. La normalisation par lot [6] et l'optimiseur Adam [7] sont devenus des composants standards de l'entraînement."),
  H2("2.3 Apprentissage par transfert"),
  P("Les poids appris sur ImageNet [8] constituent une bonne initialisation pour des tâches visuelles éloignées. Yosinski et al. [9] montrent que les premières couches apprennent des motifs génériques (bords, textures) transférables, tandis que les dernières sont plus spécifiques. Kornblith et al. [10] observent que les meilleurs modèles ImageNet transfèrent généralement mieux, surtout en réentraînant tout le réseau. He et al. [11] nuancent : avec suffisamment de données et d'itérations, un entraînement depuis zéro peut rattraper le préentraînement, qui accélère surtout la convergence. Notre ablation (E2) et notre étude d'efficacité en données (E3) testent ces affirmations sur des images industrielles en niveaux de gris, très différentes d'ImageNet."),
  H2("2.4 Interprétabilité"),
  P("CAM [12] produit une carte de localisation à partir des poids de la dernière couche lorsque le réseau se termine par un pooling global. Grad-CAM [13] généralise cette idée à toute architecture en pondérant les cartes de caractéristiques par la moyenne de leurs gradients. Adebayo et al. [14] ont montré que certaines méthodes de saillance restent presque inchangées quand on randomise les poids du modèle : elles reflètent alors l'image plutôt que le modèle. Ils proposent des tests de cohérence que nous appliquons. Pour quantifier la localisation, Score-CAM [15] utilise un « pointing game » fondé sur l'énergie de la carte dans les boîtes annotées."),
  H2("2.5 Évaluation rigoureuse : calibration et comparaisons"),
  P("Guo et al. [16] ont montré que les réseaux modernes sont souvent mal calibrés : leur confiance ne correspond pas à leur taux de réussite. L'erreur de calibration attendue (ECE) [17] et le score de Brier [18] mesurent cet écart, et la log-vraisemblance négative (NLL) est une règle de score propre qui récompense des probabilités à la fois justes et prudentes. Pour comparer deux classifieurs sur les mêmes images, le test de McNemar [19] et le bootstrap apparié [20] tiennent compte de l'appariement. Enfin, Hendrycks et Dietterich [21] proposent d'évaluer la robustesse face à des corruptions d'image (bruit, flou, compression), complémentaire de l'accuracy sur données propres."),
];

// ---------------------------------------------------------------- 3. Data
const dataSec = [
  H1("3. Données et prétraitement", false),
  H2("3.1 Le dataset NEU-CLS"),
  P("NEU-CLS contient **1 800 images de 200 × 200 pixels**, en niveaux de gris, réparties en **six classes de 300 images** : craquelures (crazing), inclusions, taches (patches), surface piquée (pitted surface), calamine incrustée (rolled-in scale) et rayures (scratches). Nous utilisons le miroir Figshare (licence CC BY 4.0), téléchargeable par script et vérifié par somme MD5. L'étiquette est donnée par le nom de fichier ; les boîtes YOLO de NEU-DET fournies avec le miroir servent de contrôle croisé et à l'évaluation de Grad-CAM."),
  ...figure(FIG("figures/fig02_samples_per_class.png"), 15.5, "Exemples d'images de chaque classe (dataset NEU-CLS)."),
  H2("3.2 Analyse exploratoire"),
  P("L'analyse exploratoire (notebook `01_eda.ipynb`) a mis en évidence plusieurs points qui ont guidé les choix suivants :"),
  ...bullets([
    "**Écarts de luminosité et de contraste entre classes** (figure 3) : la surface piquée est en moyenne très claire, les inclusions peu contrastées. Un modèle pourrait exploiter ces statistiques globales comme raccourci au lieu de reconnaître le défaut ; d'où des augmentations de luminosité et de contraste.",
    "**Bord droit plus sombre** sur l'image moyenne de toutes les classes : un artefact d'éclairage de l'acquisition, neutralisé par des retournements horizontaux.",
    "**Orientation des textures** : la calamine est à 100 % horizontale, les autres classes majoritairement verticales. Les rotations de 90° sont donc exclues, car elles détruiraient une information réelle.",
    "**Images multi-défauts** : 123 images (6,8 %) contiennent un défaut secondaire annoté ; la classe du nom figure toujours parmi les boîtes.",
  ]),
  ...figure(FIG("figures/fig03_intensity_by_class.png"), 15.5, "Intensité moyenne et contraste par image, par classe : des différences marquées qui peuvent servir de raccourci."),
  H2("3.3 Détection des doublons"),
  P("Des images quasi identiques réparties entre apprentissage et test gonfleraient artificiellement les résultats. Nous détectons les doublons en deux étapes : un hachage perceptuel (pHash, 64 bits) comparé sur les **8 rotations et symétries** de chaque image, puis une confirmation par corrélation de Pearson des pixels (≥ 0,95). Résultat : un doublon exact (`patches_101` = `patches_105`) et un quasi-doublon tourné de 90° (`scratches_232` et `scratches_247`, r = 0,957). Ces paires sont placées dans un même sous-ensemble (« groupes de doublons »)."),
  H2("3.4 Découpage train / validation / test"),
  P("Le découpage est **stratifié** (chaque sous-ensemble contient exactement 1/6 de chaque classe), **groupé** (les doublons restent ensemble) et **figé** (graine 42, fichiers CSV versionnés, reproductibles au bit près)."),
  ...table([
    ["Sous-ensemble", "Images", "Par classe", "Rôle"],
    ["Apprentissage (train)", "1 260", "210", "ajuster les poids"],
    ["Validation", "270", "45", "choisir le checkpoint, comparer, décider"],
    ["Test", "270", "45", "mesure finale unique, verrouillée"],
  ], [4.2, 2.2, 2.4, 7.4], { align: ["l", "r", "r", "l"], caption: "Découpage stratifié et groupé (70/15/15)." }),
  P("Huit contrôles automatiques vérifient l'absence de fuite : noms de fichiers, empreintes des pixels et groupes de doublons disjoints, proportions par classe, reproductibilité du découpage. Le jeu de test est **verrouillé dans le code** : `NEUDataset(\"test\")` lève une exception tant que l'accès n'est pas explicitement autorisé."),
  H2("3.5 Normalisation et augmentations"),
  P("Pour le CNN personnalisé, les images (1 canal) sont normalisées avec la moyenne (0,5043) et l'écart-type (0,2125) **calculés sur le seul train**. Pour ResNet50 et MobileNetV2, le canal gris est répliqué sur trois canaux et normalisé avec les statistiques d'ImageNet, que les poids soient préentraînés ou non : seule l'initialisation diffère entre ces variantes."),
  ...table([
    ["Augmentation (train uniquement)", "Justification"],
    ["Retournement horizontal (p = 0,5)", "Conserve l'orientation des textures ; neutralise l'artefact du bord droit sombre."],
    ["Retournement vertical (p = 0,5)", "Conserve l'orientation ; aucune asymétrie haut/bas significative."],
    ["Luminosité et contraste ± 20 %", "Atténue le raccourci « luminosité moyenne » observé pendant l'analyse."],
    ["Pas de rotation de 90°", "L'orientation des textures est une information réelle (calamine horizontale)."],
  ], [5.6, 10.6], { caption: "Augmentations de données et leur justification." }),
];

// ---------------------------------------------------------------- 4. Method
const pg = data.pairwise_e1;
const method = [
  H1("4. Méthode"),
  H2("4.1 CNN personnalisé (référence)"),
  P("Le CNN de référence enchaîne quatre blocs « convolution 3×3 → normalisation par lot → ReLU → max-pooling 2×2 » (32, 64, 128 puis 256 filtres), un pooling global moyen (GAP), un dropout de 0,5 et une couche linéaire vers les six logits. Il compte **389 862 paramètres**."),
  ...table([
    ["Couche", "Sortie (C × H × W)", "Paramètres"],
    ["Entrée (gris normalisé)", "1 × 200 × 200", "–"],
    ["Bloc 1 : conv 3×3 (32) + BN + ReLU + MaxPool", "32 × 100 × 100", "352"],
    ["Bloc 2 : conv 3×3 (64) + BN + ReLU + MaxPool", "64 × 50 × 50", "18 560"],
    ["Bloc 3 : conv 3×3 (128) + BN + ReLU + MaxPool", "128 × 25 × 25", "73 984"],
    ["Bloc 4 : conv 3×3 (256) + BN + ReLU + MaxPool", "256 × 12 × 12", "295 424"],
    ["Pooling global moyen + dropout 0,5", "256", "0"],
    ["Linéaire (logits)", "6", "1 542"],
    ["**Total**", "", "**389 862**"],
  ], [8.6, 4.2, 3.4], { align: ["l", "c", "r"], caption: "Architecture du CNN personnalisé." }),
  P("Les choix sont justifiés ainsi : les convolutions n'ont pas de biais car la BatchNorm suivante en possède un ; le GAP remplace un aplatissement de 36 864 valeurs, ce qui réduit la couche finale de 221 190 à 1 542 paramètres et limite le sur-apprentissage sur 1 260 images ; la sortie est un vecteur de logits car la fonction de perte applique elle-même un log-softmax numériquement stable. Le champ réceptif final est de 46 pixels, soit environ un quart de l'image ; le GAP agrège ces zones locales."),
  H2("4.2 Modèles préentraînés"),
  P("Nous utilisons ResNet50 et MobileNetV2 de torchvision, avec les poids ImageNet `IMAGENET1K_V1` (vérifiés par empreinte SHA-256). **Seule la dernière couche linéaire est remplacée** par une couche à six sorties (12 294 paramètres pour ResNet50, 7 686 pour MobileNetV2). Trois variantes sont étudiées :"),
  ...bullets([
    "**fine-tuning complet** (« ft ») : tout le réseau est réentraîné, avec un taux d'apprentissage de 1e-4 pour le corps et 1e-3 pour la nouvelle tête ;",
    "**sonde linéaire** (« probe ») : le corps est gelé, y compris les statistiques de BatchNorm ; seule la tête est entraînée (taux 1e-3) ;",
    "**depuis zéro** (« scratch », MobileNetV2 uniquement) : même architecture, poids aléatoires, taux 1e-3.",
  ]),
  ...table([
    ["Modèle", "Paramètres", "Calcul (200 px)", "Taille fp32", "Carte finale"],
    ["CNN personnalisé", int(LAT.custom_cnn.params), `${fr(LAT.custom_cnn.gmac, 2)} GMAC`, `${fr(LAT.custom_cnn.mb, 1)} Mo`, "256 × 12 × 12"],
    ["ResNet50", int(LAT.resnet50_ft.params), `${fr(LAT.resnet50_ft.gmac, 2)} GMAC`, `${fr(LAT.resnet50_ft.mb, 1)} Mo`, "2048 × 7 × 7"],
    ["MobileNetV2", int(LAT.mobilenetv2_ft.params), `${fr(LAT.mobilenetv2_ft.gmac, 2)} GMAC`, `${fr(LAT.mobilenetv2_ft.mb, 1)} Mo`, "1280 × 7 × 7"],
  ], [3.8, 3, 3.2, 2.6, 3.6], { align: ["l", "r", "r", "r", "c"], caption: "Taille et coût de calcul des trois architectures (tête à 6 classes)." }),
  H2("4.3 Entraînement et reproductibilité"),
  P("Tous les modèles partagent la même boucle : perte d'entropie croisée, Adam, lots de 32 images, précision mixte (AMP fp16), jusqu'à 60 époques, réduction du taux d'apprentissage sur plateau de la perte de validation (facteur 0,5, patience 3), arrêt anticipé (patience 8) et conservation du **checkpoint de plus faible perte de validation**. Pour l'efficacité en données (E3), des sous-ensembles stratifiés et emboîtés (10 ⊂ 25 ⊂ 50 %) sont tirés, et des « époques virtuelles » de 1 260 échantillons gardent le même nombre de pas d'optimisation quelle que soit la fraction."),
  P("Le mode déterministe de PyTorch est activé (graines fixées, cuDNN déterministe, `use_deterministic_algorithms`). Nous l'avons vérifié : une relance complète du CNN de référence avec le code final reproduit **au bit près** l'historique, les probabilités et les poids de l'exécution originale ; trois runs interrompus par une mise en veille de l'ordinateur ont également été relancés et sont identiques au bit près."),
  H2("4.4 Protocole expérimental gelé"),
  P("Avant tout entraînement des modèles préentraînés, nous avons rédigé et versionné un protocole (`docs/phase3_protocol.md`) qui fixe les expériences, les métriques, les hyperparamètres et la règle de sélection. Il n'a plus été modifié ensuite, afin d'éviter d'adapter les critères aux résultats."),
  ...table([
    ["Expérience", "Question", "Runs"],
    ["E1 Comparaison", "Quel modèle à 100 % des données ? (CNN, ResNet50 ft, MobileNetV2 ft)", "6 nouveaux + 3"],
    ["E2 Ablation", "Que vaut le préentraînement ? (MobileNetV2 depuis zéro, sondes linéaires)", "9"],
    ["E3 Efficacité en données", "Performance avec 10, 25 et 50 % du train", "27"],
    ["E4 Coût", "Paramètres, calcul, taille, latence CPU et GPU", "0 (mesures)"],
    ["E5 Robustesse", "Luminosité, contraste, bruit, flou, JPEG (complémentaire)", "0 (mesures)"],
  ], [4, 9.4, 2.8], { align: ["l", "l", "r"], caption: "Expériences du protocole, 3 graines par configuration (42, 123, 2026)." }),
  H3("Métriques"),
  P("Nous rapportons l'accuracy, le F1 macro et le nombre d'erreurs, mais **avec 270 images une erreur vaut 0,37 point** et plusieurs modèles atteignent 0 erreur : l'accuracy ne suffit pas à départager. La **NLL** (log-vraisemblance négative) est donc le critère de qualité : elle pénalise une bonne réponse donnée avec hésitation et, surtout, une erreur donnée avec assurance. Le score de Brier et l'ECE sont rapportés à titre descriptif."),
  H3("Règle de sélection du modèle par défaut"),
  P("Les candidats sont les trois modèles d'E1. La règle comporte quatre étapes :"),
  ...numbered([
    "**Éligibilité** : nombre moyen d'erreurs au plus égal au minimum des candidats plus 2, et rappel moyen de chaque classe ≥ 0,95.",
    "**Comparaison appariée des NLL** : A est « nettement meilleur » que B si la différence de NLL est négative **pour les trois graines** et si l'intervalle de confiance à 95 % d'un bootstrap apparié sur les images (10 000 tirages) exclut 0. La première condition capte la variabilité de l'entraînement, la seconde celle des images.",
    "**Non-domination** : on retire tout candidat nettement battu par un autre.",
    "**Coût** : parmi les restants, la plus faible latence CPU médiane (batch 1, 4 threads) ; si l'écart est inférieur à 5 %, le fichier le plus petit.",
  ]),
  H3("Usage de la validation et du test"),
  P("La validation sert à choisir le checkpoint, à piloter l'entraînement et à comparer les modèles : ses résultats sont donc **biaisés à la hausse** et ne mesurent pas la généralisation. Le test (270 images) reste verrouillé et n'est utilisé qu'**une seule fois**, après le gel de toutes les décisions, par un script qui vérifie ce gel et refuse une seconde exécution (`docs/phase_final_protocol.md`)."),
  H2("4.5 Interprétabilité : Grad-CAM"),
  P("Grad-CAM calcule, pour la classe c, un poids αₖ égal à la moyenne spatiale du gradient du logit de c par rapport à la carte de caractéristiques Aₖ de la dernière couche convolutive, puis la carte ReLU(Σₖ αₖ Aₖ), interpolée à 200 × 200. Nous avons vérifié l'implémentation par deux tests : avec une tête « GAP + linéaire », Grad-CAM se réduit exactement à CAM (αₖ = w_ck / (h·w)), ce que le test confirme à 1e-5 près ; et les cartes d'un modèle entraîné sont décorrélées de celles du même réseau à poids aléatoires (test de randomisation d'Adebayo et al.). L'évaluation quantitative mesure la part de l'énergie de la carte située dans les boîtes NEU-DET, comparée à la surface de ces boîtes (score d'une carte uniforme)."),
  H2("4.6 Architecture logicielle"),
  P("**Localisation des défauts.** Le classifieur n'a été entraîné qu'avec des étiquettes d'image, sans boîtes. Nous en déduisons une **localisation faiblement supervisée**, selon la procédure de CAM [12] : la carte Grad-CAM est seuillée à 0,5 fois son maximum (seuil fixé a priori), les régions connexes sont extraites, et chacune donne un cadre. La qualité des cadres est mesurée sur la validation par rapport aux boîtes NEU-DET, avec trois indicateurs : le *pointing game* (le maximum de la carte tombe-t-il dans une boîte annotée ?), le recouvrement entre l'union des cadres et l'union des boîtes, et le CorLoc (part des images dont le cadre principal atteint un IoU d'au moins 0,5)."),
  P("Le moteur est un paquet Python (`ivai`) : données, modèles, entraînement, évaluation, interprétabilité et un **prédicteur partagé** utilisé à la fois par les scripts, l'API et `app.py`, ce qui garantit le même prétraitement qu'à l'entraînement. L'API FastAPI enregistre chaque inspection dans une base SQLite (PostgreSQL par simple changement d'URL) ; l'interface React + TypeScript permet l'envoi d'images, l'affichage des probabilités et de Grad-CAM, et la revue par l'opérateur. Une caméra peut être utilisée depuis l'interface (capture) ou en continu avec `app.py camera`, et l'historique s'exporte en rapport de contrôle qualité (page imprimable ou CSV)."),
  ...figure("livrables/figures/diagram_architecture.png", 15.5, "Architecture de l'application."),
];

// ---------------------------------------------------------------- 5. Results
const e1rows = ["custom_cnn", "resnet50_ft", "mobilenetv2_ft"].map((e) => [NAME[e], `${fr(S[e].acc, 4)} ± ${fr(S[e].acc_sd, 4)}`, errs(e), small(S[e].nll, 4), small(S[e].brier, 4), fr(S[e].min_recall, 3)]);
const pairRows = (P_) => Object.entries(P_).map(([k, v]) => {
  const [a, b] = k.split(" vs ");
  const verdict = { A_better: `${NAME[a]} nettement meilleur`, B_better: `${NAME[b]} nettement meilleur`, close: "proches" }[v.verdict];
  return [`${NAME[a]} / ${NAME[b]}`, v.d_s.map((x) => (x >= 0 ? "+" : "") + fr(x, 4)).join(" ; "), `[${fr(v.ci[0], 4)} ; ${fr(v.ci[1], 4)}]`, verdict];
});
const e3 = data.e3;
const e3rows = [0, 1, 2, 3].map((i) => [["10 % (126 images)", "25 % (312)", "50 % (630)", "100 % (1 260)"][i],
  ...["custom_cnn", "resnet50_ft", "mobilenetv2_ft"].map((m) => `${fr(e3[m].mean.accuracy[i], 4)} (${fr(e3[m].mean.nll[i], 4)})`)]);
const COND = [["brightness@0.6", "Luminosité × 0,6"], ["brightness@1.4", "Luminosité × 1,4"], ["contrast@0.6", "Contraste × 0,6"], ["contrast@1.4", "Contraste × 1,4"],
  ["gaussian_noise@0.02", "Bruit gaussien σ = 0,02"], ["gaussian_noise@0.05", "Bruit gaussien σ = 0,05"], ["gaussian_blur@1.0", "Flou gaussien σ = 1"],
  ["gaussian_blur@2.0", "Flou gaussien σ = 2"], ["jpeg@50", "JPEG qualité 50"], ["jpeg@20", "JPEG qualité 20"]];

const results = [
  H1("5. Résultats"),
  callout("Sauf mention contraire, toutes les valeurs de cette section sont mesurées sur la **validation** (270 images) et moyennées sur 3 graines (moyenne ± écart-type). Elles servent à comparer et à décider."),
  H2("5.1 CNN personnalisé (référence)"),
  P(`Le CNN atteint **${fr(S.custom_cnn.acc, 4)} ± ${fr(S.custom_cnn.acc_sd, 4)}** d'accuracy (${errs("custom_cnn")} erreurs selon la graine). La configuration à 30 époques plafonnait (meilleure époque = dernière pour 2 graines sur 3) : le passage à 60 époques, décidé sur la validation, a réduit la NLL de 0,040 à 0,025. Les courbes ci-dessous montrent une convergence régulière ; la perte de validation est inférieure à celle du train car ce dernier est évalué avec dropout et augmentations.`),
  ...figure(FIG("figures/custom_cnn/seed_42_curves.png"), 16, "CNN personnalisé, graine 42 : pertes et accuracies d'apprentissage et de validation (trait pointillé : époque retenue)."),
  P("Les 4 erreurs des 3 graines sont toutes des rayures prédites « inclusion ». L'image `scratches_44`, une rayure verticale très peu contrastée sur fond sombre, est mal classée par les six modèles CNN (30 et 60 époques) : c'est un cas réellement ambigu, que Grad-CAM permet d'expliquer (section 5.9). Les matrices de confusion et les courbes de tous les modèles figurent dans la fiche expérimentale."),
  H2("5.2 E1 : comparaison des trois architectures"),
  ...table([["Modèle", "Accuracy", "Erreurs / graine", "NLL", "Brier", "Rappel min."], ...e1rows],
    [4.8, 3.2, 2.5, 1.9, 1.9, 1.9], { align: ["l", "r", "c", "r", "r", "r"], highlight: new Set([3]), caption: "E1 : résultats de validation à 100 % du train (moyenne sur 3 graines)." }),
  P("Les deux modèles préentraînés ne font **aucune erreur** sur les trois graines. Leur NLL est environ cent fois plus faible que celle du CNN : ils ne sont pas seulement exacts, ils sont aussi beaucoup plus sûrs de leurs bonnes réponses. Le test de McNemar ne détecte aucune différence d'accuracy (p ≥ 0,5) : avec 0 à 2 erreurs sur 270 images, la résolution est insuffisante, ce qui justifie le recours à la NLL. Les modèles préentraînés convergent aussi beaucoup plus vite : meilleure époque vers 9 pour MobileNetV2, contre plus de 40 pour le CNN (courbes dans la fiche expérimentale)."),
  ...table([["Paire comparée", "d_s par graine (NLL A − B)", "IC 95 % bootstrap", "Verdict"], ...pairRows(pg)],
    [5.6, 4.2, 3.3, 3.1], { align: ["l", "c", "c", "l"], size: 17, caption: "E1 : comparaisons appariées des NLL (règle du protocole)." }),
  H2("5.3 Sélection du modèle par défaut"),
  P(`Étape 1 : les trois candidats sont éligibles (minimum d'erreurs moyen 0, rappels ≥ 0,97). Étape 2 : le CNN est nettement battu en NLL par les deux modèles préentraînés ; ResNet50 et MobileNetV2 sont proches (intervalle [${fr(pg["resnet50_ft vs mobilenetv2_ft"].ci[0], 4)} ; ${fr(pg["resnet50_ft vs mobilenetv2_ft"].ci[1], 4)}]). Étape 3 : restent ResNet50 et MobileNetV2. Étape 4 : latence CPU de ${fr(LAT.mobilenetv2_ft.cpu_fp32_b1, 1)} ms contre ${fr(LAT.resnet50_ft.cpu_fp32_b1, 1)} ms, soit un écart de ${Math.round(100 * (1 - LAT.mobilenetv2_ft.cpu_fp32_b1 / LAT.resnet50_ft.cpu_fp32_b1))} %.`),
  callout(`**Modèle par défaut : MobileNetV2 préentraîné et réentraîné en entier** (2,2 M de paramètres, ${fr(LAT.mobilenetv2_ft.mb, 1)} Mo, ${fr(LAT.mobilenetv2_ft.cpu_fp32_b1, 1)} ms par image sur CPU). Le checkpoint déployé est celui de la graine 42, choisi a priori.`),
  P("Le CNN personnalisé reste 18 % plus rapide sur CPU et six fois plus léger ; mais la règle, fixée avant les résultats, place la qualité probabiliste avant le coût, et l'écart de NLL est net et répété sur les trois graines."),
  ...figure(FIG("comparison/phase3/cost_vs_nll.png"), 13, "Coût (latence CPU) contre qualité probabiliste (NLL) ; la taille du point est proportionnelle à la taille du modèle."),
  H2("5.4 E2 : ablation du préentraînement"),
  ...table([["Paire comparée", "d_s par graine (NLL A − B)", "IC 95 % bootstrap", "Verdict"], ...pairRows(data.pairwise_e2)],
    [5.6, 4.2, 3.3, 3.1], { align: ["l", "c", "c", "l"], size: 17, caption: "E2 : effet du préentraînement et du fine-tuning complet." }),
  P(`MobileNetV2 depuis zéro atteint presque la même accuracy (${fr(S.mobilenetv2_scratch.acc, 4)}) mais avec une NLL ${Math.round(S.mobilenetv2_scratch.nll / S.mobilenetv2_ft.nll)} fois plus élevée et une convergence plus lente (meilleure époque vers 40, contre 9). Le préentraînement ImageNet aide donc nettement, même sur des images en niveaux de gris très éloignées d'ImageNet. Une simple sonde linéaire sur ResNet50 fait déjà 0 erreur : les caractéristiques ImageNet sont très séparables pour ces défauts. Réentraîner tout le réseau améliore encore la confiance.`),
  H2("5.5 E3 : efficacité en données"),
  ...table([["Fraction du train", NAME.custom_cnn, NAME.resnet50_ft, NAME.mobilenetv2_ft], ...e3rows],
    [3.6, 4.2, 4.2, 4.2], { align: ["l", "c", "c", "c"], caption: "E3 : accuracy moyenne (NLL entre parenthèses) selon la fraction du train." }),
  ...figure(FIG("comparison/phase3/e3_learning_curves.png"), 16, "E3 : F1 macro et NLL en fonction de la fraction du train (moyenne ± écart-type sur 3 graines)."),
  P("Avec 10 % des images (21 par classe), MobileNetV2 préentraîné fait mieux que le CNN personnalisé entraîné sur 100 %. Le CNN plafonne dès 25 % : il est limité par sa capacité plutôt que par le volume de données. Pour une usine qui dispose de peu d'images annotées, le transfert est donc particulièrement intéressant."),
  H2("5.6 E4 : coût de déploiement"),
  ...table([["Modèle", "CPU batch 1", "CPU batch 32", "GPU batch 1", "GPU AMP batch 32", "Débit CPU"],
    ...["custom_cnn", "resnet50_ft", "mobilenetv2_ft"].map((e) => [NAME[e], `${fr(LAT[e].cpu_fp32_b1, 1)} ms`, `${int(Math.round(LAT[e].cpu_fp32_b32))} ms`,
      `${fr(LAT[e].cuda_fp32_b1, 1)} ms`, `${fr(LAT[e].cuda_amp_b32, 1)} ms`, `${Math.round(1000 / LAT[e].cpu_fp32_b1)} img/s`])],
    [4.6, 2.3, 2.4, 2.3, 2.6, 2], { align: ["l", "r", "r", "r", "r", "r"], caption: `E4 : latence médiane (3 répétitions en ordre alterné, sur secteur ; CPU ${data.bench_env.cpu_threads_used} threads fp32, GPU ${data.bench_env.gpu}).` }),
  P("MobileNetV2 effectue moins d'opérations que le CNN personnalisé (0,26 contre 0,56 GMAC) mais reste un peu plus lent au batch 1 sur CPU : ses convolutions séparables sont moins efficaces par opération. Au batch 32, il devient le plus rapide. Avec environ 26 ms par image, il permet d'inspecter près de 40 images par seconde sur un poste sans GPU, ce qui suffit largement pour une ligne d'inspection."),
  H2("5.7 E5 : robustesse aux perturbations"),
  ...table([["Perturbation (validation)", "CNN", "ResNet50 ft", "MobileNetV2 ft"],
    ["Aucune (référence)", ...["custom_cnn", "resnet50_ft", "mobilenetv2_ft"].map((e) => fr(R[e].clean, 3))],
    ...COND.map(([k, lab]) => [lab, ...["custom_cnn", "resnet50_ft", "mobilenetv2_ft"].map((e) => fr(R[e][k], 3))])],
    [6, 3.2, 3.4, 3.6], { align: ["l", "r", "r", "r"], caption: "E5 : accuracy moyenne sous perturbation (niveaux hors de la plage d'augmentation)." }),
  P("Les modèles préentraînés résistent nettement mieux aux variations photométriques et au bruit (0,93 à 0,95 contre 0,70 à σ = 0,02). En revanche, **les trois modèles s'effondrent sous le flou** (0,30 à 0,61 à σ = 2) : ils s'appuient sur la texture fine. En production, la mise au point et la vitesse de défilement devront être maîtrisées, ou le flou ajouté aux augmentations dans un nouveau protocole."),
  H2("5.8 Calibration"),
  P(`L'ECE vaut ${fr(S.custom_cnn.ece, 4)} pour le CNN et ${fr(S.resnet50_ft.ece, 4)} à ${fr(S.mobilenetv2_ft.ece, 4)} pour les modèles préentraînés. Mais avec 270 images et des confiances presque toutes supérieures à 0,99, la plupart des 15 intervalles de l'ECE sont vides et ces valeurs restent dans le bruit d'un modèle parfaitement calibré : nous ne tirons pas de conclusion fine de l'ECE, et aucune recalibration n'a été appliquée (elle exigerait un jeu distinct de la validation).`),
  H2("5.9 Interprétabilité Grad-CAM"),
  ...table([["Modèle", "Énergie dans les boîtes", "Surface des boîtes", "Images au-dessus"],
    ...["custom_cnn", "resnet50_ft", "mobilenetv2_ft"].map((e) => [NAME[e], fr(CAM[e].mean_energy_in_boxes, 3), fr(CAM[e].mean_box_area, 3), pct(CAM[e].share_above_area, 1)])],
    [5.2, 3.8, 3.4, 3.8], { align: ["l", "r", "r", "r"], caption: "Pointing game par énergie (classe vraie, validation)." }),
  P("Pour les trois modèles, les cartes se concentrent plus que le hasard sur les défauts annotés, pour 88 à 96 % des images. L'écart reste modéré : les défauts texturés couvrent une grande partie de l'image, la carte 7 × 7 des modèles préentraînés déborde des défauts fins, et les boîtes ne sont pas exhaustives. Le CNN personnalisé localise mieux les rayures (0,48 contre 0,28 à 0,30) grâce à sa carte plus fine (12 × 12)."),
  H3("Localisation des défauts"),
  ...table([["Modèle", "Pointing game", "Recouvrement (union)", "CorLoc (IoU ≥ 0,5)"],
    ...["custom_cnn", "resnet50_ft", "mobilenetv2_ft"].map((e) => [NAME[e], pct(LOC[e].pointing_game, 1), fr(LOC[e].union_iou, 3), pct(LOC[e].corloc_iou50, 1)]),
    ["Référence : hasard / image entière", pct(LOC.custom_cnn.pointing_game_chance, 1), fr(LOC.custom_cnn.baseline_whole_image.union_iou, 3), pct(LOC.custom_cnn.baseline_whole_image.corloc_iou50, 1)]],
    [5.6, 3.4, 3.8, 3.4], { align: ["l", "r", "r", "r"], caption: "Localisation par cadres Grad-CAM, validation (boîtes NEU-DET)." }),
  P(`Les modèles **pointent** bien le défaut : le maximum de la carte tombe dans une boîte annotée pour ${pct(LOC.mobilenetv2_ft.pointing_game, 0)} à ${pct(LOC.resnet50_ft.pointing_game, 0)} des images, contre ${pct(LOC.custom_cnn.pointing_game_chance, 0)} au hasard. En revanche, l'**étendue** des cadres reste approximative, à peine meilleure qu'un cadre couvrant toute l'image : la carte est grossière (7 × 7 pour les modèles préentraînés) et NEU-DET découpe souvent un même défaut en plusieurs petites boîtes. Cette localisation est donc présentée dans l'application comme **approximative** ; une localisation précise demanderait un modèle de détection entraîné sur les boîtes (perspective). Une comparaison des cartes des trois modèles, deux images par classe, est disponible dans « docs/phase6.md » (figure « gradcam_examples.png »).`),
  ...figure(FIG("explainability/localization/localization_examples.png"), 16, "Cadres déduits du Grad-CAM (blanc, pointillés) et boîtes NEU-DET (vert), MobileNetV2, validation."),
  ...figure(FIG("explainability/phase6/gradcam_errors.png"), 15.5, "L'image ambiguë `scratches_44` : le CNN regarde bien la rayure mais la classe en inclusion ; les modèles préentraînés la classent correctement."),
  H2("5.10 Application"),
  P("L'application a été testée de bout en bout avec le modèle par défaut, sur des images de validation. Les captures suivantes montrent les principaux écrans."),
  ...figure("livrables/figures/screens/02_inspection_en_attente.png", 15.5, "Inspection d'une image : Grad-CAM superposé (opacité réglable, classe expliquée au choix), probabilités, et formulaire de revue ; le statut reste « en attente » tant que l'opérateur n'a pas statué."),
  ...figure("livrables/figures/screens/04_historique.png", 15, "Historique : indicateurs, répartition des défauts prédits, inspections avec statut ; une classe corrigée par l'opérateur est signalée."),
  ...figure("livrables/figures/screens/08_rapport_qualite.png", 13, "Rapport de contrôle qualité généré par l'application (page imprimable, aussi exportable en CSV) : indicateurs, défauts prédits et confirmés, corrections de l'opérateur, détail des inspections."),
  ...figure("livrables/figures/screens/07_camera.png", 11, "Mode caméra de `app.py` : zone de visée, classe prédite, confiance, Grad-CAM et cadre de localisation, FPS et latence."),
  P("Le script `app.py` fournit l'inférence temps réel en ligne de commande : une image, un dossier entier (export CSV) la **surveillance d'un dossier** dans lequel un système d'acquisition dépose les images de la ligne, ou une **caméra en direct** (figure ci-dessus). Sur CPU (4 threads), la latence médiane mesurée de bout en bout, décodage compris, est d'environ 40 ms par image."),
  ...code([
    "> python app.py image scratches_44.jpg --gradcam sortie/",
    "scratches_44.jpg      scratches        97.37 %     43.2 ms",
    "    scratches         97.37 %",
    "    inclusion          2.08 %",
    "    pitted_surface     0.27 %   ...",
    "> python app.py watch dossier_ligne/      # images déposées pendant l'exécution",
    "crazing_105.jpg       crazing         100.00 %     76.8 ms",
    "inclusion_116.jpg     inclusion       100.00 %     26.3 ms",
    "> python app.py camera                     # caméra : q quitter, g Grad-CAM, s capture",
  ]),
];

// ---- 5.11 final test
function testSection() {
  const out = [H2("5.11 Évaluation finale sur le jeu de test")];
  if (!TEST) {
    out.push(callout("**Évaluation finale en attente d'exécution.** Le protocole et le script sont gelés et commités ; l'évaluation n'a pas encore été lancée. Elle s'exécute une seule fois avec `python scripts/evaluate_test.py --confirm-final-evaluation`, puis ce rapport est régénéré automatiquement avec les résultats (`livrables/src/build_all.ps1`)."));
    out.push(P("Les chiffres de validation ci-dessus ne doivent donc pas être présentés comme la performance attendue en production. Avec n = 270, un modèle sans erreur aurait un taux d'erreur compris entre 0 et 1,36 % (intervalle de Clopper-Pearson à 95 %)."));
    return out;
  }
  const T = TEST, dep = T.deployed_model, sm = T.summary;
  out.push(P(`L'évaluation unique a été réalisée sur les 270 images de test (commit ${T.freeze.git_commit.slice(0, 7)}), pour **tous** les modèles gelés. Le modèle déployé (MobileNetV2 ft, graine 42) obtient **${fr(dep.accuracy, 4)}** d'accuracy (${dep.n_errors} erreur(s)), avec un intervalle de confiance à 95 % du taux d'erreur de [${fr(dep.error_rate_ci95[0], 4)} ; ${fr(dep.error_rate_ci95[1], 4)}].`));
  out.push(...table([["Modèle", "Accuracy test", "Erreurs / graine", "NLL test", "Accuracy val."],
    ...Object.keys(NAME).map((e) => [NAME[e], `${fr(sm[e].accuracy.mean, 4)} ± ${fr(sm[e].accuracy.std, 4)}`, sm[e].n_errors.per_seed.map((v) => Math.round(v)).join(" / "), fr(sm[e].nll.mean, 4), fr(sm[e].val_accuracy.mean, 4)])],
    [5, 3.4, 2.8, 2.3, 2.7], { align: ["l", "r", "c", "r", "r"], caption: "Évaluation finale unique sur le test (moyenne sur 3 graines)." }));
  if (require("fs").existsSync(path.join(L.ROOT, "ai-engine/reports/test_evaluation/final/confusion_deployed.png")))
    out.push(...figure("ai-engine/reports/test_evaluation/final/confusion_deployed.png", 9.5, "Matrice de confusion du modèle déployé sur le test."));
  // interpretation computed from the results (no hand-typed numbers)
  const gap = Object.keys(NAME).map((e) => sm[e].val_accuracy.mean - sm[e].accuracy.mean);
  const meanGap = gap.reduce((a, b) => a + b, 0) / gap.length;
  const rn = sm.resnet50_ft.nll.mean, mn = sm.mobilenetv2_ft.nll.mean, cn = sm.custom_cnn.nll.mean;
  const worstE3 = Object.keys(sm).filter((e) => e.includes("_f0")).map((e) => [e, Math.max(...sm[e].n_errors.per_seed)]).sort((a, b) => b[1] - a[1])[0];
  out.push(H3("Lecture des résultats"));
  out.push(...bullets([
    `**Les conclusions de la validation se confirment.** Les deux modèles préentraînés réentraînés en entier ne font aucune erreur sur les trois graines ; le CNN personnalisé obtient ${fr(sm.custom_cnn.accuracy.mean, 4)}, comme en validation. L'écart moyen entre validation et test, sur les six configurations à 100 %, est de ${fr(100 * meanGap, 2)} point : le biais de sélection est faible sur ce dataset.`,
    `**L'écart de qualité probabiliste persiste** : NLL de ${fr(cn, 4)} pour le CNN contre ${fr(rn, 4)} (ResNet50) et ${fr(mn, 4)} (MobileNetV2).`,
    `**Point à signaler honnêtement :** sur le test, la NLL de ResNet50 est ${rn < mn ? "plus faible" : "plus élevée"} que celle de MobileNetV2, alors que les deux étaient jugés proches en validation. Les deux restent sans erreur et très loin du CNN. Conformément au protocole, le choix de MobileNetV2, fondé sur la latence, n'est pas revu.`,
    `**Avec peu de données, la variabilité augmente** : jusqu'à ${worstE3[1]} erreurs pour une graine (${NAME[worstE3[0].slice(0, -5)]}, ${Number(worstE3[0].slice(-3))} % du train). Trois graines sont un minimum pour ces régimes.`,
    "Ces chiffres estiment la performance **sur NEU-CLS** ; ils ne garantissent pas la performance sur une autre ligne de production.",
  ]));
  out.push(P("Conformément au protocole, aucune décision n'a été revue après cette évaluation, et tous les résultats sont rapportés."));
  return out;
}

// ---------------------------------------------------------------- 6-9
const discussion = [
  H1("6. Discussion"),
  H2("6.1 Ce que montrent les expériences"),
  P("Sur NEU-CLS, l'accuracy sature : un CNN de 390 000 paramètres atteint 99,5 % et les modèles préentraînés 100 % sur la validation. **La différence entre modèles se joue sur la qualité des probabilités, l'efficacité en données, la robustesse et le coût.** Sur ces axes, le préentraînement ImageNet apporte un gain net et répété : NLL cent fois plus faible, convergence en une dizaine d'époques au lieu de quarante, très bonnes performances avec 10 % des données, meilleure résistance au bruit et aux variations d'éclairage."),
  P("Ces résultats confirment, sur des images industrielles en niveaux de gris, les observations de Yosinski et al. [9] et Kornblith et al. [10] : les caractéristiques génériques d'ImageNet (bords, textures) restent très utiles hors de leur domaine d'origine, et le fine-tuning complet fait mieux que la sonde linéaire. Ils nuancent He et al. [11] dans notre régime de petites données : MobileNetV2 depuis zéro atteint presque la même accuracy, mais avec des probabilités nettement moins fiables."),
  H2("6.2 Pourquoi MobileNetV2 plutôt que ResNet50 ou le CNN"),
  P("ResNet50 et MobileNetV2 sont indiscernables en qualité sur ce jeu de validation ; MobileNetV2 est quatre fois plus rapide sur CPU et dix fois plus léger. Le CNN personnalisé, plus rapide encore, perd sur la qualité probabiliste et sur la robustesse. Dans un contexte industriel où une erreur assurée est plus coûteuse qu'une hésitation, ce choix est cohérent avec la priorité donnée à la NLL."),
  H2("6.3 Apport de la démarche"),
  P("Le gel du protocole avant les résultats, l'appariement des comparaisons et le verrouillage du test évitent les pièges classiques : choisir après coup la métrique favorable, sur-interpréter une différence d'une image, ou estimer la performance sur des données qui ont servi à décider. La reproductibilité au bit près rend chaque chiffre vérifiable. Grad-CAM, vérifié par des tests et évalué quantitativement, transforme une boîte noire en un outil dont l'opérateur peut comprendre les réponses, y compris les erreurs (cas `scratches_44`)."),
  H1("7. Limites", false),
  ...bullets([
    "**Résolution statistique** : 270 images de validation et de test ; une erreur vaut 0,37 point, et une différence de 1 ou 2 images n'est pas interprétable. Trois graines donnent une indication de variabilité, pas un intervalle de confiance au sens strict.",
    "**Biais de sélection** : la validation a servi à choisir les checkpoints, le nombre d'époques et le modèle ; ses chiffres sont optimistes.",
    "**Domaine de validité** : NEU-CLS est un dataset de laboratoire (une seule source, images 200 × 200, six classes, toujours un défaut, pas de classe « déformation » alors que le sujet en cite). Le modèle ne sait pas répondre « pas de défaut » ou « défaut inconnu » ; une image hors domaine recevra quand même l'une des six classes.",
    "**Robustesse** : forte sensibilité au flou ; les conditions d'acquisition devront être contrôlées.",
    "**Calibration** : trop peu d'erreurs pour évaluer finement la calibration ; aucune recalibration n'a été appliquée.",
    "**Interprétabilité et localisation** : Grad-CAM indique des zones qui augmentent un score, pas un raisonnement ; la carte 7 × 7 est grossière, si bien que les cadres de localisation pointent le défaut mais restent approximatifs.",
    "**Caméra** : les images d'une webcam diffèrent des conditions de NEU-CLS (éclairage, échelle, matériau) ; les prédictions y sont indicatives.",
    "**Application** : pas d'authentification des opérateurs, SQLite par défaut, pas de conteneur Docker (Docker n'était pas disponible sur la machine de développement).",
  ]),
  H1("8. Éthique et responsabilité", false),
  H2("8.1 L'humain reste décisionnaire"),
  P("Le système est conçu comme une **aide à la décision**. L'application distingue la prédiction, enregistrée telle quelle et jamais modifiée, et le statut de conformité, que seul un opérateur peut fixer. Une décision est horodatée, attribuée à un opérateur et ne peut pas être écrasée, ce qui assure la traçabilité en cas de litige. Le taux d'accord entre l'opérateur et le modèle est suivi, ce qui permet de détecter une dérive."),
  H2("8.2 Transparence et confiance appropriée"),
  P("L'interface affiche toutes les probabilités, pas seulement la classe gagnante, et la carte Grad-CAM de n'importe quelle classe : l'opérateur peut ainsi juger une hésitation. Un avertissement apparaît lorsque l'image ne respecte pas les conditions de validation (taille différente de 200 × 200). Il faut toutefois rester vigilant face au **biais d'automatisation** : un modèle presque toujours juste incite à valider sans regarder. La formation des opérateurs et des contrôles par échantillonnage restent nécessaires."),
  H2("8.3 Impact sur le travail et responsabilité"),
  P("L'automatisation de l'inspection peut réduire la pénibilité d'une tâche répétitive, mais elle modifie le rôle des opérateurs. Elle doit s'accompagner d'une concertation et d'une formation. En cas d'erreur, la responsabilité ne peut pas être reportée sur le modèle : elle relève de l'organisation qui le déploie, d'où l'importance de la traçabilité, de la documentation des limites et d'une validation sur les données réelles de l'usine avant toute mise en service. Selon l'usage final (par exemple des pièces de sécurité), le cadre européen sur l'intelligence artificielle [22] peut imposer des exigences supplémentaires de gestion des risques et de supervision humaine."),
  H2("8.4 Données et intégrité scientifique"),
  P("Le dataset est public (licence CC BY 4.0) et ne contient aucune donnée personnelle ; ses auteurs sont cités. Les données personnelles de l'application se limitent au nom de l'opérateur. Sur le plan scientifique, tous les résultats sont rapportés, y compris défavorables (sensibilité au flou), et le jeu de test n'est utilisé qu'une fois, ce qui garantit une estimation honnête."),
  H1("9. Conclusion et perspectives", false),
  P("Nous avons construit une chaîne complète d'inspection visuelle, des données à l'application. Un CNN simple suffit à atteindre 99,5 % d'accuracy sur NEU-CLS, mais une comparaison rigoureuse montre que le préentraînement ImageNet apporte des probabilités beaucoup plus fiables, une forte efficacité en données et une meilleure robustesse. Selon une règle fixée à l'avance, **MobileNetV2 réentraîné en entier** offre le meilleur compromis entre qualité et coût, avec environ 26 ms par image sur CPU. Grad-CAM, vérifié et évalué, rend ses réponses interprétables, et l'application garde l'opérateur au centre de la décision." + (TEST ? ` Sur le jeu de test, évalué une seule fois, le modèle déployé atteint ${fr(TEST.deployed_model.accuracy, 4)} d'accuracy (${TEST.deployed_model.n_errors} erreur(s) sur 270).` : "")),
  P("**Perspectives :**"),
  ...bullets([
    "valider le modèle sur des images réelles de l'usine visée, avec un nouveau protocole et un jeu de test indépendant ;",
    "ajouter une classe « pas de défaut » et une détection d'images hors domaine (rejet en cas d'incertitude) ;",
    "renforcer la robustesse au flou (augmentations, contrôle de la mise au point) ;",
    "obtenir une localisation précise avec un modèle de détection (par exemple YOLO ou Faster R-CNN) entraîné sur les boîtes NEU-DET ;",
    "industrialiser l'application : authentification, PostgreSQL, conteneurs Docker, supervision des dérives.",
  ]),
];

// ---------------------------------------------------------------- references + annex
const refs = [
  "K. Song, Y. Yan. A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects. Applied Surface Science, 285:858-864, 2013.",
  "Y. He, K. Song, Q. Meng, Y. Yan. An end-to-end steel surface defect detection approach via fusing multiple hierarchical features. IEEE Transactions on Instrumentation and Measurement, 69(4):1493-1504, 2020.",
  "Y. Bao, K. Song, J. Liu, Y. Wang, Y. Yan, H. Yu, X. Li. Triplet-graph reasoning network for few-shot metal generic surface defect segmentation. IEEE Transactions on Instrumentation and Measurement, 70, 2021.",
  "K. He, X. Zhang, S. Ren, J. Sun. Deep residual learning for image recognition. CVPR, 2016.",
  "M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, L.-C. Chen. MobileNetV2: Inverted residuals and linear bottlenecks. CVPR, 2018.",
  "S. Ioffe, C. Szegedy. Batch normalization: Accelerating deep network training by reducing internal covariate shift. ICML, 2015.",
  "D. P. Kingma, J. Ba. Adam: A method for stochastic optimization. ICLR, 2015.",
  "J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, L. Fei-Fei. ImageNet: A large-scale hierarchical image database. CVPR, 2009.",
  "J. Yosinski, J. Clune, Y. Bengio, H. Lipson. How transferable are features in deep neural networks? NeurIPS, 2014.",
  "S. Kornblith, J. Shlens, Q. V. Le. Do better ImageNet models transfer better? CVPR, 2019.",
  "K. He, R. Girshick, P. Dollár. Rethinking ImageNet pre-training. ICCV, 2019.",
  "B. Zhou, A. Khosla, A. Lapedriza, A. Oliva, A. Torralba. Learning deep features for discriminative localization. CVPR, 2016.",
  "R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, D. Batra. Grad-CAM: Visual explanations from deep networks via gradient-based localization. ICCV, 2017.",
  "J. Adebayo, J. Gilmer, M. Muelly, I. Goodfellow, M. Hardt, B. Kim. Sanity checks for saliency maps. NeurIPS, 2018.",
  "H. Wang, Z. Wang, M. Du, F. Yang, Z. Zhang, S. Ding, P. Mardziel, X. Hu. Score-CAM: Score-weighted visual explanations for convolutional neural networks. CVPR Workshops, 2020.",
  "C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger. On calibration of modern neural networks. ICML, 2017.",
  "M. P. Naeini, G. Cooper, M. Hauskrecht. Obtaining well calibrated probabilities using Bayesian binning. AAAI, 2015.",
  "G. W. Brier. Verification of forecasts expressed in terms of probability. Monthly Weather Review, 78(1):1-3, 1950.",
  "Q. McNemar. Note on the sampling error of the difference between correlated proportions or percentages. Psychometrika, 12(2):153-157, 1947.",
  "B. Efron, R. J. Tibshirani. An Introduction to the Bootstrap. Chapman & Hall, 1993.",
  "D. Hendrycks, T. Dietterich. Benchmarking neural network robustness to common corruptions and perturbations. ICLR, 2019.",
  "Règlement (UE) 2024/1689 du Parlement européen et du Conseil établissant des règles harmonisées concernant l'intelligence artificielle, 2024.",
];
const references = [
  H1("Références"),
  ...refs.map((r, i) => new d.Paragraph({ spacing: { after: 90, line: 264 }, indent: { left: 520, hanging: 520 },
    children: [new d.TextRun({ text: `[${i + 1}]\t`, bold: true, size: 20 }), ...L.runs(r, { size: 20 })], tabStops: [{ type: d.TabStopType.LEFT, position: 520 }] })),
];

const annex = [
  H1("Annexe A - Reproduire les résultats"),
  P("Toutes les commandes se lancent depuis la racine du dépôt, environnement virtuel activé (Python 3.12, PyTorch 2.14.1). Les entraînements doivent tourner sur secteur ; le mode déterministe garantit des résultats identiques au bit près sur la même configuration matérielle."),
  ...code([
    "pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130",
    "pip install -r requirements.txt ; pip install -e ai-engine",
    "cd ai-engine",
    "python scripts/download_data.py          # NEU-CLS + vérification MD5",
    "python scripts/prepare_splits.py         # index, doublons, split 70/15/15",
    "python scripts/verify_splits.py          # 8 contrôles anti-fuite",
    "python scripts/download_weights.py       # poids ImageNet (SHA-256)",
    "python scripts/train.py --config configs/mobilenetv2_ft.yaml --seed 42",
    "python scripts/compare_models.py         # comparaisons appariées + sélection",
    "python scripts/benchmark_models.py       # E4 (sur secteur)",
    "python scripts/evaluate_robustness.py    # E5",
    "python scripts/explain_models.py         # Grad-CAM + pointing game",
    "python -m pytest                         # 150 tests du moteur",
    "cd ..",
    "python app.py image chemin/image.jpg --gradcam sortie/",
    "python app.py camera                     # caméra en temps réel",
    "python app.py serve                      # API sur http://localhost:8000",
    "cd frontend ; npm install ; npm run dev  # interface sur http://localhost:5173",
  ]),
  H1("Annexe B - Organisation du dépôt et tests", false),
  ...table([
    ["Élément", "Contenu"],
    ["`ai-engine/ivai/`", "paquet Python : données, modèles, entraînement, évaluation, Grad-CAM, prédicteur"],
    ["`ai-engine/scripts/`", "téléchargement, préparation, entraînement, comparaison, benchmark, évaluation finale"],
    ["`ai-engine/configs/`", "une configuration YAML par modèle"],
    ["`ai-engine/reports/`", "résultats versionnés : runs, comparaisons, figures"],
    ["`ai-engine/notebooks/01_eda.ipynb`", "analyse exploratoire"],
    ["`backend/`, `frontend/`", "API FastAPI et interface React + TypeScript"],
    ["`app.py`", "inférence temps réel en ligne de commande"],
    ["`docs/`", "documentation de chaque phase et protocoles gelés"],
    ["`livrables/`", "rapport, présentation, fiche expérimentale et leurs générateurs"],
  ], [5.2, 11], { caption: "Organisation du dépôt." }),
  ...table([
    ["Suite de tests", "Nombre", "Exemples de vérifications"],
    ["Moteur IA (pytest)", "150", "absence de fuite, 389 862 paramètres, déterminisme, sous-ensembles emboîtés, métriques recalculées à la main, équivalence Grad-CAM / CAM, cadres de localisation"],
    ["API et app.py (pytest)", "11", "la prédiction ne fixe jamais le statut, décisions non écrasables, images invalides refusées, localisation, rapports, mode caméra sur vidéo"],
    ["Interface (vitest)", "8", "séparation prédiction / statut, revue opérateur, avertissements, cadres de localisation, caméra indisponible"],
  ], [3.8, 1.8, 10.6], { align: ["l", "r", "l"], caption: "Tests automatiques." }),
];

// ---------------------------------------------------------------- assemble
const doc = new d.Document({
  creator: TEAM, title: "Industrial Vision AI - Rapport", description: "Rapport du projet de Deep Learning",
  styles: L.styles, numbering: L.numbering, features: { updateFields: true },
  sections: [
    { properties: { page: L.A4 }, children: cover },
    { properties: { page: L.A4 }, headers: { default: L.header("Industrial Vision AI · Rapport") },
      footers: { default: L.footer(TEAM) },
      children: [...abstract, ...toc, ...intro, ...litt, ...dataSec, ...method, ...results, ...testSection(), ...discussion, ...references, ...annex] },
  ],
});
L.save(doc, path.join(L.ROOT, "livrables", "rapport", "Rapport_Industrial_Vision_AI_EL_JABRI_TEMMAR.docx"));
