// Oral presentation (15 min): node livrables/src/build_slides.js  (after export_data.py)
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const data = require("./build/data.json");

const ROOT = path.resolve(__dirname, "..", "..");
const S = data.summaries, LAT = data.latency, R = data.robustness, CAM = data.gradcam;
const TEAM = "EL JABRI Lamiae · TEMMAR Inass";
const fr = (v, dec = 1) => Number(v).toLocaleString("fr-FR", { minimumFractionDigits: dec, maximumFractionDigits: dec });
const img = (rel) => path.join(ROOT, rel);
const pngSize = (f) => { const b = fs.readFileSync(f); return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) }; };

const THEME = {
  name: "Industrial Vision AI", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1B2430", lt1: "FFFFFF", dk2: "0F1B2D", lt2: "F2F4F7", accent1: "E8590C", accent2: "3E6FA8", accent3: "6B7A8F",
    accent4: "17784A", accent5: "B42318", accent6: "A15C00", hlink: "3E6FA8", folHlink: "6B7A8F" },
};
const HEX = { ink: "1B2430", navy: "0F1B2D", steel: "6B7A8F", light: "F2F4F7", line: "D5DBE3", orange: "E8590C", blue: "3E6FA8", white: "FFFFFF", muted: "5A6676" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Industrial Vision AI";
pres.author = "EL JABRI Lamiae, TEMMAR Inass";
const C = pres.SchemeColor;

// ---- layouts
pres.defineSlideMaster({
  title: "CONTENT", background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontFace: "Cambria", fontSize: 30, bold: true, color: "0F1B2D", valign: "middle", margin: 0 }, text: "" } },
    { text: { text: TEAM + "  ·  Industrial Vision AI", options: { x: 0.6, y: 7.0, w: 8, h: 0.3, fontSize: 10, color: "6B7A8F", margin: 0 } } },
  ],
  slideNumber: { x: 12.2, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: "6B7A8F", align: "right" },
});
pres.defineSlideMaster({
  title: "DARK", background: { color: HEX.navy },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.3, w: 11.7, h: 1.4, fontFace: "Cambria", fontSize: 46, bold: true, color: "FFFFFF", align: "left", margin: 0 }, text: "" } }],
});

let objN = 0;
const name = (n) => `${n}_${++objN}`;
const text = (s, t, o) => s.addText(t, { isTextBox: true, margin: 0, fontSize: 16, color: "1B2430", objectName: name("text"), ...o });
const card = (s, x, y, w, h, fill = HEX.light) =>
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: fill }, line: { color: fill }, objectName: name("card") });
function picture(s, rel, x, y, maxW, maxH, alt) {
  const f = img(rel), { w, h } = pngSize(f);
  let pw = maxW, ph = (maxW * h) / w;
  if (ph > maxH) { ph = maxH; pw = (maxH * w) / h; }
  s.addImage({ path: f, x: x + (maxW - pw) / 2, y, w: pw, h: ph, altText: alt, objectName: name("img") });
  return { pw, ph };
}
const bulletList = (s, items, o) =>
  text(s, items.map((t, i) => ({ text: t, options: { bullet: { indent: 18 }, breakLine: i < items.length - 1, paraSpaceAfter: 8 } })), { valign: "top", ...o });
function stat(s, x, y, w, value, label, color = "E8590C") {
  text(s, value, { x, y, w, h: 0.85, fontFace: "Cambria", fontSize: 40, bold: true, color });
  text(s, label, { x, y: y + 0.85, w, h: 0.6, fontSize: 14, color: "6B7A8F", valign: "top" });
}
const content = (section, title) => { const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section }); s.addText(title, { placeholder: "title" }); return s; };

// ======================================================================= 1. title
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Introduction" });
s.addText("Industrial Vision AI", { placeholder: "title" });
text(s, "Inspection qualité intelligente des défauts de surface de l'acier", { x: 0.8, y: 3.7, w: 11.5, h: 0.6, fontSize: 24, color: "CADCFC" });
text(s, "CNN · apprentissage par transfert · Grad-CAM · application web", { x: 0.8, y: 4.3, w: 11.5, h: 0.5, fontSize: 18, color: "9FB0C8" });
text(s, TEAM, { x: 0.8, y: 5.7, w: 8, h: 0.5, fontSize: 20, bold: true, color: "FFFFFF" });
text(s, "Projet de Deep Learning · novembre 2026", { x: 0.8, y: 6.2, w: 8, h: 0.4, fontSize: 14, color: "9FB0C8" });
s.addShape(pres.shapes.OVAL, { x: 10.6, y: 5.5, w: 0.9, h: 0.9, fill: { color: HEX.orange }, line: { color: HEX.orange }, objectName: name("motif") });
s.addNotes("Bonjour. Nous présentons Industrial Vision AI : un système d'aide à l'inspection qualité qui classe automatiquement les défauts de surface de tôles d'acier, explique ses prédictions et s'intègre dans une application utilisable par un opérateur. Nous allons présenter les données, la méthode, les résultats, puis l'application et les limites.");

// ======================================================================= 2. problem
s = content("Introduction", "Le problème : une inspection visuelle répétitive et faillible");
stat(s, 0.6, 1.5, 3.6, "1 800", "images NEU-CLS, 200 × 200 px, niveaux de gris");
stat(s, 4.6, 1.5, 3.6, "6 classes", "craquelures, inclusions, taches, surface piquée, calamine, rayures");
stat(s, 8.6, 1.5, 4.1, "270", "images de test verrouillées jusqu'à la fin");
card(s, 0.6, 3.6, 12.1, 1.35, "FDECE2");
text(s, [{ text: "Principe directeur : ", options: { bold: true, color: HEX.orange } },
  { text: "le modèle fournit une prédiction ; la décision de conformité appartient toujours à un opérateur qualité." }],
  { x: 0.9, y: 3.75, w: 11.5, h: 1.05, fontSize: 20, valign: "middle" });
bulletList(s, ["Objectif 1 : classer les défauts sans fuite de données, avec une référence simple puis des modèles préentraînés",
  "Objectif 2 : comparer selon un protocole fixé avant les résultats (qualité, données, coût, robustesse)",
  "Objectif 3 : expliquer les prédictions (Grad-CAM) et livrer une application traçable"], { x: 0.6, y: 5.2, w: 12.1, h: 1.6, fontSize: 16 });
s.addNotes("Aujourd'hui, le contrôle des bandes d'acier reste souvent visuel : c'est répétitif, fatigant et dépendant de l'attention. Nous utilisons NEU-CLS : 1 800 images, six classes équilibrées. Point important : le modèle ne décide jamais de la conformité, il propose une prédiction que l'opérateur valide ou corrige. Nos trois objectifs : classer sans fuite, comparer rigoureusement, et livrer une application explicable.");

// ======================================================================= 3. data
pres.addSection({ title: "Données et méthode" });
s = content("Données et méthode", "Des données contrôlées avant tout entraînement");
picture(s, "ai-engine/reports/figures/fig02_samples_per_class.png", 0.5, 1.35, 6.4, 5.5, "Exemples d'images NEU-CLS par classe");
bulletList(s, [
  "Doublons détectés par pHash sur 8 rotations et symétries, puis corrélation des pixels : 2 paires, gardées dans le même sous-ensemble",
  "Split stratifié et groupé 70/15/15 : 1 260 / 270 / 270 images, reproductible au bit près",
  "8 contrôles anti-fuite automatiques ; le test est verrouillé dans le code",
  "Augmentations justifiées par l'analyse : flips, luminosité et contraste ± 20 %, pas de rotation de 90° (l'orientation des textures est informative)",
], { x: 7.3, y: 1.5, w: 5.4, h: 5.2, fontSize: 16 });
s.addNotes("Avant d'entraîner quoi que ce soit, nous avons sécurisé les données. Nous avons cherché les doublons, y compris tournés, et trouvé deux paires, gardées dans le même sous-ensemble pour éviter une fuite. Le découpage est stratifié, groupé et figé. Huit tests vérifient l'absence de fuite, et le jeu de test est verrouillé dans le code. Les augmentations viennent de l'analyse exploratoire : par exemple, pas de rotation à 90 degrés car la calamine est toujours horizontale.");

// ======================================================================= 4. pipeline
s = content("Données et méthode", "Une démarche en sept étapes, décidée sur la validation");
picture(s, "livrables/figures/diagram_pipeline.png", 0.5, 1.6, 12.3, 3.3, "Démarche du projet");
card(s, 0.6, 5.2, 5.9, 1.45);
text(s, [{ text: "Validation (270 images)\n", options: { bold: true, fontSize: 18 } }, { text: "choisir le checkpoint, comparer, décider" }], { x: 0.85, y: 5.3, w: 5.5, h: 1.25, fontSize: 16 });
card(s, 6.8, 5.2, 5.9, 1.45, "FDECE2");
text(s, [{ text: "Test (270 images)\n", options: { bold: true, fontSize: 18, color: HEX.orange } }, { text: "une seule mesure, après le gel de toutes les décisions" }], { x: 7.05, y: 5.3, w: 5.5, h: 1.25, fontSize: 16 });
s.addNotes("Voici la démarche. Toutes les décisions, du nombre d'époques au choix du modèle, sont prises sur la validation. Le test n'est utilisé qu'une seule fois, à la fin, par un script qui vérifie que tout est gelé et refuse une seconde exécution. Cela garantit une estimation honnête.");

// ======================================================================= 5. models
s = content("Données et méthode", "Trois architectures, du plus léger au plus profond");
const models = [
  ["CNN personnalisé", "4 blocs conv + GAP + dropout", LAT.custom_cnn, "Référence conçue couche par couche"],
  ["MobileNetV2", "convolutions séparables, ImageNet", LAT.mobilenetv2_ft, "Pensé pour l'embarqué"],
  ["ResNet50", "connexions résiduelles, ImageNet", LAT.resnet50_ft, "Référence profonde"],
];
models.forEach(([t, sub, m, note], i) => {
  const x = 0.6 + i * 4.1;
  card(s, x, 1.5, 3.8, 4.4);
  text(s, t, { x: x + 0.3, y: 1.7, w: 3.3, h: 0.5, fontFace: "Cambria", fontSize: 22, bold: true, color: "0F1B2D" });
  text(s, sub, { x: x + 0.3, y: 2.2, w: 3.3, h: 0.6, fontSize: 14, color: "6B7A8F", valign: "top" });
  text(s, `${fr(m.params / 1e6, m.params < 1e6 ? 2 : 1)} M`, { x: x + 0.3, y: 2.95, w: 3.3, h: 0.75, fontFace: "Cambria", fontSize: 36, bold: true, color: "E8590C" });
  text(s, "paramètres", { x: x + 0.3, y: 3.7, w: 3.3, h: 0.35, fontSize: 14, color: "6B7A8F" });
  text(s, [{ text: `${fr(m.gmac, 2)} GMAC · ${fr(m.mb, 1)} Mo\n` }, { text: `${fr(m.cpu_fp32_b1, 1)} ms par image (CPU)` }], { x: x + 0.3, y: 4.2, w: 3.3, h: 0.8, fontSize: 15 });
  text(s, note, { x: x + 0.3, y: 5.15, w: 3.3, h: 0.5, fontSize: 14, italic: true, color: "6B7A8F" });
});
text(s, "Variantes étudiées : fine-tuning complet, sonde linéaire (corps gelé), MobileNetV2 depuis zéro. Seule la dernière couche est remplacée (6 classes).", { x: 0.6, y: 6.15, w: 12.1, h: 0.6, fontSize: 15, color: "6B7A8F" });
s.addNotes("Nous comparons trois architectures. Le CNN personnalisé, notre référence de 390 000 paramètres. MobileNetV2, conçu pour l'embarqué. Et ResNet50, beaucoup plus profond, 23 millions de paramètres. Pour les modèles préentraînés sur ImageNet, nous ne remplaçons que la dernière couche, et nous testons trois variantes : réentraînement complet, sonde linéaire, et entraînement depuis zéro.");

// ======================================================================= 6. protocol
s = content("Données et méthode", "Un protocole écrit et gelé avant les résultats");
const exps = [["E1", "Comparaison à 100 % des données"], ["E2", "Ablation du préentraînement"], ["E3", "Efficacité en données (10, 25, 50 %)"], ["E4", "Coût : taille, calcul, latence"], ["E5", "Robustesse aux perturbations"]];
exps.forEach(([k, t], i) => {
  const y = 1.5 + i * 0.95;
  s.addShape(pres.shapes.OVAL, { x: 0.6, y, w: 0.7, h: 0.7, fill: { color: i < 4 ? HEX.navy : HEX.steel }, line: { color: i < 4 ? HEX.navy : HEX.steel }, objectName: name("dot") });
  text(s, k, { x: 0.6, y, w: 0.7, h: 0.7, align: "center", valign: "middle", bold: true, color: "FFFFFF", fontSize: 16 });
  text(s, t, { x: 1.5, y, w: 4.6, h: 0.7, valign: "middle", fontSize: 17 });
});
text(s, "42 entraînements · 3 graines · mode déterministe", { x: 0.6, y: 6.3, w: 5.6, h: 0.4, fontSize: 14, color: "6B7A8F" });
card(s, 6.6, 1.5, 6.1, 5.2);
text(s, "Règle de sélection du modèle par défaut", { x: 6.9, y: 1.65, w: 5.6, h: 0.5, fontFace: "Cambria", fontSize: 20, bold: true, color: "0F1B2D" });
const rule = ["Éligibilité : erreurs ≤ minimum + 2, rappel ≥ 0,95 par classe",
  "NLL appariée : meilleure sur les 3 graines ET intervalle bootstrap excluant 0",
  "Retirer les modèles nettement battus",
  "Départager par la latence CPU (batch 1, 4 threads)"];
rule.forEach((t, i) => {
  const y = 2.35 + i * 1.05;
  text(s, String(i + 1), { x: 6.9, y, w: 0.5, h: 0.6, fontFace: "Cambria", fontSize: 30, bold: true, color: "E8590C" });
  text(s, t, { x: 7.5, y, w: 4.95, h: 0.9, fontSize: 16, valign: "top" });
});
s.addNotes("Avant d'entraîner les modèles préentraînés, nous avons écrit et gelé un protocole : cinq expériences, trois graines chacune, 42 entraînements. Surtout, la règle de sélection est fixée à l'avance. Comme l'accuracy sature, le critère est la NLL, comparée de façon appariée : un modèle n'est déclaré meilleur que s'il gagne sur les trois graines et si l'intervalle bootstrap exclut zéro. En cas d'égalité, c'est la latence qui tranche.");

// ======================================================================= 7. E1 results
pres.addSection({ title: "Résultats" });
s = content("Résultats", "L'accuracy sature : la différence se joue sur la confiance");
const e1 = [["CNN personnalisé", "custom_cnn"], ["ResNet50 (ft)", "resnet50_ft"], ["MobileNetV2 (ft)", "mobilenetv2_ft"]];
e1.forEach(([t, k], i) => {
  const x = 0.6 + i * 4.1;
  card(s, x, 1.5, 3.8, 2.6, k === "mobilenetv2_ft" ? "FDECE2" : HEX.light);
  text(s, t, { x: x + 0.3, y: 1.65, w: 3.3, h: 0.45, fontSize: 18, bold: true, color: "0F1B2D" });
  text(s, `${fr(100 * S[k].acc, 2)} %`, { x: x + 0.3, y: 2.15, w: 3.3, h: 0.8, fontFace: "Cambria", fontSize: 38, bold: true, color: k === "custom_cnn" ? "0F1B2D" : "E8590C" });
  text(s, `accuracy · erreurs ${S[k].err_seeds.join(" / ")}`, { x: x + 0.3, y: 2.95, w: 3.3, h: 0.4, fontSize: 14, color: "6B7A8F" });
  text(s, `NLL ${fr(S[k].nll, 4)}`, { x: x + 0.3, y: 3.4, w: 3.3, h: 0.5, fontSize: 18, bold: true });
});
bulletList(s, [
  "Les modèles préentraînés : 0 erreur sur les 3 graines, et une NLL environ 100 fois plus faible que le CNN",
  "McNemar ne voit aucune différence (p ≥ 0,5) : avec 0 à 2 erreurs sur 270 images, l'accuracy ne peut plus départager",
  "NLL appariée : CNN nettement battu par les deux modèles préentraînés ; ResNet50 et MobileNetV2 proches",
], { x: 0.6, y: 4.45, w: 12.1, h: 2.3, fontSize: 17 });
s.addNotes("Résultats de l'expérience E1, sur la validation. Le CNN atteint déjà 99,5 %, et les modèles préentraînés font 0 erreur sur les trois graines. Avec si peu d'erreurs, l'accuracy ne départage plus rien, et McNemar le confirme. La vraie différence est la confiance : la NLL des modèles préentraînés est environ cent fois plus faible. La comparaison appariée conclut que le CNN est nettement battu, et que ResNet50 et MobileNetV2 sont proches.");

// ======================================================================= 8. selection
s = content("Résultats", "Modèle retenu : MobileNetV2 réentraîné en entier");
picture(s, "ai-engine/reports/comparison/phase3/cost_vs_nll.png", 0.5, 1.35, 6.6, 5.4, "Latence CPU contre NLL de validation");
stat(s, 7.5, 1.5, 2.6, `${fr(LAT.mobilenetv2_ft.cpu_fp32_b1, 0)} ms`, "par image sur CPU");
stat(s, 10.2, 1.5, 2.6, `${fr(LAT.resnet50_ft.cpu_fp32_b1, 0)} ms`, "pour ResNet50", "6B7A8F");
bulletList(s, [`Qualité équivalente à ResNet50, mais 4 fois plus rapide et 10 fois plus léger (${fr(LAT.mobilenetv2_ft.mb, 1)} Mo)`,
  "Le CNN est 18 % plus rapide, mais nettement moins fiable en probabilités",
  "Checkpoint déployé : graine 42, fixé a priori"], { x: 7.5, y: 3.4, w: 5.2, h: 3.3, fontSize: 17 });
s.addNotes("La règle désigne MobileNetV2 réentraîné en entier. Il est aussi bon que ResNet50, mais quatre fois plus rapide sur CPU, 26 millisecondes par image, et dix fois plus léger. Le CNN personnalisé est un peu plus rapide, mais ses probabilités sont nettement moins fiables, et la règle place la qualité avant le coût. Le graphique résume ce compromis : MobileNetV2 est en bas à gauche.");

// ======================================================================= 9. E2 E3
s = content("Résultats", "Préentraînement : plus de confiance, 10 fois moins d'images");
picture(s, "ai-engine/reports/comparison/phase3/e3_learning_curves.png", 0.5, 1.4, 8.0, 3.3, "Efficacité en données");
card(s, 8.8, 1.45, 3.9, 3.2, "FDECE2");
text(s, [{ text: "Avec 10 % des images\n", options: { fontSize: 16, color: HEX.muted } }, { text: `${fr(100 * data.e3.mobilenetv2_ft.mean.accuracy[0], 1)} %\n`, options: { fontFace: "Cambria", fontSize: 38, bold: true, color: HEX.orange } },
  { text: "pour MobileNetV2, contre " + fr(100 * S.custom_cnn.acc, 1) + " % pour le CNN avec 100 %", options: { fontSize: 15 } }], { x: 9.05, y: 1.6, w: 3.5, h: 2.9, valign: "top" });
bulletList(s, [
  `Depuis zéro, MobileNetV2 atteint ${fr(100 * S.mobilenetv2_scratch.acc, 2)} % mais une NLL ${Math.round(S.mobilenetv2_scratch.nll / S.mobilenetv2_ft.nll)} fois plus élevée et une convergence 4 fois plus lente`,
  "Une simple sonde linéaire sur ResNet50 fait déjà 0 erreur ; le fine-tuning complet reste meilleur en NLL",
  "Le CNN personnalisé plafonne dès 25 % des données : il est limité par sa capacité",
], { x: 0.6, y: 4.95, w: 12.1, h: 1.9, fontSize: 16 });
s.addNotes("Les expériences E2 et E3 expliquent pourquoi. Sans préentraînement, MobileNetV2 atteint presque la même accuracy, mais avec des probabilités cinquante fois moins fiables et une convergence beaucoup plus lente. Et l'efficacité en données est frappante : avec seulement 10 % des images, soit 21 par classe, MobileNetV2 fait mieux que le CNN entraîné sur toutes les données. Pour une usine qui a peu d'images annotées, c'est un argument fort.");

// ======================================================================= 10. robustness (native chart)
s = content("Résultats", "Robustesse : bon face au bruit, fragile face au flou");
const conds = [["gaussian_noise@0.05", "Bruit σ = 0,05"], ["gaussian_blur@2.0", "Flou σ = 2"], ["jpeg@20", "JPEG 20"], ["brightness@1.4", "Luminosité × 1,4"], ["contrast@0.6", "Contraste × 0,6"]];
s.addChart(pres.charts.BAR, ["custom_cnn", "resnet50_ft", "mobilenetv2_ft"].map((k, i) => ({
  name: ["CNN personnalisé", "ResNet50 (ft)", "MobileNetV2 (ft)"][i], labels: conds.map((c) => c[1]), values: conds.map((c) => Math.round(1000 * R[k][c[0]]) / 1000),
})), {
  x: 0.5, y: 1.4, w: 8.2, h: 5.4, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60,
  chartColors: ["257DE0", "F47230", "00B894"], showLegend: true, legendPos: "b", legendFontSize: 12, legendFontFace: "+mn-lt",
  showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 10, dataLabelFontFace: "+mn-lt", dataLabelFormatCode: "0.00", dataLabelColor: "1B2430",
  valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0.0", valAxisLabelFontSize: 11, catAxisLabelFontSize: 12,
  valAxisLabelFontFace: "+mn-lt", catAxisLabelFontFace: "+mn-lt", valAxisLabelColor: "5A6676", catAxisLabelColor: "1B2430",
  valGridLine: { color: "E3E7EC", size: 0.75 }, catGridLine: { style: "none" },
  showTitle: true, title: "Accuracy de validation sous perturbation", titleFontSize: 14, titleFontFace: "+mn-lt", titleColor: "1B2430",
  objectName: name("chart"),
});
bulletList(s, ["Les modèles préentraînés résistent mieux au bruit et à l'éclairage (0,70 contre 0,42 au bruit fort)",
  "Les trois modèles s'effondrent sous le flou : ils reposent sur la texture fine",
  "En production : maîtriser la mise au point et la vitesse de défilement"], { x: 9.0, y: 1.7, w: 3.8, h: 5, fontSize: 16 });
s.addNotes("L'expérience E5 perturbe les images de validation. Les modèles préentraînés résistent nettement mieux au bruit et aux variations d'éclairage. Mais nous rapportons aussi un résultat défavorable : les trois modèles s'effondrent sous le flou, parce qu'ils s'appuient sur la texture fine. En production, il faudra donc contrôler la mise au point de la caméra.");

// ======================================================================= 11. Grad-CAM
s = content("Résultats", "Grad-CAM : voir où le modèle regarde, et le vérifier");
picture(s, "ai-engine/reports/explainability/phase6/gradcam_errors.png", 0.5, 1.45, 8.0, 2.5, "Grad-CAM sur l'image ambiguë scratches_44");
text(s, "L'image ambiguë scratches_44 : le CNN regarde bien la rayure, mais la prend pour une inclusion ; les modèles préentraînés la classent correctement.", { x: 0.6, y: 4.0, w: 7.9, h: 0.8, fontSize: 14, italic: true, color: "6B7A8F" });
card(s, 0.6, 5.0, 7.9, 1.7);
text(s, [{ text: "Vérifié par des tests : ", options: { bold: true } }, { text: "équivalence exacte avec CAM pour une tête GAP + linéaire, et test de randomisation (les cartes changent quand on randomise les poids)." }], { x: 0.85, y: 5.1, w: 7.4, h: 1.5, fontSize: 15, valign: "middle" });
text(s, "Énergie de la carte dans les boîtes NEU-DET", { x: 8.9, y: 1.5, w: 3.9, h: 0.5, fontSize: 16, bold: true, color: "0F1B2D" });
[["CNN", "custom_cnn"], ["ResNet50", "resnet50_ft"], ["MobileNetV2", "mobilenetv2_ft"]].forEach(([t, k], i) => {
  const y = 2.15 + i * 1.1;
  text(s, fr(CAM[k].mean_energy_in_boxes, 2), { x: 8.9, y, w: 1.6, h: 0.7, fontFace: "Cambria", fontSize: 32, bold: true, color: "E8590C" });
  text(s, `${t}\n${fr(100 * CAM[k].share_above_area, 0)} % des images au-dessus du hasard`, { x: 10.5, y, w: 2.3, h: 0.8, fontSize: 13 });
});
text(s, `Hasard (surface des boîtes) : ${fr(CAM.custom_cnn.mean_box_area, 2)}`, { x: 8.9, y: 5.55, w: 3.9, h: 0.4, fontSize: 14, color: "6B7A8F" });
s.addNotes("Pour l'interprétabilité, nous utilisons Grad-CAM. Nous l'avons vérifié par deux tests : il retrouve exactement CAM dans le cas où la théorie le prévoit, et les cartes changent quand on randomise les poids. Nous l'avons aussi évalué avec les boîtes de NEU-DET : environ la moitié de l'énergie tombe dans les boîtes, qui couvrent 41 % de l'image. Sur l'image ambiguë, on voit que le CNN regarde bien la rayure, mais la prend pour une inclusion.");

// ======================================================================= 11b. final test (only once it has run)
if (data.test) {
  const T = data.test, dep = T.deployed_model, sm = T.summary;
  s = content("Résultats", "Évaluation finale : le test, utilisé une seule fois");
  stat(s, 0.6, 1.5, 4.0, `${fr(100 * dep.accuracy, 2)} %`, `accuracy du modèle déployé (${dep.n_errors} erreur(s) sur 270)`);
  stat(s, 4.9, 1.5, 4.0, `[${fr(100 * dep.error_rate_ci95[0], 1)} ; ${fr(100 * dep.error_rate_ci95[1], 1)}] %`, "taux d'erreur, intervalle de confiance à 95 %", "6B7A8F");
  s.addTable([[{ text: "Modèle", options: { bold: true, fill: { color: HEX.light } } }, { text: "Test (3 graines)", options: { bold: true, fill: { color: HEX.light } } }, { text: "Validation", options: { bold: true, fill: { color: HEX.light } } }],
    ...["custom_cnn", "resnet50_ft", "mobilenetv2_ft"].map((k) => [["CNN personnalisé", "ResNet50 (ft)", "MobileNetV2 (ft)"][["custom_cnn", "resnet50_ft", "mobilenetv2_ft"].indexOf(k)],
      `${fr(100 * sm[k].accuracy.mean, 2)} %`, `${fr(100 * sm[k].val_accuracy.mean, 2)} %`])],
    { x: 0.6, y: 3.6, w: 8.0, colW: [3.6, 2.2, 2.2], fontSize: 16, color: "1B2430", border: { type: "solid", color: "D5DBE3", pt: 1 }, rowH: 0.5, objectName: name("table") });
  bulletList(s, ["Protocole gelé et commité avant l'ouverture du test", "Aucune décision revue après l'évaluation", "Tous les résultats rapportés, favorables ou non"], { x: 9.0, y: 3.6, w: 3.8, h: 2.6, fontSize: 16 });
  s.addNotes("Une fois toutes les décisions gelées, nous avons évalué une seule fois tous les modèles sur les 270 images de test. Le modèle déployé obtient le résultat affiché, avec son intervalle de confiance. Aucune décision n'a été modifiée après cette évaluation.");
}

// ======================================================================= 12. application
pres.addSection({ title: "Application et conclusion" });
s = content("Application et conclusion", "Une application qui garde l'opérateur au centre");
picture(s, "livrables/figures/screens/02_inspection_en_attente.png", 0.5, 1.35, 7.9, 5.45, "Écran d'inspection de l'application");
bulletList(s, ["Import d'une image ou capture caméra ; probabilités et Grad-CAM réglable",
  "Statut « en attente » jusqu'à la décision de l'opérateur, tracée et non modifiable",
  "Historique, statistiques, accord opérateur / modèle",
  "app.py : image, dossier, ligne surveillée ou caméra en direct, environ 40 ms par image"], { x: 8.7, y: 1.5, w: 4.1, h: 4.4, fontSize: 16 });
text(s, "FastAPI · React + TypeScript · SQLite / PostgreSQL · 169 tests automatiques", { x: 8.7, y: 6.0, w: 4.1, h: 0.7, fontSize: 13, color: "6B7A8F" });
s.addNotes("Le modèle est intégré dans une application. L'opérateur envoie une image, voit la prédiction, toutes les probabilités et la carte Grad-CAM. Le statut reste en attente tant qu'il n'a pas décidé, et sa décision est tracée et non modifiable. Pour un usage en ligne de production, le script app.py surveille un dossier et traite chaque nouvelle image en une quarantaine de millisecondes sur CPU.");

// ======================================================================= 12b. camera, localisation, reports
s = content("Application et conclusion", "Caméra, localisation et rapports de contrôle qualité");
picture(s, "livrables/figures/screens/07_camera.png", 0.5, 1.4, 5.3, 4.0, "Mode caméra de app.py");
text(s, "app.py camera : visée, classe, confiance, Grad-CAM, cadre, FPS et latence", { x: 0.5, y: 5.5, w: 5.3, h: 0.6, fontSize: 13, color: "6B7A8F" });
const rq = picture(s, "livrables/figures/screens/08_rapport_qualite.png", 6.1, 1.4, 3.5, 5.0, "Rapport de contrôle qualité");
text(s, "Rapport imprimable ou CSV", { x: 6.1, y: 1.4 + rq.ph + 0.1, w: 3.5, h: 0.4, fontSize: 13, color: "6B7A8F", align: "center" });
const L = data.localization;
text(s, "Localisation (validation)", { x: 9.9, y: 1.5, w: 2.9, h: 0.5, fontSize: 16, bold: true, color: "0F1B2D" });
text(s, `${fr(100 * L.mobilenetv2_ft.pointing_game, 0)} à ${fr(100 * L.resnet50_ft.pointing_game, 0)} %`, { x: 9.9, y: 2.05, w: 2.9, h: 0.75, fontFace: "Cambria", fontSize: 32, bold: true, color: "E8590C" });
text(s, `des cartes pointent le défaut (hasard : ${fr(100 * L.custom_cnn.pointing_game_chance, 0)} %)`, { x: 9.9, y: 2.8, w: 2.9, h: 0.7, fontSize: 14 });
text(s, "Cadres approximatifs : modèle entraîné à classer, pas à détecter. Détection précise (NEU-DET) en perspective.", { x: 9.9, y: 3.7, w: 2.9, h: 1.6, fontSize: 14, color: "6B7A8F", valign: "top" });
s.addNotes("Le sujet demandait d'utiliser une caméra, de localiser les anomalies et de générer des rapports. Le script app.py lit une caméra en direct et affiche la prédiction, la carte Grad-CAM, un cadre autour de la zone suspecte, les images par seconde et la latence ; l'interface web permet aussi une capture. La localisation est déduite de Grad-CAM : sur la validation, le point le plus chaud tombe dans le défaut annoté pour 63 à 77 % des images, contre 41 % au hasard, mais les cadres restent approximatifs, car le modèle a été entraîné à classer, pas à détecter. Enfin, l'historique s'exporte en rapport de contrôle qualité imprimable ou en CSV.");

// ======================================================================= 13. limits & ethics
s = content("Application et conclusion", "Limites et éthique");
card(s, 0.6, 1.5, 5.9, 5.2);
text(s, "Limites", { x: 0.9, y: 1.65, w: 5.4, h: 0.5, fontFace: "Cambria", fontSize: 22, bold: true, color: "0F1B2D" });
bulletList(s, ["270 images : 1 erreur = 0,37 point ; écarts de 1 ou 2 images non interprétables",
  "Dataset de laboratoire : pas de classe « sans défaut », pas de rejet hors domaine",
  "Sensibilité au flou ; calibration difficile à évaluer avec si peu d'erreurs",
  "Localisation approximative ; pas de classe « déformation » dans NEU-CLS ; pas d'authentification"], { x: 0.9, y: 2.25, w: 5.4, h: 4.3, fontSize: 15 });
card(s, 6.8, 1.5, 5.9, 5.2, "FDECE2");
text(s, "Éthique", { x: 7.1, y: 1.65, w: 5.4, h: 0.5, fontFace: "Cambria", fontSize: 22, bold: true, color: HEX.orange });
bulletList(s, ["Aide à la décision : l'humain reste décisionnaire et responsable",
  "Transparence : toutes les probabilités et Grad-CAM affichés",
  "Vigilance face au biais d'automatisation : formation, contrôles par échantillonnage",
  "Traçabilité des décisions ; résultats défavorables rapportés ; test utilisé une seule fois"], { x: 7.1, y: 2.25, w: 5.4, h: 4.3, fontSize: 15 });
s.addNotes("Nous voulons être clairs sur les limites. Avec 270 images, une différence d'une ou deux images n'est pas interprétable. NEU-CLS est un dataset de laboratoire : le modèle ne sait pas dire « pas de défaut » ni « je ne sais pas ». Côté éthique, le système reste une aide à la décision : l'humain décide et reste responsable. Nous affichons toutes les probabilités pour éviter une confiance aveugle, et nous rapportons aussi les résultats défavorables.");

// ======================================================================= 14. conclusion
s = pres.addSlide({ masterName: "DARK", sectionTitle: "Application et conclusion" });
text(s, "Conclusion", { x: 0.8, y: 0.6, w: 11.7, h: 1.0, fontFace: "Cambria", fontSize: 40, bold: true, color: "FFFFFF" });
const concl = [["99,5 %", "suffit au CNN simple, mais l'accuracy ne dit pas tout"], ["× 100", "NLL plus faible grâce au préentraînement ImageNet"], [`${fr(LAT.mobilenetv2_ft.cpu_fp32_b1, 0)} ms`, "par image pour le modèle retenu, sur CPU"]];
concl.forEach(([v, l], i) => {
  const x = 0.8 + i * 4.0;
  text(s, v, { x, y: 2.0, w: 3.7, h: 0.9, fontFace: "Cambria", fontSize: 40, bold: true, color: "F59F67" });
  text(s, l, { x, y: 2.9, w: 3.6, h: 0.9, fontSize: 16, color: "CADCFC", valign: "top" });
});
text(s, "Perspectives", { x: 0.8, y: 4.2, w: 6, h: 0.5, fontFace: "Cambria", fontSize: 22, bold: true, color: "FFFFFF" });
bulletList(s, ["Valider sur les images réelles d'une usine, avec un nouveau test indépendant",
  "Ajouter « sans défaut » et le rejet des images hors domaine",
  "Robustesse au flou, localisation des défauts (NEU-DET), industrialisation (Docker, authentification)"], { x: 0.8, y: 4.75, w: 11.7, h: 1.7, fontSize: 17, color: "E6EBF2" });
text(s, "Merci pour votre attention · questions", { x: 0.8, y: 6.6, w: 11.7, h: 0.5, fontSize: 18, bold: true, color: "F59F67" });
s.addNotes("Pour conclure : un CNN simple atteint déjà 99,5 %, mais une comparaison rigoureuse montre que le préentraînement apporte des probabilités cent fois plus fiables, une forte efficacité en données et une meilleure robustesse. MobileNetV2 offre le meilleur compromis, à 26 millisecondes par image sur CPU. Les prochaines étapes : valider sur des images réelles d'usine, gérer l'absence de défaut et les images inconnues, et industrialiser l'application. Merci de votre attention ; nous répondons volontiers à vos questions.");

// ---- write + theme
(async () => {
  const out = path.join(ROOT, "livrables", "presentation", "Presentation_Industrial_Vision_AI.pptx");
  fs.mkdirSync(path.dirname(out), { recursive: true });
  await pres.writeFile({ fileName: out });
  const skill = process.env.PPTX_SKILL_DIR;
  if (skill && fs.existsSync(path.join(skill, "scripts", "apply_theme.js"))) {
    const { applyTheme } = require(path.join(skill, "scripts", "apply_theme.js"));
    await applyTheme(out, THEME);
    console.log("theme applied");
  }
  console.log("->", out);
})();
