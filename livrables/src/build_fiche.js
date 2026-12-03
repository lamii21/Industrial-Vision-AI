// Experimental sheet: node livrables/src/build_fiche.js  (after export_data.py)
const path = require("path");
const L = require("./lib");
const { d, P, H1, H2, bullets, figure, table, fr, pct, int } = L;
const data = require("./build/data.json");
const S = data.summaries, LAT = data.latency;
const TEAM = "EL JABRI Lamiae et TEMMAR Inass";
const small = (v, dec = 4) => (v < 10 ** -dec ? `< ${fr(10 ** -dec, dec)}` : fr(v, dec));
const LABEL = {
  custom_cnn: "CNN personnalisé", resnet50_ft: "ResNet50 ft", mobilenetv2_ft: "MobileNetV2 ft", mobilenetv2_scratch: "MobileNetV2 depuis zéro",
  resnet50_probe: "ResNet50 sonde", mobilenetv2_probe: "MobileNetV2 sonde",
  custom_cnn_f010: "CNN, 10 %", custom_cnn_f025: "CNN, 25 %", custom_cnn_f050: "CNN, 50 %",
  resnet50_ft_f010: "ResNet50 ft, 10 %", resnet50_ft_f025: "ResNet50 ft, 25 %", resnet50_ft_f050: "ResNet50 ft, 50 %",
  mobilenetv2_ft_f010: "MobileNetV2 ft, 10 %", mobilenetv2_ft_f025: "MobileNetV2 ft, 25 %", mobilenetv2_ft_f050: "MobileNetV2 ft, 50 %",
};
const GROUP = (e) => (e.includes("_f0") ? "E3" : ["custom_cnn", "resnet50_ft", "mobilenetv2_ft"].includes(e) ? "E1" : "E2");
const E1 = ["custom_cnn", "resnet50_ft", "mobilenetv2_ft"];
const CLS = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"];

const title = [
  new d.Paragraph({ spacing: { after: 60 }, children: [new d.TextRun({ text: "FICHE EXPÉRIMENTALE", bold: true, size: 20, color: L.C.accent, characterSpacing: 40 })] }),
  new d.Paragraph({ heading: d.HeadingLevel.TITLE, spacing: { after: 80 }, children: [new d.TextRun({ text: "Industrial Vision AI : classification des défauts NEU-CLS", size: 40 })] }),
  P(`**Équipe :** ${TEAM} · **Date :** novembre 2026 · **Code :** github.com/lamii21/Industrial-Vision-AI`, { align: d.AlignmentType.LEFT }),
  P(`**Matériel :** ${data.bench_env.gpu}, ${data.bench_env.cpu} · **Logiciel :** PyTorch ${data.bench_env.torch}, torchvision 0.29.1, Python 3.12`, { align: d.AlignmentType.LEFT }),
  P("**Données :** NEU-CLS, 1 800 images 200 × 200, 6 classes ; split stratifié et groupé train 1 260 / validation 270 / test 270 (graine 42). **Toutes les métriques ci-dessous sont mesurées sur la validation** et moyennées sur 3 graines (42, 123, 2026), sauf mention contraire.", { align: d.AlignmentType.LEFT }),
];

const hyper = [
  H2("1. Configuration d'entraînement"),
  ...table([
    ["Paramètre", "CNN personnalisé", "ResNet50 / MobileNetV2 ft", "Sondes", "MobileNetV2 depuis zéro"],
    ["Entrée", "1 canal, stats du train", "3 canaux, stats ImageNet", "idem", "idem"],
    ["Initialisation", "Kaiming (He)", "ImageNet V1", "ImageNet V1 (gelé)", "aléatoire"],
    ["Taux d'apprentissage", "1e-3", "corps 1e-4, tête 1e-3", "tête 1e-3", "1e-3"],
    ["Optimiseur / perte", "Adam / entropie croisée", "idem", "idem", "idem"],
    ["Lot / époques max.", "32 / 60", "32 / 60", "32 / 60", "32 / 60"],
    ["Scheduler", "ReduceLROnPlateau (0,5 ; patience 3)", "idem", "idem", "idem"],
    ["Arrêt anticipé", "patience 8 (perte de validation)", "idem", "idem", "idem"],
    ["Augmentations", "flips H et V, luminosité et contraste ± 20 %", "idem", "idem", "idem"],
    ["Précision / déterminisme", "AMP fp16, mode déterministe", "idem", "idem", "idem"],
  ], [3.6, 4.3, 3.6, 2.4, 3.2], { size: 16, caption: "Hyperparamètres (identiques pour toutes les graines)." }),
];

const allRows = Object.keys(LABEL).map((e) => [GROUP(e), LABEL[e], `${fr(S[e].acc, 4)} ± ${fr(S[e].acc_sd, 4)}`, fr(S[e].f1, 4),
  S[e].err_seeds.join("/"), small(S[e].nll), small(S[e].brier), small(S[e].ece), S[e].best_epoch_seeds.join("/")]);
const metrics = [
  H2("2. Tableau des métriques (validation)"),
  ...table([["Exp.", "Configuration", "Accuracy", "F1 macro", "Erreurs", "NLL", "Brier", "ECE", "Meill. époque"], ...allRows],
    [1.1, 3.5, 2.8, 1.6, 1.5, 1.6, 1.6, 1.6, 1.9], { align: ["c", "l", "r", "r", "c", "r", "r", "r", "c"], size: 15, highlight: new Set([3]),
      caption: "Métriques des 15 configurations (moyenne ± écart-type sur 3 graines ; erreurs et meilleure époque par graine 42/123/2026). Ligne surlignée : modèle par défaut." }),
  P("L'ECE est descriptive uniquement : avec 270 images et des confiances presque toutes supérieures à 0,99, elle reste dans le bruit d'un modèle parfaitement calibré.", { run: { size: 18, color: L.C.muted } }),
  ...table([["Classe", ...E1.map((e) => LABEL[e])], ...CLS.map((c) => [c, ...E1.map((e) => fr(S[e].recall[c], 3))])],
    [4.6, 4, 4, 4], { align: ["l", "r", "r", "r"], caption: "Rappel moyen par classe (E1)." }),
  ...table([["Modèle", "Paramètres", "GMAC (200 px)", "Taille fp32", "CPU b1", "CPU b32", "GPU b1", "GPU AMP b32"],
    ...E1.map((e) => [LABEL[e], int(LAT[e].params), fr(LAT[e].gmac, 3), `${fr(LAT[e].mb, 1)} Mo`, `${fr(LAT[e].cpu_fp32_b1, 1)} ms`,
      `${int(Math.round(LAT[e].cpu_fp32_b32))} ms`, `${fr(LAT[e].cuda_fp32_b1, 1)} ms`, `${fr(LAT[e].cuda_amp_b32, 1)} ms`])],
    [3.2, 2.4, 2, 1.9, 1.7, 1.8, 1.7, 2.1], { align: ["l", "r", "r", "r", "r", "r", "r", "r"], size: 16,
      caption: "E4 : coût (latence médiane de 3 répétitions, CPU 4 threads fp32, sur secteur)." }),
  P(`**Sélection (règle figée) :** les 3 candidats sont éligibles ; le CNN est nettement battu en NLL par ResNet50 ft et MobileNetV2 ft, qui sont proches ; la latence CPU départage → **${LABEL[data.selection.chosen]}** (checkpoint graine 42).`, { align: d.AlignmentType.LEFT }),
];

const curves = [
  H1("3. Courbes d'apprentissage (perte d'entraînement et de validation)"),
  ...figure(path.join(L.ROOT, "ai-engine/reports/figures/custom_cnn/summary_val_curves.png"), 16.5, "CNN personnalisé : perte (trait plein : validation ; pointillé : train) et accuracy de validation, 3 graines."),
  ...figure(path.join(L.ROOT, "ai-engine/reports/figures/custom_cnn/seed_42_curves.png"), 16.5, "CNN personnalisé, graine 42 : perte et accuracy, train et validation."),
  ...figure(path.join(L.ROOT, "ai-engine/reports/figures/resnet50_ft/summary_val_curves.png"), 16.5, "ResNet50 (fine-tuning) : perte d'entraînement et de validation, 3 graines (point : époque retenue)."),
  ...figure(path.join(L.ROOT, "ai-engine/reports/figures/mobilenetv2_ft/summary_val_curves.png"), 16.5, "MobileNetV2 (fine-tuning), modèle par défaut : perte d'entraînement et de validation, 3 graines."),
  ...figure(path.join(L.ROOT, "ai-engine/reports/comparison/phase3/e3_learning_curves.png"), 16.5, "E3 : F1 macro et NLL de validation en fonction de la fraction du train."),
];

const confusion = [
  H1("4. Matrices de confusion"),
  P("Matrices de validation cumulées sur les 3 graines (810 prédictions par modèle ; 270 images × 3)."),
  ...E1.flatMap((e) => figure(path.join(L.ROOT, `ai-engine/reports/figures/${e}/summary_confusion_val_sum.png`), 10, `${LABEL[e]} : matrice de confusion de validation (3 graines cumulées).`, 9.5)),
];

function testPart() {
  if (!data.test) return [H2("5. Évaluation finale sur le test"), P("En attente de l'évaluation unique (`python scripts/evaluate_test.py --confirm-final-evaluation`). La fiche est régénérée automatiquement avec les résultats.")];
  const sm = data.test.summary;
  return [
    H1("5. Évaluation finale sur le test (unique)"),
    ...table([["Configuration", "Accuracy test", "Erreurs", "NLL test", "Accuracy val."],
      ...Object.keys(LABEL).map((e) => [LABEL[e], `${fr(sm[e].accuracy.mean, 4)} ± ${fr(sm[e].accuracy.std, 4)}`, sm[e].n_errors.per_seed.map(Math.round).join("/"), small(sm[e].nll.mean), fr(sm[e].val_accuracy.mean, 4)])],
      [4.6, 3.6, 2.2, 2.4, 3.2], { align: ["l", "r", "c", "r", "r"], size: 16, caption: "Test : tous les modèles gelés (moyenne sur 3 graines)." }),
    ...(require("fs").existsSync(path.join(L.ROOT, "ai-engine/reports/test_evaluation/final/confusion_deployed.png"))
      ? figure(path.join(L.ROOT, "ai-engine/reports/test_evaluation/final/confusion_deployed.png"), 10, "Modèle déployé : matrice de confusion sur le test.", 9.5) : []),
  ];
}

const doc = new d.Document({
  creator: TEAM, title: "Industrial Vision AI - Fiche expérimentale", styles: L.styles, numbering: L.numbering,
  sections: [{ properties: { page: L.A4 }, headers: { default: L.header("Industrial Vision AI · Fiche expérimentale") },
    footers: { default: L.footer(TEAM) }, children: [...title, ...hyper, ...metrics, ...curves, ...confusion, ...testPart()] }],
});
L.save(doc, path.join(L.ROOT, "livrables", "fiche_experimentale", "Fiche_experimentale_Industrial_Vision_AI.docx"));
