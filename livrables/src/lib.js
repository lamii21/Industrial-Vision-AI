// Shared helpers for the Word documents (report and experimental sheet), built with docx-js.
const fs = require("fs");
const path = require("path");
const d = require("docx");

const ROOT = path.resolve(__dirname, "..", "..");
const FONT = "Calibri";
const C = { ink: "17202B", muted: "5A6676", accent: "1F5FD1", soft: "E8EFFC", line: "C9D1DB", head: "F2F5F9" };

// ---------- text ----------------------------------------------------------------
// "**bold**" and "*italic*" inline markup; "`code`" in monospace.
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new d.TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new d.TextRun({ text: t.slice(2, -2), bold: true, ...base }));
    else if (t.startsWith("`")) out.push(new d.TextRun({ text: t.slice(1, -1), font: "Consolas", size: 19, ...base }));
    else out.push(new d.TextRun({ text: t.slice(1, -1), italics: true, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new d.TextRun({ text: text.slice(last), ...base }));
  return out;
}

const P = (text, opts = {}) =>
  new d.Paragraph({ children: runs(text, opts.run), alignment: opts.align ?? d.AlignmentType.JUSTIFIED,
    spacing: { after: opts.after ?? 120, line: 288 }, keepNext: opts.keepNext, indent: opts.indent });
const H1 = (t, pageBreak = true) => new d.Paragraph({ heading: d.HeadingLevel.HEADING_1, children: [new d.TextRun(t)], pageBreakBefore: pageBreak });
const H2 = (t) => new d.Paragraph({ heading: d.HeadingLevel.HEADING_2, children: [new d.TextRun(t)] });
const H3 = (t) => new d.Paragraph({ heading: d.HeadingLevel.HEADING_3, children: [new d.TextRun(t)] });
const bullets = (items, level = 0) =>
  items.map((t) => new d.Paragraph({ children: runs(t), numbering: { reference: "bullets", level }, spacing: { after: 60, line: 276 } }));
const numbered = (items, ref = "numbers") =>
  items.map((t) => new d.Paragraph({ children: runs(t), numbering: { reference: ref, level: 0 }, spacing: { after: 60, line: 276 } }));
const pageBreak = () => new d.Paragraph({ children: [new d.PageBreak()] });
const code = (lines) =>
  lines.map((l, i) => new d.Paragraph({
    children: [new d.TextRun({ text: l || " ", font: "Consolas", size: 18, color: C.ink })],
    shading: { type: d.ShadingType.CLEAR, fill: C.head, color: "auto" },
    spacing: { after: i === lines.length - 1 ? 160 : 0, line: 240 }, indent: { left: 120, right: 120 },
  }));
const callout = (text) => new d.Paragraph({
  children: runs(text), spacing: { before: 80, after: 160, line: 276 },
  shading: { type: d.ShadingType.CLEAR, fill: C.soft, color: "auto" },
  border: { left: { style: d.BorderStyle.SINGLE, size: 18, color: C.accent, space: 8 } }, indent: { left: 160, right: 120 },
});

// ---------- captions (Figure n / Tableau n) ----------------------------------------
let figN = 0, tabN = 0;
const resetCounters = () => { figN = 0; tabN = 0; };
const caption = (label, n, text) => new d.Paragraph({
  alignment: d.AlignmentType.CENTER, spacing: { before: 60, after: 220 },
  children: [new d.TextRun({ text: `${label} ${n} - `, bold: true, size: 19, color: C.muted }),
             ...runs(text, { size: 19, color: C.muted })],
});

// ---------- images -------------------------------------------------------------------
function pngSize(file) {
  const b = fs.readFileSync(file);
  if (b.toString("ascii", 1, 4) !== "PNG") throw new Error(`not a PNG: ${file}`);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
// widthCm of the printed image; height follows the aspect ratio (capped by maxHeightCm).
function figure(rel, widthCm, text, maxHeightCm = 21) {
  const file = path.isAbsolute(rel) ? rel : path.join(ROOT, rel);
  const { w, h } = pngSize(file);
  let wc = widthCm, hc = (widthCm * h) / w;
  if (hc > maxHeightCm) { hc = maxHeightCm; wc = (hc * w) / h; }
  const px = (cm) => Math.round(cm * 37.795);
  figN += 1;
  return [
    new d.Paragraph({ alignment: d.AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 0 },
      children: [new d.ImageRun({ type: "png", data: fs.readFileSync(file), transformation: { width: px(wc), height: px(hc) },
        altText: { title: text.replace(/[*`]/g, ""), description: text.replace(/[*`]/g, ""), name: path.basename(file) } })] }),
    caption("Figure", figN, text),
  ];
}

// ---------- tables -----------------------------------------------------------------
const border = { style: d.BorderStyle.SINGLE, size: 4, color: C.line };
const borders = { top: border, bottom: border, left: border, right: border };
// rows: array of arrays of strings; first row = header. widths in cm (sum = table width).
// opts.align: per-column "l" | "r" | "c"; opts.bold: set of row indexes to bold; opts.caption
function table(rows, widthsCm, opts = {}) {
  const dxa = widthsCm.map((c) => Math.round(c * 566.93));
  const total = dxa.reduce((a, b) => a + b, 0);
  const al = { l: d.AlignmentType.LEFT, r: d.AlignmentType.RIGHT, c: d.AlignmentType.CENTER };
  const trs = rows.map((row, ri) => new d.TableRow({
    tableHeader: ri === 0, cantSplit: true,
    children: row.map((cell, ci) => new d.TableCell({
      borders, width: { size: dxa[ci], type: d.WidthType.DXA },
      shading: ri === 0 ? { type: d.ShadingType.CLEAR, fill: C.head, color: "auto" }
        : opts.highlight?.has(ri) ? { type: d.ShadingType.CLEAR, fill: C.soft, color: "auto" } : undefined,
      margins: { top: 50, bottom: 50, left: 90, right: 90 }, verticalAlign: d.VerticalAlign.CENTER,
      children: [new d.Paragraph({ alignment: al[(opts.align || [])[ci] || "l"], spacing: { after: 0, line: 252 },
        children: runs(String(cell), { size: opts.size ?? 18, bold: ri === 0 || opts.bold?.has(ri) || undefined,
          color: ri === 0 ? C.ink : undefined }) })],
    })),
  }));
  const out = [];
  if (opts.caption) { tabN += 1; out.push(new d.Paragraph({ keepNext: true, alignment: d.AlignmentType.CENTER, spacing: { before: 160, after: 80 },
    children: [new d.TextRun({ text: `Tableau ${tabN} - `, bold: true, size: 19, color: C.muted }), ...runs(opts.caption, { size: 19, color: C.muted })] })); }
  out.push(new d.Table({ width: { size: total, type: d.WidthType.DXA }, columnWidths: dxa, rows: trs, alignment: d.AlignmentType.CENTER }));
  out.push(new d.Paragraph({ spacing: { after: 120 }, children: [] }));
  return out;
}

// ---------- document shell ------------------------------------------------------------
const styles = {
  default: { document: { run: { font: FONT, size: 22, color: C.ink } } },
  paragraphStyles: [
    { id: "Title", name: "Title", basedOn: "Normal", run: { font: FONT, size: 52, bold: true, color: C.ink }, paragraph: { spacing: { before: 0, after: 200 } } },
    { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
      run: { font: FONT, size: 34, bold: true, color: C.accent }, paragraph: { spacing: { before: 120, after: 200 }, keepNext: true, outlineLevel: 0 } },
    { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
      run: { font: FONT, size: 27, bold: true, color: C.ink }, paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 1 } },
    { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
      run: { font: FONT, size: 23, bold: true, color: C.muted }, paragraph: { spacing: { before: 200, after: 80 }, keepNext: true, outlineLevel: 2 } },
  ],
};
const numbering = { config: [
  { reference: "bullets", levels: [
    { level: 0, format: d.LevelFormat.BULLET, text: "•", alignment: d.AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } },
    { level: 1, format: d.LevelFormat.BULLET, text: "–", alignment: d.AlignmentType.LEFT, style: { paragraph: { indent: { left: 1000, hanging: 270 } } } }] },
  ...["numbers", "numbers2", "numbers3", "numbers4"].map((reference) => ({ reference, levels: [
    { level: 0, format: d.LevelFormat.DECIMAL, text: "%1.", alignment: d.AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 300 } } } }] })),
] };

function header(text) {
  return new d.Header({ children: [new d.Paragraph({ alignment: d.AlignmentType.RIGHT,
    border: { bottom: { style: d.BorderStyle.SINGLE, size: 4, color: C.line, space: 4 } },
    children: [new d.TextRun({ text, size: 17, color: C.muted })] })] });
}
function footer(text) {
  return new d.Footer({ children: [new d.Paragraph({ alignment: d.AlignmentType.CENTER, children: [
    new d.TextRun({ text: `${text}  ·  page `, size: 17, color: C.muted }),
    new d.TextRun({ children: [d.PageNumber.CURRENT], size: 17, color: C.muted }),
    new d.TextRun({ text: " / ", size: 17, color: C.muted }),
    new d.TextRun({ children: [d.PageNumber.TOTAL_PAGES], size: 17, color: C.muted })] })] });
}
const A4 = { size: { width: 11906, height: 16838 }, margin: { top: 1300, bottom: 1250, left: 1360, right: 1360, header: 600, footer: 600 } };

// French number formatting
const fr = (v, dec = 4) => Number(v).toLocaleString("fr-FR", { minimumFractionDigits: dec, maximumFractionDigits: dec });
const pct = (v, dec = 1) => `${fr(100 * v, dec)} %`;
const int = (v) => Number(v).toLocaleString("fr-FR").replace(/ /g, " ");

async function save(doc, file) {
  const buf = await d.Packer.toBuffer(doc);
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, buf);
  console.log("->", file);
}

module.exports = { d, ROOT, C, runs, P, H1, H2, H3, bullets, numbered, pageBreak, code, callout, figure, table, caption,
  styles, numbering, header, footer, A4, fr, pct, int, save, resetCounters };
