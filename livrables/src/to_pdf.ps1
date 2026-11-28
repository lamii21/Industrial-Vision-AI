# Converts the generated Office files to PDF with Microsoft Word / PowerPoint (COM automation).
# Word: updates the table of contents and every field, saves the .docx, then exports the PDF.
# Usage: powershell -ExecutionPolicy Bypass -File livrables\src\to_pdf.ps1 <file.docx|file.pptx> [...]
param([Parameter(Mandatory = $true, ValueFromRemainingArguments = $true)][string[]]$Files)
$ErrorActionPreference = "Stop"

foreach ($f in $Files) {
    $full = (Resolve-Path $f).Path
    $pdf = [IO.Path]::ChangeExtension($full, ".pdf")
    if ($full -like "*.docx") {
        $word = New-Object -ComObject Word.Application
        $word.Visible = $false
        $word.DisplayAlerts = 0
        try {
            $doc = $word.Documents.Open($full)
            foreach ($t in $doc.TablesOfContents) { $t.Update() }
            $doc.Fields.Update() | Out-Null
            foreach ($t in $doc.TablesOfContents) { $t.Update() }   # page numbers after the TOC itself moved text
            $doc.Save()
            $doc.ExportAsFixedFormat($pdf, 17)                     # wdExportFormatPDF
            "pages: " + $doc.ComputeStatistics(2)                  # wdStatisticPages
            $doc.Close(0)
        } finally { $word.Quit() }
    } elseif ($full -like "*.pptx") {
        $ppt = New-Object -ComObject PowerPoint.Application
        try {
            $pres = $ppt.Presentations.Open($full, $true, $false, $false)  # read-only, untitled, no window
            $pres.SaveAs($pdf, 32)                                          # ppSaveAsPDF
            "slides: " + $pres.Slides.Count
            $pres.Close()
        } finally { $ppt.Quit() }
    }
    "-> $pdf"
}
