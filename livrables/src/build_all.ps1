# Rebuilds every deliverable from the versioned results (run from the project root):
#   powershell -ExecutionPolicy Bypass -File livrables\src\build_all.ps1
# Needs: the project virtual environment (.venv), Node.js (npm install in livrables\src once),
# and Microsoft Word + PowerPoint for the PDF export.
$ErrorActionPreference = "Stop"
$root = (Resolve-Path "$PSScriptRoot\..\..").Path
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"

& $py livrables\src\export_data.py          # numbers from ai-engine\reports (+ test results if available)
& $py livrables\src\make_figures.py         # diagrams
& $py livrables\src\write_phase_final.py    # docs\phase_final.md (only once the final test evaluation has run)
Push-Location livrables\src
if (-not (Test-Path node_modules)) { npm install }
node build_report.js
node build_fiche.js
node build_slides.js
Pop-Location
& powershell -NoProfile -ExecutionPolicy Bypass -File livrables\src\to_pdf.ps1 `
    livrables\rapport\Rapport_Industrial_Vision_AI_EL_JABRI_TEMMAR.docx `
    livrables\fiche_experimentale\Fiche_experimentale_Industrial_Vision_AI.docx `
    livrables\presentation\Presentation_Industrial_Vision_AI.pptx
