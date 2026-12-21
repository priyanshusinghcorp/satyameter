$ErrorActionPreference = "Stop"
Write-Host "Guarded RAG + CNN uses a fixed 50/50 split in this version." -ForegroundColor Cyan
Write-Host "The score is (DeBERTa support rate x 0.5) + (TextCNN support rate x 0.5)."
Write-Host "This script is kept only so older project folders show a clear message."
