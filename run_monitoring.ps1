<#
.SYNOPSIS
    Skrip Otomasi & Peluncur Sistem Monitoring Kepatuhan APD Real-Time (YOLOv8 + OpenCV).
.DESCRIPTION
    Skrip PowerShell ini menangani inisialisasi lingkungan Python, self-healing untuk
    kebijakan Windows Smart App Control (Error 4551 / Zone.Identifier), verifikasi model AI,
    serta menyediakan menu interaktif dan eksekusi langsung via CLI.
.PARAMETER Source
    Sumber input: 'samples/uji_cctv.mp4', '0' (webcam laptop), '1' (webcam USB), atau file citra/video.
.PARAMETER Model
    Path file model YOLOv8 (.pt).
.PARAMETER Conf
    Confidence threshold (default: 0.25).
.EXAMPLE
    .\run_monitoring.ps1
    .\run_monitoring.ps1 -Source "samples/uji_cctv.mp4"
    .\run_monitoring.ps1 -Source 0
#>

[CmdletBinding()]
param (
    [Parameter(Position = 0)]
    [string]$Source = "",

    [Parameter(Position = 1)]
    [string]$Model = "",

    [Parameter(Position = 2)]
    [double]$Conf = 0.25,

    [switch]$NoMenu
)

# 1. Pastikan lokasi eksekusi selalu berada di direktori monitoring_apd
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

# Tampilan Header Konsol
Clear-Host
Write-Host "==========================================================================" -ForegroundColor Cyan
Write-Host "   SISTEM MONITORING KEPATUHAN ALAT PELINDUNG DIRI (APD) REAL-TIME       " -ForegroundColor Yellow
Write-Host "          Praktikum Pengolahan Citra Digital (PCD) - YOLOv8               " -ForegroundColor White
Write-Host "==========================================================================" -ForegroundColor Cyan
Write-Host ""

# 2. Deteksi Python Executable (Prioritaskan Virtual Environment jika ada)
$PythonExe = "python"
$VenvPython = Join-Path $ScriptDir "venv\Scripts\python.exe"
if (Test-Path $VenvPython) {
    Write-Host "[INFO] Menggunakan Virtual Environment lokal: $VenvPython" -ForegroundColor Gray
    $PythonExe = $VenvPython
} else {
    Write-Host "[INFO] Menggunakan Python global sistem: $(Get-Command python -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source)" -ForegroundColor Gray
}

# 3. Fungsi Self-Healing: Periksa & Tangani Kebijakan Windows App Control / Error 4551
function Repair-SmartAppControlBlock {
    param ([string]$Py)
    Write-Host "[DIAGNOSTIK] Memeriksa kompatibilitas runtime PyTorch & YOLOv8..." -ForegroundColor Yellow
    
    $checkCmd = '& "{0}" -c "import torch, ultralytics; print(''OK'')"' -f $Py
    $testResult = Invoke-Expression $checkCmd 2>&1
    $testString = $testResult | Out-String

    if ($testString -match "WinError 4551" -or $testString -match "Application Control policy") {
        Write-Host ""
        Write-Host "[PERINGATAN] Terdeteksi Windows Smart App Control memblokir file DLL (WinError 4551)!" -ForegroundColor Red
        Write-Host "[SELF-HEALING] Melakukan Unblock-File pada seluruh pustaka PyTorch dan Site-Packages..." -ForegroundColor Yellow
        
        # Unblock folder site-packages lokal
        $sitePackagesPattern = "$env:LOCALAPPDATA\Packages\PythonSoftwareFoundation.Python.3.13*\LocalCache\local-packages\Python313\site-packages"
        $resolvedPaths = Get-Item -Path $sitePackagesPattern -ErrorAction SilentlyContinue
        foreach ($sp in $resolvedPaths) {
            Get-ChildItem -Path $sp.FullName -Recurse -Filter "*.dll" -ErrorAction SilentlyContinue | Unblock-File
            Get-ChildItem -Path $sp.FullName -Recurse -Filter "*.pyd" -ErrorAction SilentlyContinue | Unblock-File
        }

        # Unblock juga di dalam direktori kerja & venv
        Get-ChildItem -Path $ScriptDir -Recurse -Include "*.dll","*.pyd","*.pt" -ErrorAction SilentlyContinue | Unblock-File

        # Uji ulang setelah proses Unblock
        $retryResult = Invoke-Expression $checkCmd 2>&1
        $retryString = $retryResult | Out-String

        if ($retryString -notmatch "WinError 4551") {
            Write-Host "[SUKSES] Proteksi file DLL berhasil dilepas (Unblocked)! Runtime siap." -ForegroundColor Green
            return $true
        } else {
            Write-Host ""
            Write-Host "[PENTING] Windows 11 Smart App Control masih memblokir eksekusi torch_python.dll." -ForegroundColor Red
            Write-Host "Langkah penyelesaian manual (hanya perlu 1x):" -ForegroundColor Yellow
            Write-Host " 1. Jendela Windows Security akan dibuka secara otomatis sekarang." -ForegroundColor White
            Write-Host " 2. Klik menu 'Smart App Control settings' (Pengaturan Kontrol Aplikasi Cerdas)." -ForegroundColor White
            Write-Host " 3. Ubah statusnya menjadi 'Off' (Nonaktif)." -ForegroundColor White
            Write-Host ""
            Start-Process "windowsdefender://appbrowser"
            Write-Host "Tekan [ENTER] jika sudah menonaktifkan Smart App Control untuk melanjutkan..." -ForegroundColor Cyan
            [void][System.Console]::ReadLine()
            return $true
        }
    }
    Write-Host "[OK] Pustaka PyTorch & Ultralytics siap digunakan." -ForegroundColor Green
    return $true
}

# Jalankan perbaikan otomatis
Repair-SmartAppControlBlock -Py $PythonExe | Out-Null

# 4. Deteksi File Model
$BestModel = Join-Path $ScriptDir "models\best.pt"

if (-not [string]::IsNullOrEmpty($Model) -and (Test-Path $Model)) {
    $SelectedModel = $Model
} elseif (Test-Path $BestModel) {
    $SelectedModel = $BestModel
} else {
    Write-Host "[ERROR] File model 'models\best.pt' tidak ditemukan!" -ForegroundColor Red
    exit 1
}

# 5. Jika parameter -Source diberikan atau flag -NoMenu aktif, jalankan langsung
if (-not [string]::IsNullOrEmpty($Source) -or $NoMenu) {
    if ([string]::IsNullOrEmpty($Source)) {
        $Source = "samples/uji_cctv.mp4"
    }
    Write-Host "`n[MENJALANKAN MONITORING APD]" -ForegroundColor Green
    Write-Host "  -> Sumber Input : $Source" -ForegroundColor White
    Write-Host "  -> File Model   : $SelectedModel" -ForegroundColor White
    Write-Host "  -> Confidence   : $Conf" -ForegroundColor White
    Write-Host ""
    & $PythonExe "main.py" --source "$Source" --model "$SelectedModel" --conf $Conf
    exit $LASTEXITCODE
}

# 6. Menu Interaktif jika dijalankan tanpa parameter
while ($true) {
    Write-Host "Pilih Mode Operasi:" -ForegroundColor Yellow
    Write-Host " [1] Uji Video Rekaman CCTV (samples/uji_cctv.mp4) [REKOMENDASI]" -ForegroundColor White
    Write-Host " [2] Real-Time Kamera Laptop (Webcam Default - Index 0)" -ForegroundColor White
    Write-Host " [3] Real-Time Kamera Eksternal / USB (Index 1)" -ForegroundColor White
    Write-Host " [4] Uji Citra Statis / Dokumen (samples/uji_cctv.jpg)" -ForegroundColor White
    Write-Host " [5] Input Path File Video / Gambar Bebas" -ForegroundColor White
    Write-Host " [0] Keluar" -ForegroundColor Gray
    Write-Host ""

    $choice = Read-Host "Masukkan nomor pilihan Anda (0-5)"

    switch ($choice) {
        "1" {
            $inputSource = "samples/uji_cctv.mp4"
            Write-Host "`n[MEMULAI] Menjalankan inferensi pada video CCTV..." -ForegroundColor Green
            & $PythonExe "main.py" --source "$inputSource" --model "$SelectedModel" --conf $Conf
            break
        }
        "2" {
            $inputSource = "0"
            Write-Host "`n[MEMULAI] Membuka Webcam Laptop (Index 0)..." -ForegroundColor Green
            Write-Host "Tekan [Q] atau [ESC] di jendela kamera untuk keluar." -ForegroundColor Yellow
            & $PythonExe "main.py" --source "$inputSource" --model "$SelectedModel" --conf $Conf
            break
        }
        "3" {
            $inputSource = "1"
            Write-Host "`n[MEMULAI] Membuka Webcam USB Eksternal (Index 1)..." -ForegroundColor Green
            Write-Host "Tekan [Q] atau [ESC] di jendela kamera untuk keluar." -ForegroundColor Yellow
            & $PythonExe "main.py" --source "$inputSource" --model "$SelectedModel" --conf $Conf
            break
        }
        "4" {
            $inputSource = "samples/uji_cctv.jpg"
            Write-Host "`n[MEMULAI] Menjalankan analisis citra statis..." -ForegroundColor Green
            & $PythonExe "main.py" --source "$inputSource" --model "$SelectedModel" --conf $Conf
            break
        }
        "5" {
            $customPath = Read-Host "Masukkan path file video atau citra (contoh: samples/uji_cctv.jpg)"
            if (-not [string]::IsNullOrWhiteSpace($customPath)) {
                & $PythonExe "main.py" --source "$customPath" --model "$SelectedModel" --conf $Conf
                break
            }
        }
        "0" {
            Write-Host "Keluar dari program. Terima kasih!" -ForegroundColor Gray
            exit 0
        }
        default {
            Write-Host "[ERROR] Pilihan tidak valid, silakan ketik angka 0 sampai 5." -ForegroundColor Red
            Write-Host ""
        }
    }
}

