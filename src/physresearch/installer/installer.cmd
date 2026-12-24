:<<"::CMDLITERAL"
@echo off
setlocal enabledelayedexpansion

echo ==================================================
echo PhysResearch Solver Environment Router ^& Installer
echo ==================================================

:: 1. Check if WSL is installed and available
where wsl.exe >nul 2>nul
if %errorlevel% equ 0 (
    echo [!] Windows environment detected, but WSL is available.
    echo The optional PhysResearch solver stack must run in a Linux environment.
    set /p "run_wsl=Would you like to jump into WSL and continue automatically? (y/n): "
    if /i "!run_wsl!"=="y" (
        echo [*] Passing execution into your default WSL Linux distribution...
        for /f "delims=" %%i in ('wsl wslpath -a "%~f0"') do set "WSL_PATH=%%i"
        if not defined WSL_PATH (
            echo [-] Error: could not translate this file's path for WSL.
            pause
            exit /b 1
        )
        wsl bash -c "sed -i 's/\r$//' '!WSL_PATH!' 2>/dev/null; exec bash '!WSL_PATH!' %*"
        set "WSL_EXIT=!errorlevel!"
        echo.
        set /p "win_cadabra=Would you also like to install the standalone Cadabra2 Windows app? (y/n): "
        if /i "!win_cadabra!"=="y" call :install_windows_cadabra
        exit /b !WSL_EXIT!
    )
    echo [-] WSL execution declined by user.
    echo You can run the solver stack yourself later with:
    echo     wsl bash "!WSL_PATH!"
    echo.
    set /p "win_cadabra=Would you like to download and install the standalone Cadabra2 Windows app now? (y/n): "
    if /i "!win_cadabra!"=="y" call :install_windows_cadabra
    pause
    exit /b 0
)

:: 2. Check for other running virtualization systems (e.g., Docker Desktop)
tasklist /FI "IMAGENAME eq Docker Desktop.exe" 2>nul | findstr /I "Docker Desktop.exe" >nul
if %errorlevel% equ 0 (
    echo.
    echo [!] Docker Desktop detected on your Windows host.
    echo [!] The solver stack cannot be deployed directly on native Windows CMD/PowerShell.
    echo Please start your container/VM manually, copy this file inside it, and
    echo run it there with: bash installer.cmd
    echo.
    set /p "win_cadabra=Would you like to download and install the standalone Cadabra2 Windows app on this host? (y/n): "
    if /i "!win_cadabra!"=="y" call :install_windows_cadabra
    pause
    exit /b 0
)

:: 3. Pure Windows fallback
echo.
echo [!] Notice:
echo The complete optional solver stack requires Linux or Windows Subsystem for Linux (WSL).
echo To set up WSL later, open PowerShell as Administrator and run:
echo    wsl --install
echo.
set /p "win_cadabra=Would you like to download and install the standalone Cadabra2 Windows app now? (y/n): "
if /i "!win_cadabra!"=="y" (
    call :install_windows_cadabra
) else (
    echo Cadabra's standalone Windows installer is available at:
    echo    https://github.com/kpeeters/cadabra2/releases
)
echo.
pause
exit /b 0

@echo off
setlocal

echo ==================================================
echo PhysResearch Cadabra2 Windows Installer
echo ==================================================

:install_windows_cadabra
echo.
set "PS_CMD="
if exist "%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" (
    set "PS_CMD=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
) else (
    where powershell.exe >nul 2>nul && set "PS_CMD=powershell.exe"
    if not defined PS_CMD (
        where pwsh.exe >nul 2>nul && set "PS_CMD=pwsh.exe"
    )
)

if not defined PS_CMD (
    echo [-] PowerShell was not found on this Windows installation.
    echo Please download the Cadabra2 Windows .msi installer manually from:
    echo    https://github.com/kpeeters/cadabra2/releases
    pause
    exit /b 1
)

echo [*] Searching GitHub for the latest Cadabra2 Windows installer...
set "PS_B64=JABFAHIAcgBvAHIAQQBjAHQAaQBvAG4AUAByAGUAZgBlAHIAZQBuAGMAZQAgAD0AIAAnAFMAdABvAHAAJwAKAFsATgBlAHQALgBTAGUAcgB2AGkAYwBlAFAAbwBpAG4AdABNAGEAbgBhAGcAZQByAF0AOgA6AFMAZQBjAHUAcgBpAHQAeQBQAHIAbwB0AG8AYwBvAGwAIAA9ACAAWwBOAGUAdAAuAFMAZQBjAHUAcgBpAHQAeQBQAHIAbwB0AG8AYwBvAGwAVAB5AHAAZQBdADoAOgBUAGwAcwAxADIACgAkAGEAcgBjAGgAIAA9ACAAaQBmACAAKAAkAGUAbgB2ADoAUABSAE8AQwBFAFMAUwBPAFIAXwBBAFIAQwBIAEkAVABFAEMAVABVAFIARQAgAC0AZQBxACAAJwBBAFIATQA2ADQAJwApACAAewAgACcAYQByAG0ANgA0ACcAIAB9ACAAZQBsAHMAZQAgAHsAIAAnAHgAOAA2AF8ANgA0ACcAIAB9AAoAJABwAGEAdAB0AGUAcgBuACAAPQAgAGkAZgAgACgAJABhAHIAYwBoACAALQBlAHEAIAAnAGEAcgBtADYANAAnACkAIAB7ACAAJwB3AGkAbgBkAG8AdwBzAC0AYQByAG0ANgA0AFwALgBtAHMAaQAkACcAIAB9ACAAZQBsAHMAZQAgAHsAIAAnACgAdwBpAG4AZABvAHcAcwAtAHgAOAA2AF8ANgA0AHwAdwBpAG4ANgA0ACkAXAAuAG0AcwBpACQAJwAgAH0ACgAkAGgAZQBhAGQAZQByAHMAIAA9ACAAQAB7ACAAJwBVAHMAZQByAC0AQQBnAGUAbgB0ACcAIAA9ACAAJwBQAGgAeQBzAEEASQAtAEkAbgBzAHQAYQBsAGwAZQByACcAIAB9AAoAJAByAGUAbABlAGEAcwBlAHMAIAA9ACAASQBuAHYAbwBrAGUALQBSAGUAcwB0AE0AZQB0AGgAbwBkACAALQBVAHIAaQAgACcAaAB0AHQAcABzADoALwAvAGEAcABpAC4AZwBpAHQAaAB1AGIALgBjAG8AbQAvAHIAZQBwAG8AcwAvAGsAcABlAGUAdABlAHIAcwAvAGMAYQBkAGEAYgByAGEAMgAvAHIAZQBsAGUAYQBzAGUAcwA/AHAAZQByAF8AcABhAGcAZQA9ADEAMAAnACAALQBIAGUAYQBkAGUAcgBzACAAJABoAGUAYQBkAGUAcgBzAAoAJABhAHMAcwBlAHQAIAA9ACAAJABuAHUAbABsAAoAZgBvAHIAZQBhAGMAaAAgACgAJAByAGUAbAAgAGkAbgAgAEAAKAAkAHIAZQBsAGUAYQBzAGUAcwApACkAIAB7AAoAIAAgACAAIAAkAGEAcwBzAGUAdAAgAD0AIAAkAHIAZQBsAC4AYQBzAHMAZQB0AHMAIAB8ACAAVwBoAGUAcgBlAC0ATwBiAGoAZQBjAHQAIAB7ACAAJABfAC4AbgBhAG0AZQAgAC0AbQBhAHQAYwBoACAAJABwAGEAdAB0AGUAcgBuACAAfQAgAHwAIABTAGUAbABlAGMAdAAtAE8AYgBqAGUAYwB0ACAALQBGAGkAcgBzAHQAIAAxAAoAIAAgACAAIABpAGYAIAAoACQAYQBzAHMAZQB0ACkAIAB7ACAAYgByAGUAYQBrACAAfQAKAH0ACgBpAGYAIAAoAC0AbgBvAHQAIAAkAGEAcwBzAGUAdAApACAAewAKACAAIAAgACAAVwByAGkAdABlAC0ASABvAHMAdAAgACcAWwAtAF0AIABDAG8AdQBsAGQAIABuAG8AdAAgAGYAaQBuAGQAIABhACAAbQBhAHQAYwBoAGkAbgBnACAAVwBpAG4AZABvAHcAcwAgAC4AbQBzAGkAIAByAGUAbABlAGEAcwBlACAAbwBuACAARwBpAHQASAB1AGIALgAnACAALQBGAG8AcgBlAGcAcgBvAHUAbgBkAEMAbwBsAG8AcgAgAFIAZQBkAAoAIAAgACAAIABlAHgAaQB0ACAAMQAKAH0ACgAkAG8AdQB0AEYAaQBsAGUAIAA9ACAASgBvAGkAbgAtAFAAYQB0AGgAIAAkAGUAbgB2ADoAVABFAE0AUAAgACQAYQBzAHMAZQB0AC4AbgBhAG0AZQAKAFcAcgBpAHQAZQAtAEgAbwBzAHQAIAAoACcAWwAqAF0AIABEAG8AdwBuAGwAbwBhAGQAaQBuAGcAIAAnACAAKwAgACQAYQBzAHMAZQB0AC4AbgBhAG0AZQAgACsAIAAnACAAKAAnACAAKwAgAFsAbQBhAHQAaABdADoAOgBSAG8AdQBuAGQAKAAkAGEAcwBzAGUAdAAuAHMAaQB6AGUAIAAvACAAMQBNAEIALAAgADEAKQAgACsAIAAnACAATQBCACkALgAuAC4AJwApAAoASQBuAHYAbwBrAGUALQBXAGUAYgBSAGUAcQB1AGUAcwB0ACAALQBVAHIAaQAgACQAYQBzAHMAZQB0AC4AYgByAG8AdwBzAGUAcgBfAGQAbwB3AG4AbABvAGEAZABfAHUAcgBsACAALQBPAHUAdABGAGkAbABlACAAJABvAHUAdABGAGkAbABlACAALQBVAHMAZQBCAGEAcwBpAGMAUABhAHIAcwBpAG4AZwAKAFcAcgBpAHQAZQAtAEgAbwBzAHQAIAAnAFsAKgBdACAATABhAHUAbgBjAGgAaQBuAGcAIABXAGkAbgBkAG8AdwBzACAASQBuAHMAdABhAGwAbABlAHIAIAAoAGMAaABlAGMAawAgAHQAYQBzAGsAYgBhAHIAIABpAGYAIABhACAAVQBBAEMAIABwAHIAbwBtAHAAdAAgAGEAcABwAGUAYQByAHMAKQAuAC4ALgAnAAoAJABwAHIAbwBjACAAPQAgAFMAdABhAHIAdAAtAFAAcgBvAGMAZQBzAHMAIAAtAEYAaQBsAGUAUABhAHQAaAAgACcAbQBzAGkAZQB4AGUAYwAuAGUAeABlACcAIAAtAEEAcgBnAHUAbQBlAG4AdABMAGkAcwB0ACAAKAAnAC8AaQAgACIAJwAgACsAIAAkAG8AdQB0AEYAaQBsAGUAIAArACAAJwAiACcAKQAgAC0AVwBhAGkAdAAgAC0AUABhAHMAcwBUAGgAcgB1AAoAaQBmACAAKAAkAHAAcgBvAGMALgBFAHgAaQB0AEMAbwBkAGUAIAAtAGUAcQAgADAAKQAgAHsACgAgACAAIAAgAFcAcgBpAHQAZQAtAEgAbwBzAHQAIAAnAFsAKwBdACAAQwBhAGQAYQBiAHIAYQAyACAAaQBuAHMAdABhAGwAbABlAGQAIABzAHUAYwBjAGUAcwBzAGYAdQBsAGwAeQAuACAATABvAG8AawAgAGYAbwByACAAYwBhAGQAYQBiAHIAYQAyAC0AZwB0AGsAIABpAG4AIAB5AG8AdQByACAAaQBuAHMAdABhAGwAbABhAHQAaQBvAG4AIABmAG8AbABkAGUAcgAuACcAIAAtAEYAbwByAGUAZwByAG8AdQBuAGQAQwBvAGwAbwByACAARwByAGUAZQBuAAoAfQAgAGUAbABzAGUAIAB7AAoAIAAgACAAIABXAHIAaQB0AGUALQBIAG8AcwB0ACAAKAAnAFsAPwBdACAASQBuAHMAdABhAGwAbABlAHIAIABlAHgAaQB0AGUAZAAgAHcAaQB0AGgAIABjAG8AZABlADoAIAAnACAAKwAgACQAcAByAG8AYwAuAEUAeABpAHQAQwBvAGQAZQApACAALQBGAG8AcgBlAGcAcgBvAHUAbgBkAEMAbwBsAG8AcgAgAFkAZQBsAGwAbwB3AAoAfQA="
"%PS_CMD%" -NoProfile -ExecutionPolicy Bypass -EncodedCommand "%PS_B64%"
echo.
pause
exit /b 0
::CMDLITERAL

#!/usr/bin/env bash
#
# PhysResearch Optional Solver Stack Installer for Linux / WSL / macOS
#
set -euo pipefail

AUTO_YES=false
FORCE_IN_PLACE=false
INCLUDE_LEGACY_FENICS=false
INSTALL_MODE=""

for arg in "$@"; do
    case "$arg" in
        -y|--yes) AUTO_YES=true ;;
        --in-place) FORCE_IN_PLACE=true ;;
        --with-legacy-fenics) INCLUDE_LEGACY_FENICS=true ;;
        --sequential) INSTALL_MODE="sequential" ;;
        --bulk) INSTALL_MODE="bulk" ;;
        -h|--help)
            echo "Usage: bash installer.cmd [OPTIONS]"
            echo "  -y, --yes                 Auto-confirm all prompts"
            echo "  --in-place                Install into the currently active Conda environment"
            echo "  --sequential              Force one-by-one package installation (fast, low RAM)"
            echo "  --bulk                    Force single-transaction Conda solve"
            echo "  --with-legacy-fenics      Also attempt to install legacy fenics-dolfin"
            exit 0
            ;;
    esac
done

prompt_yn() {
    local prompt_msg="$1"
    local default_ans="${2:-y}"
    if [ "$AUTO_YES" = true ]; then
        echo "$prompt_msg [auto: $default_ans]"
        [[ "$default_ans" == "y" ]]
        return
    fi
    local reply
    read -r -p "$prompt_msg " reply
    reply="${reply:-$default_ans}"
    [[ "$reply" == "y" || "$reply" == "Y" ]]
}

echo "=================================================="
echo "   PhysResearch Solver Stack Installer for Linux / WSL / macOS   "
echo "=================================================="

echo -e "\n[1/4] Checking for Conda / Mamba installation..."
CONDA_CMD=""
IS_MAMBA=false

if command -v mamba &> /dev/null; then
    CONDA_CMD="mamba"
    IS_MAMBA=true
elif command -v conda &> /dev/null || [ "$(type -t conda 2>/dev/null || true)" = "function" ]; then
    CONDA_CMD="conda"
else
    SEARCH_PATHS=(
        "$HOME/miniforge3"
        "$HOME/mambaforge"
        "$HOME/miniconda3"
        "$HOME/anaconda3"
        "$HOME/opt/miniconda3"
        "$HOME/opt/anaconda3"
        "/opt/conda"
        "/opt/miniconda3"
        "/opt/anaconda3"
        "/usr/local/miniconda3"
        "/usr/local/anaconda3"
    )
    for path in "${SEARCH_PATHS[@]}"; do
        if [ -x "$path/bin/mamba" ]; then
            CONDA_CMD="$path/bin/mamba"
            IS_MAMBA=true
            break
        elif [ -x "$path/bin/conda" ]; then
            CONDA_CMD="$path/bin/conda"
            break
        fi
    done
fi

if [ -z "$CONDA_CMD" ]; then
    echo "[!] No active Conda/Mamba installation detected."
    echo "--------------------------------------------------"
    echo "The optional native solver packages require Conda or Miniforge."
    echo "Please choose an option:"
    echo "  1) Install Miniforge3 (lightweight + fast libmamba solver, recommended)"
    echo "  2) Install Miniconda3 (standard Anaconda distribution)"
    echo "  3) Abort installation"
    echo "--------------------------------------------------"

    if [ "$AUTO_YES" = true ]; then
        user_choice="1"
    else
        while true; do
            read -r -p "Enter your choice [1-3]: " user_choice
            case "$user_choice" in
                1|2) break ;;
                3) echo "[-] Installation cancelled."; exit 1 ;;
                *) echo "[!] Invalid option. Please enter 1, 2, or 3." ;;
            esac
        done
    fi

    OS_TYPE="Linux"
    ARCH_TYPE="$(uname -m)"
    if [[ "$OSTYPE" == "darwin"* ]]; then
        OS_TYPE="MacOSX"
    fi

    if [ "$user_choice" = "1" ]; then
        INSTALLER_NAME="Miniforge3-${OS_TYPE}-${ARCH_TYPE}.sh"
        DOWNLOAD_URL="https://github.com/conda-forge/miniforge/releases/latest/download/${INSTALLER_NAME}"
        DEFAULT_DIR="$HOME/miniforge3"
    else
        INSTALLER_NAME="Miniconda3-latest-${OS_TYPE}-${ARCH_TYPE}.sh"
        DOWNLOAD_URL="https://repo.anaconda.com/miniconda/${INSTALLER_NAME}"
        DEFAULT_DIR="$HOME/miniconda3"
    fi

    if [ "$AUTO_YES" = true ]; then
        TARGET_DIR="$DEFAULT_DIR"
    else
        echo -e "\n[?] Where would you like to install it?"
        read -r -p "Enter path [Press Enter for default: ${DEFAULT_DIR}]: " TARGET_DIR
        TARGET_DIR="${TARGET_DIR:-$DEFAULT_DIR}"
    fi
    TARGET_DIR="${TARGET_DIR/#\~/$HOME}"

    if [ -e "$TARGET_DIR" ]; then
        echo "[-] Error: target path '$TARGET_DIR' already exists. Remove it or choose another path."
        exit 1
    fi

    TMP_DIR="$(mktemp -d)"
    trap 'rm -rf "$TMP_DIR"' EXIT
    INSTALLER_PATH="$TMP_DIR/$INSTALLER_NAME"

    echo -e "\n[*] Downloading ${INSTALLER_NAME}..."
    if command -v curl &> /dev/null; then
        curl -fL --retry 3 -o "$INSTALLER_PATH" "$DOWNLOAD_URL"
    elif command -v wget &> /dev/null; then
        wget --tries=3 -O "$INSTALLER_PATH" "$DOWNLOAD_URL"
    else
        echo "[-] Error: neither 'curl' nor 'wget' was found."
        exit 1
    fi

    echo "[*] Installing silently to ${TARGET_DIR} (takes ~1-2 minutes)..."
    mkdir -p "$(dirname "$TARGET_DIR")"
    bash "$INSTALLER_PATH" -b -p "$TARGET_DIR"

    "$TARGET_DIR/bin/conda" init bash &> /dev/null || true
    "$TARGET_DIR/bin/conda" init zsh &> /dev/null || true
    if [ -x "$TARGET_DIR/bin/mamba" ]; then
        CONDA_CMD="$TARGET_DIR/bin/mamba"
        IS_MAMBA=true
    else
        CONDA_CMD="$TARGET_DIR/bin/conda"
    fi
    echo "[+] Conda environment manager installed successfully."
else
    echo "[+] Detected: $CONDA_CMD"
fi

# Detect managed single-environment cloud platforms (Lightning AI, Colab, Kaggle, etc.)
USE_ACTIVE_ENV=false
TARGET_ENV_NAME="physresearch-solvers"
if [[ "$FORCE_IN_PLACE" = true || -n "${LIGHTNING_CLOUD_PROJECT_ID:-}" || -n "${LIGHTNING_CLOUDSPACE_HOST:-}" || -n "${COLAB_RELEASE_TAG:-}" || -n "${KAGGLE_KERNEL_RUN_TYPE:-}" || "${CONDA_DEFAULT_ENV:-}" == "cloudspace" ]]; then
    USE_ACTIVE_ENV=true
    TARGET_ENV_NAME="${CONDA_DEFAULT_ENV:-base}"
fi

# Detect CPU, RAM, and GPU telemetry for installation strategy recommendation
CPU_CORES=1
if command -v nproc &> /dev/null; then
    CPU_CORES=$(nproc)
elif [[ "$OSTYPE" == "darwin"* ]]; then
    CPU_CORES=$(sysctl -n hw.ncpu 2>/dev/null || echo 1)
fi

RAM_GB=0
if [ -r /proc/meminfo ]; then
    MEM_KB=$(awk '/MemTotal/ {print $2}' /proc/meminfo)
    RAM_GB=$(( (MEM_KB + 524288) / 1048576 ))
elif [[ "$OSTYPE" == "darwin"* ]]; then
    MEM_BYTES=$(sysctl -n hw.memsize 2>/dev/null || echo 0)
    RAM_GB=$(( MEM_BYTES / 1073741824 ))
fi

HAS_GPU=false
GPU_INFO="None detected (CPU-only)"
if command -v nvidia-smi &> /dev/null && nvidia-smi &> /dev/null; then
    HAS_GPU=true
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 | xargs)
    GPU_VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader | head -n 1 | xargs)
    GPU_INFO="${GPU_NAME} (${GPU_VRAM})"
fi

# Compute recommendation based on CPU, RAM, GPU, and environment state
RECOMMENDED_MODE="sequential"
REC_REASON=""
if [ "$USE_ACTIVE_ENV" = true ]; then
    RECOMMENDED_MODE="sequential"
    REC_REASON="Pre-populated cloud environment detected ('$TARGET_ENV_NAME'); sequential mode avoids multi-package SAT deadlocks."
elif [ "$CPU_CORES" -lt 8 ] || [ "$RAM_GB" -lt 16 ]; then
    RECOMMENDED_MODE="sequential"
    REC_REASON="${CPU_CORES} CPU cores / ${RAM_GB} GB RAM detected; sequential mode prevents memory spikes and solver stalls."
else
    RECOMMENDED_MODE="bulk"
    REC_REASON="High-spec machine (${CPU_CORES} cores, ${RAM_GB} GB RAM) with clean target env; bulk solve can resolve shared MPI/PETSc pins quickly."
fi

echo -e "\n[2/4] System Telemetry & Installation Strategy"
echo "--------------------------------------------------"
echo "  CPU Cores   : ${CPU_CORES}"
echo "  System RAM  : ${RAM_GB} GB"
echo "  GPU         : ${GPU_INFO}"
if [ "$USE_ACTIVE_ENV" = true ]; then
    echo "  Target Env  : '${TARGET_ENV_NAME}' (in-place cloud mode)"
else
    echo "  Target Env  : 'physresearch-solvers' (new Python 3.11 environment)"
fi
echo "  Solvers     : Dedalus, FiPy, FEniCSx (dolfinx), Meep$([ "$HAS_GPU" = true ] && echo ", CuPy")"
echo "--------------------------------------------------"
echo "  Recommended : ${RECOMMENDED_MODE^^} mode"
echo "  Reason      : ${REC_REASON}"
echo "--------------------------------------------------"

if [ -z "$INSTALL_MODE" ]; then
    if [ "$AUTO_YES" = true ]; then
        INSTALL_MODE="$RECOMMENDED_MODE"
        echo "[*] Auto-selecting recommended mode: ${INSTALL_MODE}"
    else
        echo "Choose installation mode:"
        echo "  1) Sequential (Recommended for <8 cores or cloud studios; ~3-6 mins, 3-min guardrail per package)"
        echo "  2) Bulk       (Single transaction; best for >=8 cores & >=16GB RAM, falls back if stalled)"
        echo "  3) Cancel"
        while true; do
            default_num=$([ "$RECOMMENDED_MODE" = "sequential" ] && echo "1" || echo "2")
            read -r -p "Enter your choice [1-3, default ${default_num}]: " mode_choice
            mode_choice="${mode_choice:-$default_num}"
            case "$mode_choice" in
                1) INSTALL_MODE="sequential"; break ;;
                2) INSTALL_MODE="bulk"; break ;;
                3) echo "[!] Installation canceled by user."; exit 0 ;;
                *) echo "[!] Invalid option. Please enter 1, 2, or 3." ;;
            esac
        done
    fi
fi

SOLVER_FLAGS=()
if [ "$IS_MAMBA" = false ]; then
    if "$CONDA_CMD" install --help 2>&1 | grep -q -- "--solver"; then
        SOLVER_FLAGS+=(--solver=libmamba)
    fi
fi

run_conda_timed() {
    local secs="$1"
    local desc="$2"
    shift 2
    echo "[*] $desc"
    if command -v timeout &> /dev/null; then
        timeout --foreground "$secs" "$CONDA_CMD" "$@" "${SOLVER_FLAGS[@]}" -y
    else
        "$CONDA_CMD" "$@" "${SOLVER_FLAGS[@]}" -y
    fi
}

echo -e "\n[3/4] Installing solver packages in ${INSTALL_MODE^^} mode..."
CORE_SOLVERS=(dedalus fipy fenics-dolfinx pymeep)
FAILED_SOLVERS=()

install_sequentially() {
    local env_args=()
    if [ "$USE_ACTIVE_ENV" = false ]; then
        env_args=(-n "$TARGET_ENV_NAME")
    else
        env_args=(--no-update-deps)
    fi

    for pkg in "${CORE_SOLVERS[@]}"; do
        if ! run_conda_timed 240 "Installing $pkg (4-min timeout guardrail)..." \
            install "${env_args[@]}" -c conda-forge "$pkg"; then
            echo "[!] Warning: '$pkg' timed out or conflicted in '$TARGET_ENV_NAME'. Skipping."
            FAILED_SOLVERS+=("$pkg")
        fi
    done
}

if [ "$INSTALL_MODE" = "sequential" ]; then
    if [ "$USE_ACTIVE_ENV" = false ]; then
        if ! run_conda_timed 180 "Creating base environment '$TARGET_ENV_NAME' (Python 3.11)..." \
            create -n "$TARGET_ENV_NAME" -c conda-forge python=3.11 pip; then
            echo "[!] 'conda create' failed. Falling back to active environment '${CONDA_DEFAULT_ENV:-base}'..."
            USE_ACTIVE_ENV=true
            TARGET_ENV_NAME="${CONDA_DEFAULT_ENV:-base}"
        fi
    fi
    install_sequentially
else
    if [ "$USE_ACTIVE_ENV" = true ]; then
        if ! run_conda_timed 600 "Running bulk install into '$TARGET_ENV_NAME' (10-min guardrail)..." \
            install -c conda-forge --no-update-deps "${CORE_SOLVERS[@]}"; then
            echo "[!] Bulk solve timed out or hit a constraint. Switching to sequential fallback..."
            install_sequentially
        fi
    else
        if ! run_conda_timed 600 "Creating '$TARGET_ENV_NAME' with bulk solver solve (10-min guardrail)..." \
            create -n "$TARGET_ENV_NAME" -c conda-forge python=3.11 pip "${CORE_SOLVERS[@]}"; then
            echo "[!] Bulk creation failed or timed out. Creating base env and switching to sequential..."
            if run_conda_timed 180 "Creating base environment '$TARGET_ENV_NAME'..." \
                create -n "$TARGET_ENV_NAME" -c conda-forge python=3.11 pip; then
                install_sequentially
            else
                USE_ACTIVE_ENV=true
                TARGET_ENV_NAME="${CONDA_DEFAULT_ENV:-base}"
                install_sequentially
            fi
        fi
    fi
fi

if [ "$INCLUDE_LEGACY_FENICS" = true ]; then
    env_flag=()
    [ "$USE_ACTIVE_ENV" = false ] && env_flag=(-n "$TARGET_ENV_NAME")
    if ! run_conda_timed 240 "Attempting optional legacy fenics-dolfin install..." \
        install "${env_flag[@]}" -c conda-forge fenics-dolfin; then
        echo "[!] Warning: Legacy 'fenics-dolfin' conflicts with FEniCSx/Dedalus. Skipped."
        FAILED_SOLVERS+=("fenics-dolfin")
    fi
fi

if [ "$HAS_GPU" = true ]; then
    echo "[*] Configuring CuPy for ${GPU_INFO}..."
    CUDA_VER=$(nvidia-smi | grep -oP 'CUDA Version: \K[0-9]+' || echo "12")
    CUPY_PKG="cupy-cuda12x"
    if [ "$CUDA_VER" = "11" ]; then
        CUPY_PKG="cupy-cuda11x"
    fi
    if [ "$USE_ACTIVE_ENV" = true ]; then
        python -m pip install -q "$CUPY_PKG" || FAILED_SOLVERS+=("cupy")
    else
        "$CONDA_CMD" run -n "$TARGET_ENV_NAME" python -m pip install -q "$CUPY_PKG" || FAILED_SOLVERS+=("cupy")
    fi
fi

echo -e "\n[4/4] Optional Cadabra2 installation."
CADABRA_INSTALLED="no"
if [[ "$OSTYPE" == "darwin"* ]]; then
    echo "Cadabra Python wheels are published for Linux, not macOS."
    echo "The official macOS package installs the standalone application via Homebrew."
    if prompt_yn "Install the standalone Cadabra application with Homebrew? (y/n):" "n"; then
        if ! command -v brew &> /dev/null; then
            echo "[-] Homebrew is required. Install it from https://brew.sh/ and re-run."
        else
            brew tap kpeeters/repo && brew install cadabra2
            CADABRA_INSTALLED="native app"
        fi
    fi
elif [[ "$OSTYPE" == "linux"* ]]; then
    if prompt_yn "Install the Cadabra2 Python module into '$TARGET_ENV_NAME'? (y/n):" "y"; then
        ARCH_TYPE="$(uname -m)"
        if [[ "$ARCH_TYPE" != "x86_64" && "$ARCH_TYPE" != "aarch64" ]]; then
            echo "[-] PyPI Cadabra2 wheels are available for Linux x86_64 and arm64 only."
            echo "See https://cadabra.science/download.html for source builds."
        else
            if [ "$USE_ACTIVE_ENV" = true ]; then
                python -m pip install "cadabra2>=2.5"
                python -c "import cadabra2; print('[+] Cadabra2 Python module verified successfully!')"
            else
                "$CONDA_CMD" run -n "$TARGET_ENV_NAME" python -m pip install "cadabra2>=2.5"
                "$CONDA_CMD" run -n "$TARGET_ENV_NAME" python -c \
                    "import cadabra2; print('[+] Cadabra2 Python module verified successfully!')"
            fi
            CADABRA_INSTALLED="yes"
        fi
    fi
else
    echo "Automatic Cadabra installation is not configured for this platform."
    echo "See https://cadabra.science/download.html for official packages."
fi

echo -e "\n=================================================="
echo "[+] PhysResearch solver environment setup complete!"
echo "=================================================="
if [ ${#FAILED_SOLVERS[@]} -gt 0 ]; then
    echo "[!] Note: The following optional packages were skipped due to conflicts: ${FAILED_SOLVERS[*]}"
fi

if [ "$USE_ACTIVE_ENV" = true ]; then
    echo "Packages were installed into your active environment ('$TARGET_ENV_NAME')."
    echo "To install PhysResearch in editable or standard mode, run:"
    echo "    python -m pip install -e .   # or: python -m pip install 'physresearch[torch]'"
else
    echo "To start using it, open a new terminal window and run:"
    echo "    conda activate $TARGET_ENV_NAME"
    echo "    python -m pip install 'physresearch[torch]'"
fi

if [[ "$CADABRA_INSTALLED" == "yes" ]]; then
    echo "Cadabra2 is ready in '$TARGET_ENV_NAME'."
fi
