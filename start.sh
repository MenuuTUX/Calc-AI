#!/bin/zsh
#
# Calc-AI - One-command setup + launcher
#
# Usage:
#   ./start.sh                 # Normal setup + launch GUI
#   ./start.sh --quick         # Setup + auto-train a small demo model + launch GUI
#   ./start.sh --help
#

set -e

# Colors
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

PROJECT_NAME="Calc-AI"

print_header() {
    echo ""
    echo "${BLUE}╔══════════════════════════════════════════════════════════════╗${NC}"
    echo "${BLUE}║${NC}           🧮  ${PROJECT_NAME}  —  Neural Arithmetic Calculator    ${BLUE}║${NC}"
    echo "${BLUE}╚══════════════════════════════════════════════════════════════╝${NC}"
    echo ""
}

print_success() {
    echo "${GREEN}✅ $1${NC}"
}

print_info() {
    echo "${BLUE}ℹ️  $1${NC}"
}

print_warning() {
    echo "${YELLOW}⚠️  $1${NC}"
}

print_error() {
    echo "${RED}❌ $1${NC}"
}

show_help() {
    echo "Usage: ./start.sh [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  --quick, -q     Automatically generate a small dataset and train a"
    echo "                  tiny demo model (~2-3 minutes) so the calculator"
    echo "                  works decently on first launch."
    echo "  --help, -h      Show this help message"
    echo ""
    echo "Examples:"
    echo "  ./start.sh              # Just set up and open the GUI"
    echo "  ./start.sh --quick      # Full first-time experience (recommended)"
    echo ""
}

# Change to the directory where this script lives
# (so users can run it from anywhere, e.g. by double-clicking)
SCRIPT_DIR="${0:A:h}"
cd "$SCRIPT_DIR"

# Parse arguments
QUICK_MODE=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --quick|-q)
            QUICK_MODE=true
            shift
            ;;
        --help|-h)
            show_help
            exit 0
            ;;
        *)
            print_error "Unknown option: $1"
            show_help
            exit 1
            ;;
    esac
done

print_header

# 1. Check for Python 3
if ! command -v python3 &> /dev/null; then
    print_error "Python 3 is not installed or not in PATH."
    echo "Please install Python 3.9+ from https://www.python.org or via Homebrew:"
    echo "  brew install python"
    exit 1
fi

PYTHON_VERSION=$(python3 --version | awk '{print $2}')
print_info "Found Python $PYTHON_VERSION"

# 2. Create virtual environment if it doesn't exist
VENV_DIR=".venv"
VENV_PYTHON="./$VENV_DIR/bin/python"

if [ ! -d "$VENV_DIR" ]; then
    echo ""
    print_info "Creating virtual environment (.venv)..."
    python3 -m venv "$VENV_DIR"
    print_success "Virtual environment created"
else
    print_success "Virtual environment already exists"
fi

# 3. Upgrade pip and install dependencies
echo ""
print_info "Installing / updating dependencies (this may take a few minutes the first time)..."

$VENV_PYTHON -m pip install --upgrade pip wheel setuptools -q

# Use --no-deps and careful install to speed up subsequent runs
if [ -f "requirements.txt" ]; then
    $VENV_PYTHON -m pip install -r requirements.txt --quiet 2>/dev/null || \
    $VENV_PYTHON -m pip install -r requirements.txt
else
    print_error "requirements.txt not found!"
    exit 1
fi

print_success "Dependencies installed"

# 4. Quick-start mode: generate data + train tiny model
if [ "$QUICK_MODE" = true ]; then
    echo ""
    echo "${YELLOW}🚀 Quick-start mode enabled${NC}"
    print_info "Generating small demo dataset (8,000 examples, 1-2 digits)..."

    $VENV_PYTHON -c "
from calc_ai.data_generator import generate_dataset, save_dataset
from pathlib import Path

Path('data').mkdir(exist_ok=True)
probs = generate_dataset(8000, max_digits=2, seed=42)
save_dataset(probs, 'data/quickstart.jsonl')
print(f'Generated {len(probs)} problems')
" 

    print_success "Demo dataset ready"

    echo ""
    print_info "Training tiny model for 3 epochs (~1-3 minutes on Apple Silicon)..."
    echo "   (This gives you a usable calculator without random weights)"

    $VENV_PYTHON -c "
from calc_ai.data_generator import load_dataset
from calc_ai.trainer import TrainingConfig, train
from calc_ai.tokenizer import get_default_tokenizer
from pathlib import Path
import time

train_data = [p.to_dict() for p in load_dataset('data/quickstart.jsonl')[:6800]]
val_data = [p.to_dict() for p in load_dataset('data/quickstart.jsonl')[6800:]]

cfg = TrainingConfig(
    model_preset='tiny',
    epochs=3,
    batch_size=64,
    lr=5e-4,
    output_dir='runs',
    eval_every=99999
)

model, tok, history, ckpt = train(train_data, val_data, cfg, get_default_tokenizer())
print(f'\\nTraining complete! Model saved to: {ckpt}')

# Also copy to a convenient demo location
import shutil
demo_path = Path('examples/demo_model')
demo_path.parent.mkdir(exist_ok=True)
if demo_path.exists():
    shutil.rmtree(demo_path)
shutil.copytree(ckpt, demo_path)
print(f'Copied trained model to examples/demo_model for easy loading')
" 2>&1

    print_success "Demo model trained and ready!"
fi

# 5. Final message + launch the GUI
echo ""
echo "${GREEN}══════════════════════════════════════════════════════════════${NC}"
print_success "${PROJECT_NAME} is ready!"
echo ""
echo "   Launching the GUI now..."
echo ""
echo "   If the browser doesn't open automatically, go to:"
echo "   →  http://127.0.0.1:7860"
echo "   →  or http://localhost:7860"
echo ""
echo "${GREEN}══════════════════════════════════════════════════════════════${NC}"
echo ""

# Small delay so the user can read the message
sleep 1.2

# Launch the app using the venv python (best practice)
exec $VENV_PYTHON app.py --host 127.0.0.1 --port 7860