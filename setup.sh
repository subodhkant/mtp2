#!/bin/bash
# Setup script for Writer-Adaptive Page-Level HTR

set -e  # Exit on error

echo "=============================================="
echo "Writer-Adaptive Page-Level HTR Setup"
echo "=============================================="

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${GREEN}[✓]${NC} $1"
}

print_error() {
    echo -e "${RED}[✗]${NC} $1"
}

print_info() {
    echo -e "${YELLOW}[i]${NC} $1"
}

# Check Python version
print_info "Checking Python version..."
python_version=$(python --version 2>&1 | awk '{print $2}')
required_version="3.8"

if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" != "$required_version" ]; then 
    print_error "Python $required_version or higher is required. Found: $python_version"
    exit 1
else
    print_status "Python version: $python_version"
fi

# Check if CUDA is available
print_info "Checking CUDA availability..."
if command -v nvidia-smi &> /dev/null; then
    cuda_version=$(nvidia-smi | grep "CUDA Version" | awk '{print $9}')
    print_status "CUDA detected: $cuda_version"
    USE_CUDA=true
else
    print_info "No CUDA detected. Will use CPU version."
    USE_CUDA=false
fi

# Create virtual environment
print_info "Creating virtual environment..."
if [ ! -d "venv" ]; then
    python -m venv venv
    print_status "Virtual environment created"
else
    print_info "Virtual environment already exists"
fi

# Activate virtual environment
source venv/bin/activate
print_status "Virtual environment activated"

# Upgrade pip
print_info "Upgrading pip..."
pip install --upgrade pip wheel setuptools
print_status "Pip upgraded"

# Install PyTorch
print_info "Installing PyTorch..."
if [ "$USE_CUDA" = true ]; then
    # Install CUDA version
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
    print_status "PyTorch (CUDA) installed"
else
    # Install CPU version
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
    print_status "PyTorch (CPU) installed"
fi

# Install other requirements
print_info "Installing other dependencies..."
pip install -r requirements.txt
print_status "Dependencies installed"

# Create necessary directories
print_info "Creating project directories..."
mkdir -p checkpoints
mkdir -p data
mkdir -p results
mkdir -p logs
print_status "Directories created"

# Download sample data (optional)
read -p "Download sample toy dataset? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    print_info "Creating toy dataset..."
    python -c "from example_usage import create_toy_dataset; create_toy_dataset()"
    print_status "Toy dataset created"
fi

# Test installation
print_info "Testing installation..."
python -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA version: {torch.version.cuda}')
    print(f'GPU: {torch.cuda.get_device_name(0)}')
" && print_status "Installation test passed"

# Create default config if not exists
if [ ! -f "configs/default.yaml" ]; then
    print_info "Default config already exists"
else
    print_status "Config file exists"
fi

echo ""
echo "=============================================="
echo -e "${GREEN}Setup Complete!${NC}"
echo "=============================================="
echo ""
echo "Next steps:"
echo "  1. Activate environment: source venv/bin/activate"
echo "  2. Run example: python example_usage.py"
echo "  3. Train model: python train.py --data_root /path/to/data"
echo "  4. Run inference: python inference.py --model checkpoints/best_model.pt ..."
echo ""
echo "Documentation:"
echo "  - README.md: General usage"
echo "  - RESEARCH_SUMMARY.md: Technical details"
echo "  - example_usage.py: Complete workflow example"
echo ""
print_info "Enjoy using Writer-Adaptive Page-Level HTR!"
