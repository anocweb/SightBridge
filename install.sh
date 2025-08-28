#!/bin/bash
set -e

# Detect distribution
if command -v pacman &> /dev/null; then
    DISTRO="arch"
elif command -v dnf &> /dev/null; then
    DISTRO="fedora"
elif command -v apt &> /dev/null; then
    DISTRO="ubuntu"
else
    echo "Unsupported distribution"
    exit 1
fi

# Install system packages
case $DISTRO in
    arch)
        sudo pacman -S --needed python python-pip python-virtualenv tesseract tesseract-data-eng espeak-ng
        ;;
    fedora)
        sudo dnf install -y python3 python3-pip python3-virtualenv tesseract espeak-ng espeak-ng-devel
        ;;
    ubuntu)
        sudo apt update && sudo apt install -y python3 python3-pip python3-venv tesseract-ocr tesseract-ocr-eng espeak-ng espeak-ng-data
        ;;
esac

# Create virtual environment if not exists
if [ ! -d "venv" ]; then
    python3 -m venv venv
fi

# Activate and install packages
source venv/bin/activate
pip install -r requirements.txt

echo "Installation complete. Run: ./run_venv.sh"