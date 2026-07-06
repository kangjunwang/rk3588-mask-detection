#!/usr/bin/env bash
set -euo pipefail

# Run inside WSL Ubuntu.

set_apt_mirror() {
  local codename
  codename="$(. /etc/os-release && echo "$VERSION_CODENAME")"
  sudo cp /etc/apt/sources.list "/etc/apt/sources.list.bak.$(date +%Y%m%d%H%M%S)" 2>/dev/null || true
  sudo tee /etc/apt/sources.list >/dev/null <<EOF
deb https://mirrors.tuna.tsinghua.edu.cn/ubuntu/ ${codename} main restricted universe multiverse
deb https://mirrors.tuna.tsinghua.edu.cn/ubuntu/ ${codename}-updates main restricted universe multiverse
deb https://mirrors.tuna.tsinghua.edu.cn/ubuntu/ ${codename}-backports main restricted universe multiverse
deb https://mirrors.tuna.tsinghua.edu.cn/ubuntu/ ${codename}-security main restricted universe multiverse
EOF
}

set_apt_mirror
sudo apt update
sudo apt install -y \
  git wget curl \
  libglib2.0-0 libgl1 libsm6 libxrender1 libxext6

# New Ubuntu releases may not provide python3.10 through apt. RKNN-Toolkit2
# 2.3.2 commonly uses a cp310 wheel, so create Python 3.10 with Conda.
# Use Tsinghua's Miniconda mirror instead of GitHub-hosted Miniforge.
if [ ! -d "$HOME/miniconda3" ]; then
  rm -f /tmp/Miniconda3-Linux-x86_64.sh
  wget -O /tmp/Miniconda3-Linux-x86_64.sh \
    https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/Miniconda3-latest-Linux-x86_64.sh
  bash /tmp/Miniconda3-Linux-x86_64.sh -b -p "$HOME/miniconda3"
fi

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda config --remove-key channels 2>/dev/null || true
conda config --add default_channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
conda config --add default_channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/r
conda config --add default_channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/msys2
conda config --set custom_channels.conda-forge https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud
conda config --add channels defaults
conda config --add channels conda-forge
conda config --set show_channel_urls yes
conda config --set channel_priority strict
if ! conda env list | awk '{print $1}' | grep -qx rknn232; then
  conda create -y -n rknn232 python=3.10
fi
conda activate rknn232

python -m pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
python -m pip config set install.trusted-host pypi.tuna.tsinghua.edu.cn

python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple --upgrade pip wheel
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple "setuptools<81"

# RKNN-Toolkit2 2.3.2 has known incompatibility with very new ONNX versions.
# Use an onnxruntime wheel that imports cleanly on recent WSL/Ubuntu, while
# keeping protobuf within RKNN-Toolkit2 2.3.2's supported range.
python -m pip install \
  -i https://pypi.tuna.tsinghua.edu.cn/simple \
  numpy==1.26.4 \
  protobuf==4.25.4 \
  onnx==1.17.0 \
  onnxruntime==1.18.1 \
  opencv-python==4.10.0.84 \
  scipy tqdm ruamel.yaml psutil fast-histogram

LOCAL_RKNN_WHL="rknn_toolkit2-2.3.2-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
if [ -f "$LOCAL_RKNN_WHL" ]; then
  python -m pip install "$LOCAL_RKNN_WHL"
else
  python -m pip install \
    https://github.com/airockchip/rknn-toolkit2/raw/master/rknn-toolkit2/packages/x86_64/rknn_toolkit2-2.3.2-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
fi

python - <<'PY'
from rknn.api import RKNN
import onnx
print("RKNN-Toolkit2 import OK")
print("ONNX:", onnx.__version__)
PY

echo ""
echo "Activate later with:"
echo "  source ~/miniconda3/etc/profile.d/conda.sh && conda activate rknn232"
echo ""
echo "Project path in WSL is usually:"
echo "  /mnt/d/kangkang/mask_detection"
