#!/usr/bin/env bash

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

source "$PROJECT_ROOT/ai/.venv/bin/activate"

NVIDIA_LIB="$("$VIRTUAL_ENV/bin/python" -c \
'import os, site; print(os.path.join(site.getsitepackages()[0], "nvidia"))')"

export LD_LIBRARY_PATH="$NVIDIA_LIB/cudnn/lib:$NVIDIA_LIB/cublas/lib:$NVIDIA_LIB/cuda_runtime/lib:$NVIDIA_LIB/cusolver/lib:$NVIDIA_LIB/cusparse/lib:$NVIDIA_LIB/curand/lib:$NVIDIA_LIB/nvjitlink/lib:/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

echo "TomatoDoc AI environment activated."
