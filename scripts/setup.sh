#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
conda_executable="${CONDA_EXE:-$HOME/miniconda3/bin/conda}"
conda_base="$("$conda_executable" info --base)"
prefix="$conda_base/envs/omni-align-engineering"
export PIP_CACHE_DIR="$PWD/.cache/pip"
if [[ ! -x "$prefix/bin/python" ]]; then
    if [[ -x "$conda_base/envs/omni-align/bin/python" ]]; then
        "$conda_executable" create --copy -y -p "$prefix" --clone "$conda_base/envs/omni-align"
        "$prefix/bin/python" -m pip uninstall -y omni-align-lab
    else
        "$conda_executable" create -y -p "$prefix" python=3.12 pip
    fi
fi
"$prefix/bin/python" -m pip install -e '.[dev]'
"$prefix/bin/python" -m pip check
"$prefix/bin/python" -c 'import sys,torch,transformers,peft,trl,datasets; print(sys.executable); print("torch",torch.__version__,"transformers",transformers.__version__,"peft",peft.__version__,"trl",trl.__version__,"datasets",datasets.__version__); print("CUDA",torch.cuda.is_available())'
