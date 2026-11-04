#!/bin/bash

curl -O https://repo.anaconda.com/archive/Anaconda3-2025.12-2-Linux-x86_64.sh

bash Anaconda3-2025.12-2-Linux-x86_64.sh -b

echo 'export PATH="$HOME/anaconda3/bin:$PATH"' >> ~/.bashrc

eval "$(~/anaconda3/bin/conda shell.bash hook)"

pip install EconModel Consav
pip install nvidia-ml-py
pip install line_profiler
pip install papermill
pip install -U nvidia-cublas
pip install -U "jax[cuda13]"
pip install flax optax optimistix

exec bash