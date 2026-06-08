# AutoDL Graph Environment Image

This repository defines an AutoDL-compatible CUDA image for the local `graph`
environment used by the fraud detection ablation experiments.

## Core Versions

- CUDA runtime: 11.8
- Python: 3.9
- PyTorch: 2.1.2+cu118
- DGL: 2.2.1+cu118
- torchdata: 0.7.1
- scikit-learn: 1.6.1
- NumPy: 1.26.4
- SciPy: 1.13.1

## AutoDL Publish Fields

- GitHub repository: `<your-github-user>/autodl-graph-image`
- Image name: `graph-cu118`
- Description: `CUDA 11.8 + conda graph environment for Yelp/Amazon fraud ablation experiments`

## After Starting a Container

```bash
conda activate graph
python - <<'PY'
import dgl
import torch
print(torch.__version__, torch.version.cuda, torch.cuda.is_available())
print(dgl.__version__)
PY
```

The experiment code should be uploaded separately or mounted into the container.
