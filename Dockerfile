FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV CONDA_DIR=/opt/conda
ENV PATH=${CONDA_DIR}/bin:${PATH}

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    build-essential \
    git \
    wget \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN wget -q https://repo.anaconda.com/miniconda/Miniconda3-py39_25.9.1-3-Linux-x86_64.sh -O /tmp/miniconda.sh \
    && bash /tmp/miniconda.sh -b -p ${CONDA_DIR} \
    && rm /tmp/miniconda.sh \
    && conda clean -afy

RUN conda create -y -n graph python=3.9 pip=25.3 \
    && conda clean -afy

SHELL ["conda", "run", "-n", "graph", "/bin/bash", "-c"]

RUN python -m pip install --no-cache-dir \
    torch==2.1.2+cu118 \
    torchvision==0.16.2+cu118 \
    torchaudio==2.1.2+cu118 \
    --index-url https://download.pytorch.org/whl/cu118

RUN python -m pip install --no-cache-dir \
    dgl==2.2.1+cu118 \
    -f https://data.dgl.ai/wheels/torch-2.1/cu118/repo.html

RUN python -m pip install --no-cache-dir \
    torch-scatter==2.1.2+pt21cu118 \
    torch-sparse==0.6.18+pt21cu118 \
    torch-cluster==1.6.3+pt21cu118 \
    torch-spline-conv==1.2.2+pt21cu118 \
    -f https://data.pyg.org/whl/torch-2.1.0+cu118.html

COPY requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements.txt \
    && python - <<'PY'
import dgl
import sklearn
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("dgl", dgl.__version__)
print("sklearn", sklearn.__version__)
PY

WORKDIR /root
CMD ["/bin/bash"]
