# GPU training image

Build context for the *Train deep model (GPU job)* launcher: Python + PyTorch (CUDA 12.8) + pandas +
scikit-learn, built by Renku's buildpacks from `requirements.txt`. The code itself is not baked in: the
job runs `src/train_gpu.py` from the repository Renku clones into the job, so code changes don't need a
rebuild (dependency changes do).
