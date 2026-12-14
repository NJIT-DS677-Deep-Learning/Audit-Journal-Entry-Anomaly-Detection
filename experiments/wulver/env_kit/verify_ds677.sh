#!/bin/bash -l
#SBATCH --job-name=ds677_verify
#SBATCH --output=%x.%j.out
#SBATCH --partition=course_gpu
#SBATCH --account=2026-fall-ds-677-ikoutis-mr2262
#SBATCH --qos=course
#SBATCH --time=00:15:00
#SBATCH --ntasks=2
#SBATCH --gres=gpu:a100_10g:1

module load CUDA
module load Miniforge3
source $(conda info --base)/etc/profile.d/conda.sh
conda activate /course/2026/fall/ds/677/ikoutis/mr2262/envs/ds677

echo "=== Environment ==="
which python
python --version
echo

echo "=== Core imports & versions ==="
python - <<'PY'
import importlib
pkgs = [
    "numpy", "scipy", "pandas", "sklearn",
    "matplotlib", "seaborn", "plotly",
    "torch", "torchvision", "torchaudio",
    "lightning", "torchmetrics", "einops",
    "transformers", "datasets", "accelerate", "safetensors",
    "pyarrow", "tensorboard", "wandb",
]
w = max(len(p) for p in pkgs)
for name in pkgs:
    try:
        m = importlib.import_module(name)
        print(f"  {name:<{w}}  {getattr(m, '__version__', 'n/a')}")
    except Exception as e:
        print(f"  {name:<{w}}  IMPORT FAILED: {type(e).__name__}: {e}")
PY
echo

echo "=== CUDA / GPU check ==="
python - <<'PY'
import torch
print("torch.__version__   :", torch.__version__)
print("torch.version.cuda  :", torch.version.cuda)
print("cuda.is_available() :", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device 0 name       :", torch.cuda.get_device_name(0))
PY
echo

echo "=== GPU compute smoke test ==="
python - <<'PY'
import torch, time
assert torch.cuda.is_available(), "CUDA not available on the assigned node"
dev = torch.device("cuda")
a = torch.randn(4096, 4096, device=dev)
b = torch.randn(4096, 4096, device=dev)
torch.cuda.synchronize(); t0 = time.time()
c = a @ b
torch.cuda.synchronize()
print(f"4096x4096 matmul: {time.time()-t0:.3f} s, shape {tuple(c.shape)}")
x = torch.randn(1024, 1024, device=dev, requires_grad=True)
(x * x).sum().backward()
print(f"autograd OK, grad norm: {x.grad.norm().item():.3f}")
PY
echo

echo "=== All checks passed ==="
