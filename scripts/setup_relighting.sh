#!/usr/bin/env bash
# Run with a Python environment that already provides CUDA-enabled PyTorch.
set -euo pipefail
relight_repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
relight_venv_dir="${1:?Usage: bash scripts/setup_relighting.sh /absolute/path/to/new/venv}"
if [[ "$relight_venv_dir" != /* ]]; then
  echo 'The venv path must be absolute.' >&2
  exit 2
fi
cd "$relight_repo_dir"
python -c 'import torch; assert torch.version.cuda, "Install CUDA-enabled PyTorch first"; print(torch.__version__, torch.version.cuda)'
if [[ ! -e "$relight_venv_dir" ]]; then python -m venv --system-site-packages "$relight_venv_dir"; fi
relight_python="$relight_venv_dir/bin/python"
"$relight_python" -m pip install -r requirements-relighting.txt
git submodule update --init submodules/FlowEdit submodules/simple-knn submodules/diff-gaussian-rasterization-depth third_party/GS-IR
apply_once() {
  local target_dir="$1" patch_file="$2"
  if git -C "$target_dir" apply --check "$patch_file"; then
    git -C "$target_dir" apply "$patch_file"
  elif git -C "$target_dir" apply --reverse --check "$patch_file"; then
    echo "Already applied: $patch_file"
  else
    echo "Patch conflicts; preserve local edits and inspect $target_dir" >&2
    return 1
  fi
}
apply_once "$relight_repo_dir/third_party/GS-IR" "$relight_repo_dir/patches/gsir-cuda12-cstdint.patch"
apply_once "$relight_repo_dir/submodules/diff-gaussian-rasterization-depth" "$relight_repo_dir/patches/skyfall-cuda12-cstdint.patch"
relight_nv_dir="$relight_repo_dir/third_party/GS-IR/submodules/nvdiffrast"
relight_nv_commit=253ac4fcea7de5f396371124af597e6cc957bfae
if [[ ! -d "$relight_nv_dir/.git" ]]; then
  git clone https://github.com/NVlabs/nvdiffrast.git "$relight_nv_dir"
fi
if [[ "$(git -C "$relight_nv_dir" rev-parse HEAD)" != "$relight_nv_commit" ]]; then
  if [[ -n "$(git -C "$relight_nv_dir" status --porcelain)" ]]; then
    echo 'nvdiffrast has local changes; refusing to change its revision.' >&2
    exit 1
  fi
  git -C "$relight_nv_dir" fetch origin "$relight_nv_commit"
  git -C "$relight_nv_dir" checkout --detach "$relight_nv_commit"
fi
export MAX_JOBS="${MAX_JOBS:-8}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0}"
: "${CUDA_HOME:?Set CUDA_HOME to the toolkit matching PyTorch (tested /usr/local/cuda-12.8)}"
"$relight_python" -m pip install --no-build-isolation ./submodules/simple-knn ./submodules/diff-gaussian-rasterization-depth ./third_party/GS-IR/submodules/diff-gaussian-rasterization ./third_party/GS-IR/gs-ir "$relight_nv_dir"
"$relight_python" -m unittest discover -s tests -p 'test_chaos_relight_*.py' -v
echo 'CPU tests complete; GPU rendering/editing tests have not run.'
