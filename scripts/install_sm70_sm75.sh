#!/usr/bin/env bash
# DRAFT. Reproduces the production state "prod-v18" of github.com/Peuqui/1Cat-vLLM
# (branch prod-v18, commit 409ee2cf7, tag verified-2026-12-16-prod-v18-triton-release) on a host with
# Volta (SM70) and/or Turing (SM75) cards. See docs/install-sm70-sm75.md for the explanation.
#
# Usage:  scripts/install_sm70_sm75.sh [step ...]
# Steps (default: all, in this order):
#   check venv torch clone deps triton install fa2sm75 selftest envfile
# Every step is idempotent: a finished artefact is detected and skipped. FORCE=1 redoes the
# native builds (install, fa2sm75, triton).
#
# Nothing is installed system-wide. Everything goes below $PREFIX (the caches of pip, ccache and Triton live in your home directory). Network access is needed
# (GitHub, PyPI, download.pytorch.org; with TRITON_FROM_SOURCE=1 also the LLVM/ptxas downloads of the Triton build).
set -euo pipefail

# ---------------------------------------------------------------- variables
PREFIX=${PREFIX:-$HOME/1cat-vllm}                  # everything lives below this directory
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.8}       # CUDA 12.8 toolkit with nvcc
REQUIRED_NVCC_RELEASE=${REQUIRED_NVCC_RELEASE:-12.8}
ARCHS=${ARCHS:-"7.0 7.5"}                          # card generations present: "7.0", "7.5" or "7.0 7.5"
JOBS=${JOBS:-4}                                    # parallel compile jobs; 4 is what we use on 30 GiB RAM / 16 threads
MIN_FREE_GB=${MIN_FREE_GB:-30}                     # free space required below $PREFIX before building (trial install used 15 GB plus build temporaries)
FORCE=${FORCE:-0}

PYTHON=${PYTHON:-python3.12}                       # interpreter used to create the venv
TORCH_VERSION=${TORCH_VERSION:-2.10.0}
TORCHVISION_VERSION=${TORCHVISION_VERSION:-0.25.0}
TORCHAUDIO_VERSION=${TORCHAUDIO_VERSION:-2.10.0}
TORCH_INDEX_URL=${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}

REPO_URL=${REPO_URL:-https://github.com/Peuqui/1Cat-vLLM.git}
REPO_TAG=${REPO_TAG:-verified-2026-12-16-prod-v18-triton-release}
REPO_BASE_COMMIT=${REPO_BASE_COMMIT:-409ee2cf7}  # verified production commit; the tag may add only the installation files on top
VLLM_VERSION_OVERRIDE=${VLLM_VERSION_OVERRIDE:-1.6.1+prod.v18}  # setuptools-scm cannot derive a version in a tag checkout

TRITON_REPO_URL=${TRITON_REPO_URL:-https://github.com/Peuqui/triton.git}
TRITON_TAG=${TRITON_TAG:-v3.6.0-sm7x.2adbae8bc2}    # GitHub release of github.com/Peuqui/triton
TRITON_COMMIT=${TRITON_COMMIT:-2adbae8bc2}
TRITON_WHEEL_NAME=${TRITON_WHEEL_NAME:-triton-3.6.0+sm7x.2adbae8bc2-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl}
TRITON_WHEEL_SHA256=${TRITON_WHEEL_SHA256:-7b11b73c51d9cd8c7f494c001785ab0c1d78edb0db994dbfb82224b86d909bf1}
TRITON_FROM_SOURCE=${TRITON_FROM_SOURCE:-0}        # 0 = install the release wheel; 1 = build the wheel from $TRITON_TAG
TRITON_USE_CLANG=${TRITON_USE_CLANG:-1}            # only for TRITON_FROM_SOURCE=1: 1 = clang + lld (as the release); 0 = default toolchain

RUN_GPU_CHECK=${RUN_GPU_CHECK:-0}                  # 1 = selftest also touches the visible GPUs (tl.dot lowering probe)

VENV=${VENV:-$PREFIX/venv}
SRC=${SRC:-$PREFIX/src/1Cat-vLLM}
TRITON_SRC=$PREFIX/src/triton
TRITON_WHEEL_DIR=$PREFIX/build/triton-wheel
FA2_SM75_SRC=$PREFIX/src/flash-attention-sm75
FA2_SM75_BUILD=$PREFIX/build/fa2-sm75
ENV_FILE=${ENV_FILE:-$PREFIX/env.sh}
DEFAULT_STEPS=(check venv torch clone deps triton install fa2sm75 selftest envfile)

# ---------------------------------------------------------------- helpers
log() { printf '##### %s %s\n' "$(date +%H:%M:%S)" "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
has_arch() { [[ " $ARCHS " == *" $1 "* ]]; }
vpy() { "$VENV/bin/python" "$@"; }
vpip() { "$VENV/bin/python" -m pip "$@"; }

export_build_env() {
  # Same environment as build_prtree_2026-12-05.sh: TORCH_CUDA_ARCH_LIST=7.0 even for Turing hosts (the sm_75
  # kernels are compiled from sources that carry their own sm_75 gencode flags, see CMakeLists.txt "Turing runs
  # this family through binary compatibility"); the Volta flash attention gets both architectures.
  local cccl="$VENV/lib/python3.12/site-packages/nvidia/cuda_cccl/include"
  export PATH="$VENV/bin:$CUDA_HOME/bin:$PATH"
  export CUDA_HOME
  export TORCH_CUDA_ARCH_LIST=7.0
  export FLASH_ATTN_V100_CUDA_ARCH_LIST
  FLASH_ATTN_V100_CUDA_ARCH_LIST=$(echo "$ARCHS" | tr ' ' ';')
  export MAX_JOBS=$JOBS
  export VLLM_VERSION_OVERRIDE
  export CMAKE_ARGS=-DFETCHCONTENT_UPDATES_DISCONNECTED=ON
  # The editable build (pip, setuptools) works in a temporary directory; keep it below PREFIX so that the disk check
  # covers it and the usually small /tmp is not used.
  mkdir -p "$PREFIX/tmp"
  export TMPDIR="$PREFIX/tmp"
  # TODO(unverified): the production recipe puts the pip CCCL headers (12.9.27) on CPATH; the reason is not recorded
  # in our scripts. Kept to stay identical to production. A full CUDA 12.8 toolkit ships its own CCCL.
  [ -d "$cccl" ] && export CPATH="$cccl${CPATH:+:$CPATH}"
  if command -v ccache >/dev/null 2>&1; then
    export CCACHE_BASEDIR=$PREFIX CCACHE_NOHASHDIR=true
  fi
}

# ---------------------------------------------------------------- steps
step_check() {
  log "checking prerequisites"
  [ -x "$CUDA_HOME/bin/nvcc" ] || die "no nvcc in CUDA_HOME=$CUDA_HOME"
  local release
  release=$("$CUDA_HOME/bin/nvcc" --version | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p')
  [ "$release" = "$REQUIRED_NVCC_RELEASE" ] || die "nvcc release is '$release', production uses $REQUIRED_NVCC_RELEASE"
  command -v "$PYTHON" >/dev/null || die "$PYTHON not found (Python 3.12 required)"
  [ "$("$PYTHON" -c 'import sys; print("%d.%d" % sys.version_info[:2])')" = 3.12 ] || die "$PYTHON is not Python 3.12"
  local tool
  for tool in git patch gcc g++ curl sha256sum; do command -v "$tool" >/dev/null || die "missing tool: $tool"; done
  "$PYTHON" -c 'import ensurepip, venv' 2>/dev/null || die "$PYTHON cannot create a venv (Debian/Ubuntu: install python3.12-venv)"
  # TODO(inferred, not from our scripts): Triton compiles small C launcher stubs at run time and needs Python.h.
  [ -e "$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_paths()["include"])')/Python.h" ] \
    || die "Python.h missing (install the python3.12 development headers)"
  if [ "$TRITON_FROM_SOURCE" = 1 ] && [ "$TRITON_USE_CLANG" = 1 ]; then
    for tool in clang clang++ ld.lld; do command -v "$tool" >/dev/null || die "missing tool for the Triton build: $tool (or set TRITON_USE_CLANG=0)"; done
  fi
  mkdir -p "$PREFIX"
  local free
  free=$(df --output=avail -BG "$PREFIX" | tail -1 | tr -dc '0-9')
  [ "$free" -ge "$MIN_FREE_GB" ] || die "only $free GB free below $PREFIX, need $MIN_FREE_GB"
  if command -v nvidia-smi >/dev/null 2>&1; then
    log "visible cards:"; nvidia-smi --query-gpu=index,name,compute_cap,driver_version --format=csv,noheader || true
  else
    log "nvidia-smi not found: the build works without a card, running the models does not"
  fi
  log "ok: nvcc $release, $("$PYTHON" -V), $free GB free, ARCHS='$ARCHS', JOBS=$JOBS"
}

step_venv() {
  [ -x "$VENV/bin/python" ] && { log "venv exists: $VENV"; return; }
  log "creating venv $VENV"
  "$PYTHON" -m venv "$VENV"
  vpip install --upgrade pip
}

step_torch() {
  if [ "$(vpy -c 'import torch; print(torch.__version__)' 2>/dev/null || true)" = "${TORCH_VERSION}+cu128" ]; then
    log "torch ${TORCH_VERSION}+cu128 already installed"; return
  fi
  log "installing torch $TORCH_VERSION (cu128)"
  vpip install "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" "torchaudio==$TORCHAUDIO_VERSION" \
    --index-url "$TORCH_INDEX_URL"
}

step_clone() {
  if [ ! -d "$SRC/.git" ]; then
    log "cloning $REPO_URL at $REPO_TAG"
    mkdir -p "$(dirname "$SRC")"
    git clone --branch "$REPO_TAG" "$REPO_URL" "$SRC"
  fi
  local head
  head=$(git -C "$SRC" rev-parse HEAD)
  # A commit cannot name itself, so the check is: nothing differs from the verified commit except these two files.
  git -C "$SRC" diff --quiet "$REPO_BASE_COMMIT" HEAD -- . ':!scripts/install_sm70_sm75.sh' ':!docs/install-sm70-sm75.md' \
    || die "$SRC ($head) differs from the verified commit $REPO_BASE_COMMIT"
  [ -z "$(git -C "$SRC" status --porcelain --untracked-files=no)" ] || die "$SRC has local modifications"
  log "source at $head"
}

write_constraints() {
  # Versions of the packages in our production venv that the requirements files leave open (pip list of that venv).
  # Used for the build requirements and, through PIP_CONSTRAINT, for the dependencies the editable install resolves.
  cat > "$PREFIX/constraints.txt" <<'CONSTRAINTS'
cmake==4.4.3
ninja==1.13.2
setuptools==80.10.2
setuptools-scm==10.2.3
setuptools-rust==1.13.0
numpy==2.3.5
transformers==5.16.1
quack-kernels==0.5.0
CONSTRAINTS
}

step_deps() {
  log "installing the build requirements"
  write_constraints
  vpip install -c "$PREFIX/constraints.txt" -r "$SRC/requirements/build/cuda.txt"
  # The build puts these CCCL headers on CPATH like our production build (version 12.9.27). The runtime requirement of the
  # fork itself (setup.py) is nvidia-cuda-cccl-cu12==12.8.90; the install step replaces this version by that one afterwards.
  vpip install nvidia-cuda-cccl-cu12==12.9.27
  [ "$(vpy -c 'import torch; print(torch.__version__)')" = "${TORCH_VERSION}+cu128" ] || die "torch was changed by the dependency install"
}

triton_installed_version() {
  vpy -c 'import importlib.metadata as m; print(m.version("triton"))' 2>/dev/null || true
}

step_triton() {
  local wanted_suffix="+sm7x.${TRITON_COMMIT}"
  if [[ "$(triton_installed_version)" == *"$wanted_suffix" ]] && [ "$FORCE" != 1 ]; then
    log "Triton $(triton_installed_version) already installed in the venv"; return
  fi
  rm -rf "$TRITON_WHEEL_DIR"; mkdir -p "$TRITON_WHEEL_DIR"
  if [ "$TRITON_FROM_SOURCE" = 1 ]; then
    build_triton_wheel "$wanted_suffix"
  else
    local url="${TRITON_REPO_URL%.git}/releases/download/$TRITON_TAG/$TRITON_WHEEL_NAME"
    log "downloading the Triton release wheel $url"
    curl -fL --retry 3 -o "$TRITON_WHEEL_DIR/$TRITON_WHEEL_NAME" "$url"
    echo "$TRITON_WHEEL_SHA256  $TRITON_WHEEL_DIR/$TRITON_WHEEL_NAME" | sha256sum -c - >/dev/null \
      || die "SHA-256 of $TRITON_WHEEL_NAME does not match $TRITON_WHEEL_SHA256"
  fi
  # The wheel replaces the stock triton 3.6.0 that the dependency step installed. Its version 3.6.0+sm7x.<commit>
  # still satisfies the triton==3.6.0 pin of torch (a local version label matches a pin without one).
  # The triton_kernels package of the Triton source is deliberately not installed: production does not load it.
  vpip install --no-deps --force-reinstall "$TRITON_WHEEL_DIR"/*.whl
  [[ "$(triton_installed_version)" == *"$wanted_suffix" ]] || die "the venv does not report Triton $wanted_suffix"
  log "Triton $(triton_installed_version) installed in the venv"
}

build_triton_wheel() {  # version suffix
  export_build_env
  if [ ! -d "$TRITON_SRC/.git" ]; then
    log "cloning $TRITON_REPO_URL at $TRITON_TAG"
    mkdir -p "$(dirname "$TRITON_SRC")"
    git clone --depth 1 --branch "$TRITON_TAG" "$TRITON_REPO_URL" "$TRITON_SRC"
  fi
  [[ "$(git -C "$TRITON_SRC" rev-parse HEAD)" == "$TRITON_COMMIT"* ]] || die "Triton source is not at $TRITON_COMMIT"
  # Recipe of build_triton_wheel_2026-11-02.sh: pip wheel, MAX_JOBS, clang + lld, version suffix. Difference: this builds
  # on the host, the release wheel was built in a manylinux_2_28 container (and auditwheel-repaired).
  log "building the Triton wheel (downloads a prebuilt LLVM, takes a while)"
  TRITON_BUILD_WITH_CLANG_LLD=$TRITON_USE_CLANG \
  TRITON_WHEEL_VERSION_SUFFIX="$1" \
    vpip wheel "$TRITON_SRC" --no-deps -w "$TRITON_WHEEL_DIR"
}

step_fa2sm75() {
  has_arch 7.5 || { log "no Turing card in ARCHS, skipping FA2-sm75"; return; }
  local target="$SRC/vllm/vllm_flash_attn/_vllm_fa2_C_sm75.abi3.so"
  if [ -e "$target" ] && [ "$FORCE" != 1 ]; then log "FA2-sm75 exists"; return; fi
  export_build_env
  # A TORCH_CUDA_ARCH_LIST=7.0 build does not build the sm75 FA2 at all (setup.py: only if the list contains 7.5), and
  # build_prtree_2026-12-05.sh copies the library from the previous production tree. Here it is built from the same pin and
  # with the same CMake arguments as cmake/external_projects/vllm_flash_attn_sm75.cmake (an ExternalProject in the 7.5 build).
  local cmake_file="$SRC/cmake/external_projects/vllm_flash_attn_sm75.cmake" commit repo
  commit=$(sed -n 's/^set(VLLM_FLASH_ATTN_SM75_COMMIT \([0-9a-f]*\)).*/\1/p' "$cmake_file")
  repo=$(sed -n 's/^ *GIT_REPOSITORY \(.*\)$/\1/p' "$cmake_file")
  [ -n "$commit" ] && [ -n "$repo" ] || die "cannot read the FA2-sm75 pin from $cmake_file"
  if [ ! -d "$FA2_SM75_SRC/.git" ]; then
    log "cloning $repo"
    mkdir -p "$(dirname "$FA2_SM75_SRC")"
    git clone "$repo" "$FA2_SM75_SRC"
  fi
  git -C "$FA2_SM75_SRC" checkout -q "$commit"
  git -C "$FA2_SM75_SRC" submodule update --init --recursive csrc/cutlass
  log "configuring and building FA2-sm75 at $commit"
  cmake -S "$FA2_SM75_SRC" -B "$FA2_SM75_BUILD" -G Ninja \
    -DPython_EXECUTABLE="$VENV/bin/python" -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$(vpy -c 'import torch; print(torch.utils.cmake_prefix_path)')" \
    -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCUDA_ARCHS=7.5 \
    -DFA2_ENABLED=ON -DFA3_ENABLED=OFF -DVLLM_FA2_OUTPUT_NAME=_vllm_fa2_C_sm75
  nice -n 10 cmake --build "$FA2_SM75_BUILD" --target _vllm_fa2_C -j "$JOBS"
  cp -p "$FA2_SM75_BUILD/_vllm_fa2_C_sm75.abi3.so" "$target"
  log "installed $target"
}

step_install() {
  if [ -e "$SRC/vllm/_C.abi3.so" ] && [ "$(vpip show 1cat-vllm 2>/dev/null | wc -l)" -gt 0 ] && [ "$FORCE" != 1 ]; then
    log "fork built and installed, skipping (FORCE=1 rebuilds)"; return
  fi
  export_build_env
  # One pass: the editable install runs setup.py build_ext in place (it compiles everything), installs the runtime
  # requirements and registers the package, its entry points and the vllm, flash_attn_v100 and flash_qla mappings. A separate "setup.py build_ext" before it would build
  # all libraries a second time (measured in the trial install: both passes took about an hour each).
  # cutlass (v4.4.2), the Volta flash attention (pinned commit plus our patches) and triton_kernels are fetched by CMake
  # FetchContent. Production pointed VLLM_CUTLASS_SRC_DIR / VLLM_FLASH_ATTN_SRC_DIR / TRITON_KERNELS_SRC_DIR at local
  # copies of the same pins to stay offline; the fetched content is the same.
  # The Rust frontend (vllm-rs) is not part of production and is not built.
  log "building and installing the fork in place (JOBS=$JOBS, TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST, flash-attention-v100: $FLASH_ATTN_V100_CUDA_ARCH_LIST)"
  # No --no-deps: setup.py computes the runtime requirements itself for CUDA 12 / SM70 (cu12 extras, nvidia-cuda-nvcc-cu12,
  # the cu128 PyTorch wheels), so the installed set is the one the fork defines.
  (cd "$SRC" && PIP_CONSTRAINT="$PREFIX/constraints.txt" nice -n 10 "$VENV/bin/python" -m pip install --no-build-isolation -e .)
  [ -e "$SRC/vllm/_C.abi3.so" ] || die "the build finished without vllm/_C.abi3.so"
  log "build and install done"
}

step_selftest() {
  log "selftest: imports and operator check (CPU only)"
  local sm75=0
  has_arch 7.5 && sm75=1
  # Same operator list as the library check in chain_ab_r38_dsv4_2026-12-14.sh.
  CUDA_VISIBLE_DEVICES= vpy - "$SRC" "$VENV" "$sm75" "+sm7x.${TRITON_COMMIT}" <<'PY'
import os
import sys

import torch

import vllm
import vllm._C  # noqa: F401
import vllm._C_stable_libtorch  # noqa: F401
import vllm._moe_C  # noqa: F401

tree, venv, expect_sm75, triton_suffix = sys.argv[1], sys.argv[2], sys.argv[3] == "1", sys.argv[4]
assert vllm.__file__.startswith(tree + "/"), vllm.__file__
ops = (
    "skinny_moe_qpn_sm70", "skinny_moe_qpn_w13_silu_sm70", "skinny_moe_qpn_prefill_sm70", "csf32_expand_sm70",
    "paged_prefill_attention_sm75", "indexer_prefill_scores_sm75", "fp8_qpn8_gemm_sm70_out", "fp8_qpn8_mma_sm75_out",
    "host_reduce_copy_engine_out", "cutlass_scaled_mm_supports_int8",
)
missing = [name for name in ops if not hasattr(torch.ops._C, name)]
assert not missing, missing
print(f"libraries loaded, {len(ops)} operators present")

import importlib.metadata  # noqa: E402

import triton  # noqa: E402

assert os.path.realpath(triton.__file__).startswith(os.path.realpath(venv) + "/"), triton.__file__
assert importlib.metadata.version("triton").endswith(triton_suffix), importlib.metadata.version("triton")
print("triton:", importlib.metadata.version("triton"), triton.__file__)

import flash_attn_v100.flash_attn_interface  # noqa: E402,F401

sm75_lib = os.path.join(tree, "vllm/vllm_flash_attn/_vllm_fa2_C_sm75.abi3.so")
assert os.path.exists(sm75_lib) == expect_sm75, (sm75_lib, expect_sm75)
print("selftest ok")
PY
  if [ "$RUN_GPU_CHECK" = 1 ]; then
    log "GPU probe: does tl.dot lower to tensor cores on each visible card"
    CUDA_DEVICE_ORDER=PCI_BUS_ID vpy - <<'PY'
import torch
import triton

from vllm.platforms import current_platform
from vllm.triton_utils import mma_probe

for index in range(torch.cuda.device_count()):
    capability = current_platform.get_device_capability(index).to_int()
    print(index, torch.cuda.get_device_name(index), "| Triton", triton.__version__, "| sm_%d lowers tl.dot to MMA:" % capability,
          mma_probe.lowers_dot_to_mma(capability))
PY
  fi
}

step_envfile() {
  log "writing $ENV_FILE"
  cat > "$ENV_FILE" <<EOF
# Source this file before starting a model: . $ENV_FILE
export CUDA_HOME="$CUDA_HOME"
export PATH="$VENV/bin:$CUDA_HOME/bin:\$PATH"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export NCCL_P2P_DISABLE=1
export VLLM_NO_USAGE_STATS=1
export VLLM_USE_V2_MODEL_RUNNER=1
export TORCH_CUDA_ARCH_LIST=7.0
EOF
}

# ---------------------------------------------------------------- main
steps=("$@")
[ ${#steps[@]} -gt 0 ] || steps=("${DEFAULT_STEPS[@]}")
for step in "${steps[@]}"; do
  declare -F "step_$step" >/dev/null || die "unknown step '$step' (valid: ${DEFAULT_STEPS[*]})"
done
for step in "${steps[@]}"; do "step_$step"; done
log "finished: ${steps[*]}"
