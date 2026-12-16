# Installing the prod-v18 state of the Peuqui/1Cat-vLLM fork on Volta and Turing cards

DRAFT. This describes how to rebuild, on another machine, the state we run in production: branch prod-v18, commit 409ee2cf7, tag verified-2026-12-16-prod-v18-triton-release of github.com/Peuqui/1Cat-vLLM, together with the Triton fork and the Turing flash attention library it depends on. The script scripts/install_sm70_sm75.sh performs the steps below. What has been tested: a complete run of the script on our machine in an empty directory (1 h 43 min with 4 jobs; pip check reports no broken requirements afterwards), ending with the CPU selftest, and a check that tl.dot reaches the tensor cores on a V100 and a Quadro RTX 8000 with the Triton wheel of such an install. What has not been tested: booting a model from such a fresh installation, other card combinations than the mixed Volta and Turing one, other distributions than Ubuntu 24.04 (gcc 13.3, Python 3.12.3), and building Triton from source. Statements that we could not derive from our own build scripts are marked TODO.

The fork is based on 1Cat-vLLM v1.6.1 (the V1 line, Python plus native extensions). The current 1Cat main branch is a different, Rust-based code base and is not what this document installs.

## What you get

Target cards: Volta (V100, SM70) and Turing (Quadro RTX 8000 and similar, SM75), also mixed in one machine. Production models: DeepSeek-V4-Flash 284B (pipeline parallel over five cards, DSpark speculative decoding), GLM-5.3-Flash (pipeline parallel over five cards, DFlash2 draft), Qwen3.8-27B FP8 (tensor parallel over two Turing cards, MTP).

## Prerequisites

- Linux x86_64, NVIDIA driver that supports CUDA 12.8.
- CUDA 12.8 toolkit with nvcc (we use release 12.8, V12.8.93). The script refuses other releases (REQUIRED_NVCC_RELEASE).
- Python 3.12 with development headers (Python.h) and the venv module (Debian and Ubuntu: python3.12-dev, python3.12-venv).
- git, patch, gcc and g++ (a host compiler that nvcc 12.8 accepts), curl, sha256sum. ccache is used automatically if present.
- Only for building Triton from source (TRITON_FROM_SOURCE=1, not tested): clang and lld (TRITON_USE_CLANG=1, the recipe of the release wheel). We have only built Triton with clang; with TRITON_USE_CLANG=0 the default toolchain is used, which we have not tried.
- Network access: GitHub (including the Triton release download), PyPI, download.pytorch.org; a Triton build from source also downloads a prebuilt LLVM.
- Disk: about 30 GB free below PREFIX. Our final trial install occupied 15 GB afterwards (venv 11 GB, fork sources and built libraries 3.4 GB, Triton wheel and FA2-sm75 build 0.4 GB); while the editable build runs, its intermediate files are in PREFIX/tmp (we did not measure the peak). Model weights come on top.
- RAM: we build with 4 parallel jobs on 30 GiB. Lower JOBS if the build is killed. The install step does not resume: a failed or killed run starts the compilation again from the beginning.
- Host RAM for running: our machine has 30 GiB and runs all four entries below (the GLM entry offloads the embedding to host memory, DeepSeek uses direct safetensors loading). We have not measured how much less would work.

## Quick start

    export PREFIX=$HOME/1cat-vllm
    export CUDA_HOME=/usr/local/cuda-12.8
    export ARCHS="7.0 7.5"       # "7.0" for Volta only, "7.5" for Turing only, both for mixed machines
    export JOBS=4
    git clone --branch verified-2026-12-16-prod-v18-triton-release https://github.com/Peuqui/1Cat-vLLM.git
    1Cat-vLLM/scripts/install_sm70_sm75.sh

The script clones the fork itself into $PREFIX/src/1Cat-vLLM (the checkout above only supplies the script). Single steps can be run by name, for example install_sm70_sm75.sh install selftest. Steps, in order: check, venv, torch, clone, deps, triton, install, fa2sm75, selftest, envfile. Finished steps are detected and skipped; FORCE=1 redoes the native builds (install, fa2sm75, triton). Caches of pip, ccache and Triton go to your home directory, everything else below PREFIX.

## Settings of the install script

These are environment variables of scripts/install_sm70_sm75.sh itself (not options of vLLM or of the models; those are in "Starting the models"). The default of each is in the header of the script, which is the only place that lists the values.

- Where and what: PREFIX (everything is installed below it), CUDA_HOME (the CUDA 12.8 toolkit), REQUIRED_NVCC_RELEASE (the nvcc release the check step insists on), ARCHS ("7.0", "7.5" or "7.0 7.5": the card generations you have), PYTHON (interpreter that creates the venv, Python 3.12).
- Resources: JOBS (parallel compile jobs), MIN_FREE_GB (free space the check step requires below PREFIX).
- Behaviour: FORCE=1 (redo the native builds instead of skipping finished ones), RUN_GPU_CHECK=1 (the selftest also runs a small kernel on each visible card), ENV_FILE (where env.sh is written), VENV and SRC (locations of the venv and of the fork checkout, below PREFIX by default).
- PyTorch: TORCH_VERSION, TORCHVISION_VERSION, TORCHAUDIO_VERSION, TORCH_INDEX_URL. Changing them leaves the tested combination.
- The fork: REPO_URL, REPO_TAG, REPO_BASE_COMMIT (the verified production commit the clone must equal apart from the two installation files), VLLM_VERSION_OVERRIDE (version string, needed because a tag checkout has no version history).
- Triton: TRITON_REPO_URL, TRITON_TAG, TRITON_COMMIT, TRITON_WHEEL_NAME, TRITON_WHEEL_SHA256 (the release wheel and its checksum), TRITON_FROM_SOURCE and TRITON_USE_CLANG (build the wheel yourself instead; not tested).

## What each step does and why

check: nvcc release, Python 3.12 and its venv module, tools, free disk space, lists the cards via nvidia-smi.

venv, torch: a venv with torch 2.10.0+cu128, torchvision 0.25.0, torchaudio 2.10.0 from the cu128 index. Our production venv reports torch 2.10.0+cu128 with CUDA 12.8; the fork's pyproject.toml and requirements pin torch==2.10.0.

clone: clones the tag and verifies that the tree is clean and differs from the verified production commit 409ee2cf7 in nothing but the two installation files (scripts/install_sm70_sm75.sh, docs/install-sm70-sm75.md).

deps: installs the build requirements (requirements/build/cuda.txt) under a small constraints file that pins the packages our production venv has but the requirements leave open (cmake 4.4.3, ninja, setuptools 80.10.2, setuptools-scm, setuptools-rust, numpy 2.3.5, transformers 5.16.1, quack-kernels 0.5.0), and the CCCL headers 12.9.27 that the build puts on CPATH like our production build. The runtime requirements are not installed here: setup.py of the fork computes them itself for CUDA 12 and SM70 (cu12 extras, nvidia-cuda-nvcc-cu12, CCCL 12.8.90, the cu128 PyTorch wheels), and the install step lets pip install exactly that set under the same constraints. The pip CCCL package therefore ends up at 12.8.90, not at the 12.9.27 of our production venv.

triton: downloads the release wheel of the Triton fork (github.com/Peuqui/triton, release v3.6.0-sm7x.2adbae8bc2, file triton-3.6.0+sm7x.2adbae8bc2-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl), checks its SHA-256 (7b11b73c51d9cd8c7f494c001785ab0c1d78edb0db994dbfb82224b86d909bf1) and installs it into the venv in place of the stock triton 3.6.0. The wheel's version is 3.6.0+sm7x.2adbae8bc2, which still satisfies the triton==3.6.0 pin of torch. No PYTHONPATH entry is needed. The fork adds tensor-core lowering of tl.dot for SM70 and SM75, which the kernel-config flag triton_sm7x_tensor_cores of all four entries below uses. The separate triton_kernels package of the Triton source is not installed. With TRITON_FROM_SOURCE=1 (not tested) the script instead builds the wheel from that tag with clang.

install: one editable pip install of the tree (no build isolation, constraints as above). It runs setup.py build_ext in place with TORCH_CUDA_ARCH_LIST=7.0 and FLASH_ATTN_V100_CUDA_ARCH_LIST="7.0;7.5", MAX_JOBS=JOBS, installs the runtime requirements that setup.py defines, and registers the package, its entry points and the flash_attn_v100 and flash_qla packages. The build produces vllm/_C, _moe_C, _C_stable_libtorch, the SM70 helper libraries (_sm70_*), _vllm_fa2_C (Volta flash attention with five patches from cmake/patches), the flash_attn_v100 extensions and the flash_qla SM70 kernel. CMake fetches cutlass v4.4.2 and the pinned Volta flash attention source itself. A separate setup.py build_ext before this step would compile everything a second time: in our first trial run both passes took about an hour each, so the script builds once.

fa2sm75: the Turing flash attention (_vllm_fa2_C_sm75, from Peuqui/flash-attention at the commit pinned in cmake/external_projects/vllm_flash_attn_sm75.cmake, branch splitkv-wave-heuristic). With TORCH_CUDA_ARCH_LIST=7.0 setup.py does not build it, so the script builds it separately with the CMake arguments of that file and the Release build type of our production build. Skipped if ARCHS has no 7.5.

selftest: imports the libraries without touching a GPU and checks the ten native operators used by the DeepSeek, GLM and Qwen paths (the list our verification chains use after a build). RUN_GPU_CHECK=1 additionally checks on each visible card that tl.dot lowers to tensor cores.

envfile: writes $PREFIX/env.sh with the variables common to all models.

## Starting the models

Source the environment file first: . $PREFIX/env.sh. The commands below are derived from the model entries of our llama-swap server (the program that starts and stops our models), one per model. Paths in angle brackets are yours. Each model should get its own compile caches (TRITON_CACHE_DIR, TORCHINDUCTOR_CACHE_DIR, VLLM_CACHE_ROOT); the first boot compiles and is slow (the health-check timeout of our entries is 30 minutes for DeepSeek-V4 and the 27B, 40 minutes for GLM, and the 15 minutes of the server default for the K7 variant).

Card order matters for pipeline parallel runs. Our DeepSeek and GLM entries use CUDA_DEVICE_ORDER=PCI_BUS_ID and list the cards so that the first and the last pipeline stage sit on the two Turing cards (Quadro RTX 8000, PCI order 0 and 2 on our machine) and the three Volta cards form the middle (CUDA_VISIBLE_DEVICES=0,1,4,3,2 on our machine), with VLLM_PP_LAYER_PARTITION giving the layers per stage. The partitions below fit our five cards and the memory limits of our cards (--gpu-memory-utilization, --num-gpu-blocks-override); on other cards you will have to retune them.

DeepSeek-V4-Flash, pipeline parallel over five cards, context 500000 (the "K7" variant uses 7 speculative tokens, capture sizes 7,8, --max-model-len 307200, --num-gpu-blocks-override 3500 and the bucket list up to 307200):

    export CUDA_VISIBLE_DEVICES=<five cards, Turing first and last>
    export VLLM_PP_LAYER_PARTITION=10,8,8,8,9
    export VLLM_DISABLE_SHARED_EXPERTS_STREAM=1
    export VLLM_SM70_INDEXER_PREFILL_TILE_MB=64
    export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64
    export PYTORCH_ALLOC_CONF=expandable_segments:True
    export TRITON_CACHE_DIR=<cache>/triton-dsv4 TORCHINDUCTOR_CACHE_DIR=<cache>/inductor-dsv4 VLLM_CACHE_ROOT=<cache>/vllm-dsv4
    python -m vllm.entrypoints.openai.api_server \
      --model <DeepSeek-V4-Flash-284B-A13B-MXFP4-FP8-DSpark dir> --served-model-name <name> --trust-remote-code \
      --dtype half --kv-cache-dtype fp8 --disable-custom-all-reduce \
      --enable-auto-tool-choice --tool-call-parser deepseek_v4 --reasoning-parser deepseek_v4 \
      --enable-prompt-tokens-details --enable-prefix-caching --distributed-timeout-seconds 3600 \
      --tensor-parallel-size 1 --pipeline-parallel-size 5 --gpu-memory-utilization 0.95 \
      --max-model-len 500000 --max-num-seqs 1 --max-num-batched-tokens 1024 \
      --short-prompt-chunk-tokens 512 --short-prompt-threshold 6144 --num-gpu-blocks-override 4220 \
      --host 127.0.0.1 --port <port> \
      --speculative-config '{"method":"dspark","num_speculative_tokens":5}' \
      --compilation-config '{"cudagraph_capture_sizes":[5,6],"max_cudagraph_capture_size":6,"runtime":{"dsv4_context_buckets":"2048,4096,16384,32768,49152,65536,98304,131072,163840,196608,229376,262144,327680,393216,458752,500000"}}' \
      --safetensors-load-strategy direct \
      --kernel-config '{"triton_sm7x_tensor_cores":true,"sm70_fp8":{"native":{"fp8_tune_small_shapes":true}},"sm70_runtime":{"freeze_tuning_after_warmup":true}}'

GLM-5.3-Flash with the DFlash2 draft, pipeline parallel over five cards:

    export CUDA_VISIBLE_DEVICES=<five cards, Turing first and last>
    export VLLM_PP_LAYER_PARTITION=14,7,7,7,10
    export VLLM_DISABLE_SHARED_EXPERTS_STREAM=1
    export PYTORCH_ALLOC_CONF=expandable_segments:True
    python -m vllm.entrypoints.openai.api_server \
      --model <GLM-5.3-Flash-NVFP4-MTP dir> --served-model-name <name> --trust-remote-code \
      --dtype half --kv-cache-dtype fp8_e4m3 --disable-custom-all-reduce \
      --enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser deepseek_r1 \
      --default-chat-template-kwargs '{"enable_thinking":true}' --enable-prompt-tokens-details \
      --enable-prefix-caching --partial-prefix-cache --distributed-timeout-seconds 3600 \
      --tensor-parallel-size 1 --pipeline-parallel-size 5 --gpu-memory-utilization 0.972 \
      --max-model-len 524288 --cpu-offload-gb 1.4 --cpu-offload-params embed_tokens \
      --max-num-seqs 1 --max-num-batched-tokens 1024 --short-prompt-chunk-tokens 512 --short-prompt-threshold 12288 \
      --limit-mm-per-prompt '{"image":12,"video":0}' --mm-processor-cache-gb 1 --host 127.0.0.1 --port <port> \
      --compilation-config '{"cudagraph_capture_sizes":[7],"max_cudagraph_capture_size":7,"custom_ops":["+fused_rms_norm_gated"]}' \
      --speculative-config '{"method":"dflash","model":"<GLM-5.3-Flash-DFlash2-Drafter-1.2B-FP8-Block128 dir>","num_speculative_tokens":6,"draft_sample_method":"greedy","use_local_argmax_reduction":true,"kv_cache_dtype":"auto","attention_backend":"FLASH_ATTN","sm70_dflash2":{"verify_fastpath":true,"fused_gdn_metadata":true,"quant_lm_head":true}}' \
      --safetensors-load-strategy direct \
      --kernel-config '{"triton_sm7x_tensor_cores":true,"mla_kv_b_skinny":true,"pp_pack_handover":true,"adaptive_verify":{"enabled":true,"min_tokens":1,"initial_tokens":4,"verify_cost_ratio":0.119,"switch_margin":0.02,"ema_alpha":0.28,"prior_conditional_acceptance":0.7,"prior_weight":2.0}}'

Qwen3.8-27B FP8, tensor parallel over two Turing cards:

    export CUDA_VISIBLE_DEVICES=<two Turing cards>
    export NCCL_BUFFSIZE=1048576
    export VLLM_1CAT_ENABLE_SM70_MTP_DEFAULTS=1
    python -m vllm.entrypoints.openai.api_server \
      --model <Qwen3.8-27B-Dense-FP8-Block128-MTP-Qwen dir> --served-model-name <name> --trust-remote-code \
      --dtype float16 --disable-custom-all-reduce --enable-auto-tool-choice --tool-call-parser qwen3_coder \
      --reasoning-parser qwen3 --enable-prompt-tokens-details --enable-prefix-caching \
      --tensor-parallel-size 2 --pipeline-parallel-size 1 --gpu-memory-utilization 0.95 --block-size 16 \
      --max-model-len 262144 --max-num-seqs 3 --max-num-batched-tokens 2048 --host 127.0.0.1 --port <port> \
      --speculative-config '{"method":"mtp","num_speculative_tokens":3,"draft_sample_method":"greedy","use_local_argmax_reduction":true,"attention_backend":"FLASH_ATTN"}' \
      --compilation-config '{"cudagraph_capture_sizes":[1,2,4,8],"cudagraph_mode":"FULL_AND_PIECEWISE"}' \
      --safetensors-load-strategy direct --limit-mm-per-prompt '{"image":12,"video":0}' \
      --mm-processor-kwargs '{"max_pixels":2097152}' \
      --kernel-config '{"triton_sm7x_tensor_cores":true,"tp_prefill_overlap_min_tokens":1024,"host_reduce":{"copy_engine_max_bytes":20971520,"copy_engine_send_delay_cycles":20000}}'

Our production entry for the 27B additionally restricts the draft vocabulary with "draft_token_map" in the speculative config, pointing to a JSON file (qwen38-flash-next-de-en-code-98304.json) that is not part of the 1Cat-vLLM repository. It is a small speedup (about 4 percent decode in our measurement) and can be omitted; the command above omits it.

Environment variables common to all four entries (written to env.sh): CUDA_DEVICE_ORDER=PCI_BUS_ID, NCCL_P2P_DISABLE=1, VLLM_NO_USAGE_STATS=1, VLLM_USE_V2_MODEL_RUNNER=1, TORCH_CUDA_ARCH_LIST=7.0, PATH and CUDA_HOME for the CUDA 12.8 toolkit (needed for JIT compilation). NCCL_P2P_DISABLE=1 is set because on our machine the driver reports peer access that then hangs; keep it unless you have verified P2P on yours.

## Verification

No model has been booted from a fresh installation made by this script. After the selftest, boot one model and compare its output with a plain question set; the first boot after a new install compiles kernels and takes much longer than later ones. Speeds depend on cards, clocks and cooling; we do not state numbers here.

## Differences from our production build

These are the points where following this document does not give a byte-identical result.

1. Triton: the default install uses the release wheel byte for byte. Only with TRITON_FROM_SOURCE=1 does the result differ: the script builds on the host instead of in a manylinux_2_28 container, and without auditwheel.
2. FA2-sm75: production copies the library from the previous production tree; the script builds it from the pinned commit with the arguments of the ExternalProject definition and the Release build type of our build script. Not byte-compared; the library of the first trial run (RelWithDebInfo) was not byte-identical either (168 MB against 127 MB).
3. Native build: production points CMake at local copies of cutlass, the Volta flash attention and triton_kernels; the script lets CMake fetch the same pins. Production does not have the directory vllm/third_party/triton_kernels any more (removed on 15.12.2026); a fresh build creates it with triton_kernels v3.5.1. vLLM prefers a triton_kernels package from site-packages and falls back to that directory. We checked on the CPU that the import works with the Triton release wheel, and the Triton MoE backends that use it are gated to capabilities 9.0 up to 11.0, so they do not apply to SM70 and SM75. A boot with the directory present has not been tested.
4. Version string: production used an old version override; the script uses VLLM_VERSION_OVERRIDE=1.6.1+prod.v18. vllm/_C.abi3.so of a fresh build is not byte-identical to ours.
5. Python dependencies: production was assembled over time and reports no broken requirements; a fresh install resolves the runtime requirements from setup.py under constraints taken from our package list. Packages our production venv has beyond that (for example scipy, pytest, tensorizer, runai-model-streamer, boto3) are not installed; we have not checked whether one of them is needed at run time of the four models. Run pip check after the install and compare it with ours.
6. CUDA: our nvcc comes from an extracted 12.8 toolkit whose headers and libraries are symbolic links into pip CUDA packages. A regular 12.8 installation should be equivalent (not tested). The pip CCCL headers 12.9.27 are put on CPATH as in our build.
7. Optional pins: transformers, numpy and quack-kernels are pinned to our versions; other transitive versions float.

## Open points

- Model weights: our scripts do not record where the four checkpoints and the GLM draft came from. You need the same checkpoints (DeepSeek-V4-Flash MXFP4/FP8 with the DSpark head, GLM-5.3-Flash NVFP4 with MTP and the FP8 DFlash2 draft, Qwen3.8-27B dense FP8 block128 with MTP).
- Whether the CPATH entry for CCCL is still needed with a full CUDA 12.8 toolkit.
- Whether a Triton build from source works at all with TRITON_USE_CLANG=0 or on a host without our container.
- The Rust frontend (vllm-rs) is declared optional in setup.py and is built only if a Rust toolchain (cargo) is installed. It is not part of our production and a build with it has not been tested; our machine has no cargo.
- Host-side caches outside PREFIX (pip, ccache, Triton) are not cleaned up by the script.


