#!/usr/bin/env bash
# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.
#
# Rank-selective Nsight Compute (ncu) hardware FP64 TFlop/s & HBM bandwidth
# profiler for BOTH Schwarz (test_only_schwarz.py, test_two_level.py) and
# direct-solver (test_direct_solver.py) benchmarks.
#
# Only TARGET_RANK runs under `ncu` while all other MPI ranks execute normally,
# avoiding N-way replay slowdowns on multi-GPU srun jobs.
#
# Examples:
#   # Profile Schwarz factorization on bottleneck rank 1 (2 nodes, 8 GPUs):
#   ./benchmark/profile_ncu.sh --phase factorize --target-rank 1 -N 2 -n 8 -- \
#       python benchmark/test_only_schwarz.py --no-low-rank-obc --woodbury-obc \
#       --domain-size 50x50x0 --n-energies 1 --maxiter 1 --restart 2
#
#   # Profile direct solver (cuDSS) solve on rank 0:
#   ./benchmark/profile_ncu.sh --phase solve --target-rank 0 -N 2 -n 8 -- \
#       python benchmark/test_direct_solver.py --low-rank-obc --n-energies 1

set -euo pipefail

PHASE="factorize"
TARGET_RANK=1
NODES=2
NTASKS=8
GPUS_PER_TASK=1
OUT_DIR="dev/benchmarks/ncu"
NVTX_EXPR=""
EXTRA_SRUN_ARGS="--overlap"

usage() {
    sed -n '3,22p' "$0"
    exit 1
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --phase)         PHASE="$2"; shift 2 ;;
        --target-rank)   TARGET_RANK="$2"; shift 2 ;;
        -N|--nodes)      NODES="$2"; shift 2 ;;
        -n|--ntasks)     NTASKS="$2"; shift 2 ;;
        --gpus-per-task) GPUS_PER_TASK="$2"; shift 2 ;;
        --out-dir)       OUT_DIR="$2"; shift 2 ;;
        --nvtx-include)  NVTX_EXPR="$2"; shift 2 ;;
        --srun-args)     EXTRA_SRUN_ARGS="$2"; shift 2 ;;
        -h|--help)       usage ;;
        --)              shift; break ;;
        *)               echo "Unknown option: $1" >&2; usage ;;
    esac
done

if [[ $# -eq 0 ]]; then
    echo "Error: missing benchmark command after '--'." >&2
    usage
fi

NVTX_FLAGS=()
if [[ -n "$NVTX_EXPR" ]]; then
    if [[ "$NVTX_EXPR" != */* && "$NVTX_EXPR" != *\[* && "$NVTX_EXPR" != *\]* && "$NVTX_EXPR" != regex:* ]]; then
        echo "[profile_ncu] Note: '${NVTX_EXPR}' has no trailing '/'; qttools.Profiler uses push/pop NVTX ranges (append '/' to match push/pop)." >&2
    fi
    NVTX_FLAGS+=(--nvtx-include "$NVTX_EXPR")
else
    case "$PHASE" in
        factorize) NVTX_FLAGS+=(--nvtx-include "cuDSS: factorization/") ;;
        solve)     NVTX_FLAGS+=(--nvtx-include "cuDSS: solve/") ;;
        gmres)     NVTX_FLAGS+=(--nvtx-include "BlockGMRES: solve/") ;;
        both)      NVTX_FLAGS+=(--nvtx-include "cuDSS: factorization/" --nvtx-include "cuDSS: solve/") ;;
        *)
            echo "Error: --phase must be factorize, solve, gmres, or both (got '$PHASE')." >&2
            exit 1
            ;;
    esac
fi

mkdir -p "$OUT_DIR"
STAMP="$(date +%Y%m%d_%H%M%S)"
CSV_OUT="${OUT_DIR}/ncu_${PHASE}_r${TARGET_RANK}_${STAMP}.csv"

METRICS="sm__sass_thread_inst_executed_op_dadd_pred_on.sum,sm__sass_thread_inst_executed_op_dmul_pred_on.sum,sm__sass_thread_inst_executed_op_dfma_pred_on.sum,sm__ops_path_tensor_src_fp64.sum,gpu__time_duration.sum,dram__bytes.sum"

echo "[profile_ncu] phase=${PHASE} target_rank=${TARGET_RANK} nvtx_flags='${NVTX_FLAGS[*]}'"
echo "[profile_ncu] output=${CSV_OUT}"

# Build properly shell-quoted --nvtx-include arguments for the rank wrapper.
NVTX_FLAGS_QUOTED=""
for arg in "${NVTX_FLAGS[@]}"; do
    NVTX_FLAGS_QUOTED+=" $(printf '%q' "$arg")"
done

# Export command safely via a temporary rank-wrapper script.
WRAPPER="$(mktemp "${OUT_DIR}/.ncu_rank_wrapper_XXXXXX.sh")"
trap 'rm -f "$WRAPPER"' EXIT

cat > "$WRAPPER" <<EOF
#!/usr/bin/env bash
set -euo pipefail
RANK="\${SLURM_PROCID:-0}"
if [[ "\$RANK" == "${TARGET_RANK}" ]]; then
    # Exclude NCCL collective kernels so single-rank ncu kernel replay never
    # deadlocks waiting on peer ranks.
    exec ncu --nvtx${NVTX_FLAGS_QUOTED} \\
        --kernel-name "regex:^(?!.*[nN][cC][cC][lL]).*" \\
        --metrics "${METRICS}" \\
        --csv --log-file "${CSV_OUT}" \\
        "\$@"
else
    exec "\$@"
fi
EOF
chmod +x "$WRAPPER"

# Ensure NVTX ranges are emitted even if user didn't set QTX_PROFILE_LEVEL.
export QTX_PROFILE_LEVEL="${QTX_PROFILE_LEVEL:-debug}"

# shellcheck disable=SC2086
srun ${EXTRA_SRUN_ARGS} -N "${NODES}" -n "${NTASKS}" --gpus-per-task="${GPUS_PER_TASK}" \
    "$WRAPPER" "$@"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -s "$CSV_OUT" ]]; then
    python "${SCRIPT_DIR}/parse_ncu_flops.py" "$CSV_OUT"
else
    echo "[profile_ncu] Warning: ${CSV_OUT} is empty (no matching NVTX kernels captured)." >&2
fi
