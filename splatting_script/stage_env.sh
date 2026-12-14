# Stage the hktex conda environment on the compute node's local disk, then use it.
#
#   source splatting_script/stage_env.sh      # on a GPU node, inside a Slurm job
#   $HKTEX_PY -B -m splatting_script.reconstruction.photos_to_hks ... --execute
#
# Python imports from the shared /scratch filesystem take ~80 s per process (torch,
# scipy, drjit, ...); every training workflow starts several processes. The packed
# environment (HKTEX_ENV_TAR) is extracted once per job into $TMPDIR (node-local
# NVMe, removed by Slurm when the job ends), after which imports take seconds.
# Workers inherit the staged interpreter because they are launched with sys.executable.
#
# The tar is a snapshot: after installing or rebuilding packages in the live
# environment, repack it (tar -cf hktex_env.tar -C <envs dir> hktex) before staging.

HKTEX_ENV_TAR=${HKTEX_ENV_TAR:-/scratch/user/franciscotorres2124/hktex_env_stage/hktex_env.tar}
_stage_root=${HKTEX_ENV_DEST:-${TMPDIR:-/tmp/$USER}/hktex_env}
if [ ! -x "$_stage_root/hktex/bin/python3.11" ]; then
    echo "Staging $HKTEX_ENV_TAR -> $_stage_root (once per job)" >&2
    _start=$(date +%s)
    rm -rf "$_stage_root.part" && mkdir -p "$_stage_root.part" &&
        tar -xf "$HKTEX_ENV_TAR" -C "$_stage_root.part" &&
        mv "$_stage_root.part" "$_stage_root" ||
        { echo "Staging failed; use the shared environment instead" >&2; return 1 2>/dev/null || exit 1; }
    echo "Staged in $(( $(date +%s) - _start )) s" >&2
fi
export HKTEX_PY="$_stage_root/hktex/bin/python3.11"
export LD_LIBRARY_PATH="$_stage_root/hktex/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset _stage_root _start
