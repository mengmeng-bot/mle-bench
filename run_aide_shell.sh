#!/usr/bin/env bash
set -euo pipefail

# --- knobs ---
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMP_ID="spaceship-titanic"
RUN_NAME="aide_$(date +%Y%m%d_%H%M%S)"
IMAGE="aide-permissive-v2"
TIME_LIMIT_SECS=1800
STEP_LIMIT=10
# Drop the `openai/` prefix — that routes through OpenRouter in this AIDE fork.
# Plain model name → OpenAI backend, which then honors OPENAI_API_BASE.
MODEL="gpt-oss-120b"

: "${SAMBANOVA_API_KEY:?set SAMBANOVA_API_KEY first}"
: "${SLURM_TMPDIR:?must run inside a Slurm allocation — \$SLURM_TMPDIR is unset}"

# The wrapper allows only ONE `-v` flag. We put data + outputs + helper script
# all under one root dir, mount that single dir into the container, and symlink
# pieces into the paths AIDE and the grading server expect (/home/data,
# /home/submission, /private/data/.../private, etc.).
PERSISTENT_DATA="${REPO_ROOT}/data/${COMP_ID}/prepared"
PERSISTENT_OUT="${REPO_ROOT}/runs/${RUN_NAME}"

WORK_ROOT="${SLURM_TMPDIR}/mlebench"
STAGE_DATA="${WORK_ROOT}/data/${COMP_ID}/prepared"
STAGE_OUT="${WORK_ROOT}/runs/${RUN_NAME}"

# --- 0) verify data and stage it under $SLURM_TMPDIR ---
if [ ! -d "${PERSISTENT_DATA}/public" ] || [ ! -d "${PERSISTENT_DATA}/private" ]; then
  echo "ERROR: prepared data missing at ${PERSISTENT_DATA}"
  echo "Run: mlebench prepare --data-dir ${REPO_ROOT}/data -c ${COMP_ID}"
  exit 1
fi

mkdir -p "${STAGE_DATA}"
mkdir -p "${STAGE_OUT}"/{submission,logs,code,scripts}
chmod -R a+rwX "${STAGE_OUT}"

echo "[$(date +%T)] Staging data to ${STAGE_DATA}..."
rsync -a --delete "${PERSISTENT_DATA}/" "${STAGE_DATA}/"
# Make sure the staged data is world-readable so the container's nonroot user can read it.
chmod -R a+rX "${STAGE_DATA}"
echo "[$(date +%T)] Staged."

# --- 1) write the in-container helper ---
# Runs as the host user (the cuda-docker-run-wrapper forces non-root + bans --user).
# Requires the aide-permissive image (chmod -R 777 /home) so we can replace
# the image's root-owned /home/{submission,logs,code} dirs with our symlinks.
# Grading server is skipped: it needs /private (root-only) access. AIDE will
# produce a submission anyway; grading happens later on the host via mlebench grade.
IN_CONTAINER_SH="${STAGE_OUT}/scripts/in_container.sh"
cat > "${IN_CONTAINER_SH}" <<'EOF'
#!/bin/bash
set -x

# Required env: COMPETITION_ID, RUN_NAME
WORK=/work

# Replace the image's /home/{submission,logs,code} dirs with symlinks into our
# single mount. Works because the image was built with chmod -R 777 /home.
rm -rf /home/submission /home/logs /home/code 2>/dev/null || true
ln -s "${WORK}/runs/${RUN_NAME}/submission" /home/submission
ln -s "${WORK}/runs/${RUN_NAME}/logs"       /home/logs
ln -s "${WORK}/runs/${RUN_NAME}/code"       /home/code

# Public data at /home/data. We do NOT mount the private (held-out answers)
# anywhere AIDE can reach — that's by design, so AIDE can't cheat.
ln -s "${WORK}/data/${COMPETITION_ID}/prepared/public" /home/data

LOGS_DIR=/home/logs
mkdir -p "${LOGS_DIR}"

# Run AIDE directly (already non-root, no su needed). Forward all positional
# args (omegaconf kwargs from the host script).
AGENT_START=$(date +%s)
bash /home/agent/start.sh "$@" 2>&1 | tee "${LOGS_DIR}/agent.log"
AGENT_RC=${PIPESTATUS[0]}
AGENT_END=$(date +%s)
echo "TIMING agent_run_seconds $((AGENT_END - AGENT_START))" | tee -a "${LOGS_DIR}/agent.log"

exit ${AGENT_RC}
EOF
chmod +x "${IN_CONTAINER_SH}"

# --- 2) launch container in foreground with ONE mount; --rm auto-cleans ---
LAUNCH_START=$(date +%s)
echo "[$(date +%T)] Launching ${RUN_NAME}..."

sudo -g docker /usr/bin/cuda-docker-run-wrapper \
  --rm \
  --name "${RUN_NAME}" \
  --shm-size 8g \
  -v "${WORK_ROOT}":/work \
  -e OPENAI_API_KEY="${SAMBANOVA_API_KEY}" \
  -e OPENAI_API_BASE="https://api.sambanova.ai/v1" \
  -e OPENAI_BASE_URL="https://api.sambanova.ai/v1" \
  -e COMPETITION_ID="${COMP_ID}" \
  -e RUN_NAME="${RUN_NAME}" \
  -e TIME_LIMIT_SECS="${TIME_LIMIT_SECS}" \
  -e STEP_LIMIT="${STEP_LIMIT}" \
  --entrypoint /bin/bash \
  "${IMAGE}" \
  "/work/runs/${RUN_NAME}/scripts/in_container.sh" \
    agent.search.max_debug_depth=20 \
    agent.search.debug_prob=1 \
    agent.time_limit="${TIME_LIMIT_SECS}" \
    exec.timeout=32400 \
    copy_data=False \
    agent.code.model="${MODEL}" \
    agent.feedback.model="${MODEL}" \
    agent.steps="${STEP_LIMIT}" \
  2>&1 | tee "${STAGE_OUT}/run.log"

LAUNCH_END=$(date +%s)
echo "TIMING total_container_seconds $((LAUNCH_END - LAUNCH_START))" \
  | tee -a "${STAGE_OUT}/run.log"

# --- 3) copy outputs back to the repo (persistent) ---
echo "[$(date +%T)] Copying outputs to ${PERSISTENT_OUT}..."
mkdir -p "${PERSISTENT_OUT}"
rsync -a "${STAGE_OUT}/" "${PERSISTENT_OUT}/"

echo "[$(date +%T)] Done. Persistent output at ${PERSISTENT_OUT}"
