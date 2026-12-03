#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mode="${1:-on}"
container="${CONTAINER:-sxuff-glm53f-opt4}"
image="${IMAGE:-sxuff/glm53f-gr8-opt4:1}"
port="${PORT:-8000}"
owner=io.github.sxuff.glm-turn-tail
if [[ "$#" -gt 1 || ( "$mode" != on && "$mode" != off && "$mode" != parity && "$mode" != stop ) ]]; then
  echo "Usage: bash serve.sh [on|off|parity|stop]" >&2
  exit 2
fi
if [[ "$mode" == stop ]]; then
  if [[ "$(docker inspect --type container --format "{{index .Config.Labels \"$owner\"}}" "$container")" != 1 ]]; then
    echo "Container $container does not have this recipe's label." >&2
    exit 1
  fi
  exec docker stop -t 30 "$container"
fi
if docker inspect --type container "$container" >/dev/null 2>&1; then
  echo "Container $container already exists. Stop the running recipe with: bash serve.sh stop" >&2
  exit 1
fi
if ! docker image inspect "$image" >/dev/null; then
  echo "Build the patched image with bash build.sh, or set IMAGE to its local tag." >&2
  exit 1
fi
if [[ ! "$port" =~ ^[0-9]{1,5}$ ]] || (( 10#$port < 1 || 10#$port > 65535 )); then
  echo "PORT must be an integer from 1 through 65535." >&2
  exit 2
fi
if [[ -n "$(ss -H -ltn "sport = :$port")" ]]; then
  echo "PORT=$port already has a listener. Stop that service or choose an unused PORT." >&2
  exit 1
fi
if [[ "$(uname -m)" != aarch64 ]] || ! nvidia-smi --query-gpu=name --format=csv,noheader | grep -qi 'GB10'; then
  echo "This recipe requires a Linux aarch64 GB10 host." >&2
  exit 1
fi
avail_kib="$(awk '$1 == "MemAvailable:" {print $2}' /proc/meminfo)"
if (( avail_kib < 108 * 1024 * 1024 )); then
  echo "The measured launcher requires 108 GiB MemAvailable before boot. Available: $((avail_kib / 1024 / 1024)) GiB." >&2
  exit 1
fi

model_cache="${MODEL_VOLUME:-glm53f-cache}"
# Give each mode separate prompt/runtime storage so switching profiles never
# imports another profile's cached checkpoints.
prompt_cache="${PROMPT_VOLUME:-sxuff-glm53f-prompts-$mode}"
home_volume="${RUN_VOLUME:-sxuff-glm53f-home-$mode}"

# CAP, SESS and MTP default to the measured opt4 champion settings (262,144 KV
# pool, 8 sessions, MTP=3, 8G SSD tier). Lower MTP=1 (+~5 GiB free RAM, 45.15 tok/s
# single-stream) or CAP=131072 / SESS=4 if a busy desktop leaves less headroom.
cap="${CAP:-262144}"
sess="${SESS:-8}"
mtp="${MTP:-3}"
if [[ ! "$cap" =~ ^[0-9]+$ || ! "$sess" =~ ^[1-8]$ || ! "$mtp" =~ ^[1-3]$ ]]; then
  echo "CAP must be a whole number of tokens, SESS 1 through 8, and MTP 1 through 3." >&2
  exit 2
fi

len_env=()
if (( 10#$cap <= 262144 )); then len_env=(-e "MAX_MODEL_LEN=$((10#$cap - 14))"); fi

profile_env=()
if [[ "$mode" == parity ]]; then
  mtp=1
  profile_env=(
    -e "DFLASH=0"
    -e "DRAFTER="
    -e "MTP=1"
    -e "EXTRA_ENV=GR8_GLM53F_PF_SPARSE_MLA_V2=0 GR8_GLM53F_ROUTER_NW=4 GR8_GLM53F_DEC_MHC_STAGE=0 GR8_GLM53F_VISION=1"
  )
else
  tail_flag=1
  if [[ "$mode" == off ]]; then tail_flag=0; fi
  extra_env="GLMTAIL=$tail_flag GR8_DFL_DEDUP=1 GR8_DFL_HEAD2=1 GR8_DRAFT_HEAD2=1 GR8_SPEC_K0=1 GR8_GLM53F_ROUTER_NW=4 GR8_GLM53F_DEC_MHC_STAGE=0 GR8_GLM53F_VISION=1 GR8_S2_DECODE_ROUNDS=4 GR8_S2_DECODE_PF=0 GR8_S2_SHARED_WATERFILL=1 GR8_S2_SHARED_WF_MARGIN=0.02 GR8_SPEC_DRAFT=3.6,5.5,3.5"
  profile_env=(
    -e "DFLASH_INT4=1"
    -e "MTP=$mtp"
    -e "EXTRA_ENV=$extra_env"
  )
fi

docker run --detach --rm --name "$container" --label "$owner=1" \
  --gpus all --network host --pid host --ulimit memlock=-1 --ulimit core=0 \
  --cap-drop ALL --cap-add IPC_LOCK --security-opt no-new-privileges \
  --read-only --tmpfs /tmp:size=1g,mode=1777 --init --oom-score-adj 1000 \
  -e "PORT=$port" -e "CAP=$cap" -e "SESS=$sess" "${len_env[@]}" \
  -e 'EXTRA_ARGS=--pf-lanes 1 --prefill 2048' \
  "${profile_env[@]}" \
  -v "$model_cache:/var/lib/gr8/cache" -v "$prompt_cache:/var/lib/gr8/prompts" \
  -v "$home_volume:/var/lib/gr8/home" -v "$here/kv-store.yaml:/etc/gr8/kv-store.yaml:ro" "$image"
printf 'Starting %s in %s mode (CAP=%s, SESS=%s, MTP=%s). Follow logs with: docker logs -f %q\n' "$container" "$mode" "$cap" "$sess" "$mtp" "$container"
printf 'Verify the engine and a chat response with: python3 %q %s --container %q --port %s\n' "$here/smoke.py" "$mode" "$container" "$port"
