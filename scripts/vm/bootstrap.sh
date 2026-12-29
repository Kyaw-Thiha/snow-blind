#!/usr/bin/env bash
# Bootstrap a fresh Ubuntu GPU VM: install pixi, sync the repo, install .env,
# set up pixi envs (ops build, checkpoints), and pull shards to local disk.
set -euo pipefail

DEFAULT_REPO_URL="https://github.com/Kyaw-Thiha/snow-blind"
DEFAULT_REF="main"

usage() {
  cat <<'EOF'
Usage: bootstrap.sh --dataset NAME [options]
       bootstrap.sh --pull SPEC [--pull SPEC ...] [options]

Options:
  --env-file PATH   operator's .env, copied to REPO_DIR/.env with mode 600
  --dataset NAME    cadc or cadc_clear
  --split NAME      test, train or val
  --parts LIST      comma-separated shard parts (labeled, raw_lidar, raw_poses)
  --drives LIST     comma-separated drive ids YYYY_MM_DD/NNNN
  --pull SPEC       extra pull group DATASET[:SPLIT[:DRIVES]], repeatable
  --workers N       parallel shard downloads passed to pull.py
  --dest DIR        dataset root (default: /workspace/snowblind,
                    /ephemeral/snowblind or ~/snowblind-data)
  --repo-url URL    git URL or local path
                    (default: https://github.com/Kyaw-Thiha/snow-blind)
  --ref REF         branch, tag or commit (default: main)
  --repo-dir DIR    checkout location (default: ~/snow-blind)
  --from-local PATH use an already-rsynced working tree instead of git clone
  --envs LIST       comma-separated pixi environments to install (default: data;
                    data is always included)
  --ckpts           download checkpoints from R2 snowblind/ckpt/
  --skip-install    skip apt packages and the pixi installer
  --dry-run         print the plan and exit without changing anything
  -h, --help        show this help
EOF
}

REPO_URL="${REPO_URL:-$DEFAULT_REPO_URL}"
REF="${REF:-$DEFAULT_REF}"
ENV_FILE=""
DATASET=""
SPLIT=""
PARTS=""
DRIVES=""
WORKERS=""
DEST=""
REPO_DIR="${HOME}/snow-blind"
FROM_LOCAL=""
ENVS="data"
PULL_SPECS=()
CKPTS=0
SKIP_INSTALL=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --env-file) ENV_FILE="${2:?--env-file needs a value}"; shift 2 ;;
    --dataset) DATASET="${2:?--dataset needs a value}"; shift 2 ;;
    --split) SPLIT="${2:?--split needs a value}"; shift 2 ;;
    --parts) PARTS="${2:?--parts needs a value}"; shift 2 ;;
    --drives) DRIVES="${2:?--drives needs a value}"; shift 2 ;;
    --pull) PULL_SPECS+=("${2:?--pull needs a value}"); shift 2 ;;
    --workers) WORKERS="${2:?--workers needs a value}"; shift 2 ;;
    --dest) DEST="${2:?--dest needs a value}"; shift 2 ;;
    --repo-url) REPO_URL="${2:?--repo-url needs a value}"; shift 2 ;;
    --ref) REF="${2:?--ref needs a value}"; shift 2 ;;
    --repo-dir) REPO_DIR="${2:?--repo-dir needs a value}"; shift 2 ;;
    --from-local) FROM_LOCAL="${2:?--from-local needs a value}"; shift 2 ;;
    --envs) ENVS="${2:?--envs needs a value}"; shift 2 ;;
    --ckpts) CKPTS=1; shift ;;
    --skip-install) SKIP_INSTALL=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

# data is required for pull.py and the checkpoint download.
case ",${ENVS}," in
  *,data,*) ;;
  *) ENVS="data,${ENVS}" ;;
esac

# First mounted local scratch disk, else the home directory.
if [[ -z "$DEST" ]]; then
  for base in /workspace /ephemeral; do
    if [[ -d "$base" && -w "$base" ]]; then
      DEST="${base}/snowblind"
      break
    fi
  done
  DEST="${DEST:-$HOME/snowblind-data}"
fi

case "$DATASET" in
  cadc|cadc_clear) ;;
  *) echo "error: --dataset must be cadc or cadc_clear" >&2; exit 2 ;;
esac
if [[ "$DRY_RUN" -eq 0 ]]; then
  if [[ -n "$FROM_LOCAL" && ! -d "$FROM_LOCAL" ]]; then
    echo "error: --from-local path not found: $FROM_LOCAL" >&2
    exit 2
  fi
  if [[ -z "$ENV_FILE" ]]; then
    echo "error: --env-file is required" >&2
    exit 2
  fi
  if [[ ! -f "$ENV_FILE" ]]; then
    echo "error: env file not found: $ENV_FILE" >&2
    exit 2
  fi
fi

if [[ -n "$DATASET" ]]; then
  spec="$DATASET"
  if [[ -n "$SPLIT" || -n "$DRIVES" ]]; then spec+=":${SPLIT}"; fi
  if [[ -n "$DRIVES" ]]; then spec+=":${DRIVES}"; fi
  PULL_SPECS+=("$spec")
fi

pull_args() {
  local spec="$1" dataset split drives
  IFS=: read -r dataset split drives <<< "$spec"
  PULL_ARGS=(--dataset "$dataset" --dest "$DEST")
  if [[ -n "${split:-}" ]]; then PULL_ARGS+=(--split "$split"); fi
  if [[ -n "${drives:-}" ]]; then PULL_ARGS+=(--drives "$drives"); fi
  if [[ -n "$PARTS" ]]; then PULL_ARGS+=(--parts "$PARTS"); fi
  if [[ -n "$WORKERS" ]]; then PULL_ARGS+=(--workers "$WORKERS"); fi
}

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "dry-run: no changes will be made"
  if [[ -n "$FROM_LOCAL" ]]; then
    echo "  repo: rsync $FROM_LOCAL -> $REPO_DIR (no git clone)"
  else
    echo "  repo: git clone $REPO_URL -> $REPO_DIR (ref $REF)"
  fi
  if [[ -n "$ENV_FILE" ]]; then
    echo "  env: copy $ENV_FILE -> $REPO_DIR/.env (mode 600)"
  else
    echo "  env: copy <--env-file> -> $REPO_DIR/.env (mode 600)"
  fi
  echo "  install: apt-get install zstd git curl rsync"
  if [[ "$SKIP_INSTALL" -eq 0 ]]; then
    echo "  install: curl -fsSL https://pixi.sh/install.sh | bash"
  fi
  for env in ${ENVS//,/ }; do
    echo "  install: pixi install -e $env"
  done
  case ",${ENVS}," in
    *,detect,*) echo "  ops: pixi run -e detect build-bevfusion-ops" ;;
  esac
  if [[ "$CKPTS" -eq 1 ]]; then
    echo "  ckpts: R2 snowblind/ckpt/ -> ~/.cache/snowblind/ckpt"
  fi
  for spec in "${PULL_SPECS[@]}"; do
    pull_args "$spec"
    echo "  pull: pixi run -e data python scripts/data/pull.py ${PULL_ARGS[*]}"
  done
  exit 0
fi

if [[ "$SKIP_INSTALL" -eq 0 ]]; then
  SUDO=()
  if [[ "$EUID" -ne 0 ]]; then SUDO=(sudo); fi
  "${SUDO[@]}" apt-get update -qq
  "${SUDO[@]}" apt-get install -y -qq --no-install-recommends zstd git curl rsync
fi

if [[ "$SKIP_INSTALL" -eq 0 ]] && ! command -v pixi >/dev/null 2>&1; then
  curl -fsSL https://pixi.sh/install.sh | bash
fi
export PATH="$HOME/.pixi/bin:$PATH"
if ! command -v pixi >/dev/null 2>&1; then
  echo "error: pixi not found after install" >&2
  exit 1
fi

phase_start=$(date +%s)
phase() {
  local now
  now=$(date +%s)
  echo "[bootstrap] phase $1: $((now - phase_start))s"
  phase_start=$now
}

if [[ -n "$FROM_LOCAL" ]]; then
  if [[ "$(realpath -m "$FROM_LOCAL")" != "$(realpath -m "$REPO_DIR")" ]]; then
    mkdir -p "$REPO_DIR"
    rsync -a \
      --exclude '.env' --exclude 'runs/' --exclude '.pixi/' \
      --exclude '__pycache__/' --exclude 'third_party/*/build/' \
      "$FROM_LOCAL/" "$REPO_DIR/"
  fi
  echo "[bootstrap] using local tree $FROM_LOCAL"
else
  if [[ -d "$REPO_DIR/.git" ]]; then
    git -C "$REPO_DIR" fetch --depth 1 origin "$REF"
  else
    mkdir -p "$(dirname "$REPO_DIR")"
    git clone --no-checkout "$REPO_URL" "$REPO_DIR"
    git -C "$REPO_DIR" fetch --depth 1 origin "$REF"
  fi
  git -C "$REPO_DIR" checkout --detach FETCH_HEAD
fi

# Copy silently so secrets never reach logs; install sets mode 600.
install -m 600 "$ENV_FILE" "$REPO_DIR/.env"
echo "[bootstrap] installed .env (mode 600)"
phase repo

cd "$REPO_DIR"
for env in ${ENVS//,/ }; do
  env_start=$(date +%s)
  pixi install -e "$env"
  echo "[bootstrap] env $env: $(( $(date +%s) - env_start ))s"
done
phase envs

case ",${ENVS}," in
  *,detect,*)
    pixi run -e detect build-bevfusion-ops
    phase ops
    ;;
esac

if [[ "$CKPTS" -eq 1 ]]; then
  pixi run -e data python - <<'PY'
from pathlib import Path

from snowblind.data.r2 import R2Client

dest = Path.home() / ".cache" / "snowblind" / "ckpt"
dest.mkdir(parents=True, exist_ok=True)
client = R2Client()
for item in client.list_objects("snowblind/ckpt/"):
    name = Path(item["key"]).name
    if not name:
        continue
    target = dest / name
    if target.is_file() and target.stat().st_size == item["size"]:
        print(f"[ckpt] {name}: present", flush=True)
        continue
    client.download_file(item["key"], target)
    print(f"[ckpt] {name}: {item['size'] / 1e6:.1f} MB", flush=True)
PY
  phase ckpts
fi

for spec in "${PULL_SPECS[@]}"; do
  pull_args "$spec"
  echo "[bootstrap] pull $spec"
  pixi run -e data python scripts/data/pull.py "${PULL_ARGS[@]}"
done
phase pull
echo "[bootstrap] done; data root: $DEST"
