#!/usr/bin/env bash
# Bootstrap a fresh Ubuntu GPU VM: install pixi, clone the repo, install the
# operator's .env, set up the data env, and pull the working set to local disk.
set -euo pipefail

DEFAULT_REPO_URL="https://github.com/Kyaw-Thiha/snow-blind"
DEFAULT_REF="main"

usage() {
  cat <<'EOF'
Usage: bootstrap.sh --dataset NAME [options]

Options:
  --env-file PATH   operator's .env, copied to REPO_DIR/.env with mode 600
  --dataset NAME    cadc or cadc_clear
  --split NAME      test, train or val
  --parts LIST      comma-separated shard parts (labeled, raw_lidar, raw_poses)
  --drives LIST     comma-separated drive ids YYYY_MM_DD/NNNN
  --workers N       parallel shard downloads passed to pull.py
  --dest DIR        dataset root (default: /workspace/snowblind,
                    /ephemeral/snowblind or ~/snowblind-data)
  --repo-url URL    git URL or local path
                    (default: https://github.com/Kyaw-Thiha/snow-blind)
  --ref REF         branch, tag or commit (default: main)
  --repo-dir DIR    checkout location (default: ~/snow-blind)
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
SKIP_INSTALL=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --env-file) ENV_FILE="${2:?--env-file needs a value}"; shift 2 ;;
    --dataset) DATASET="${2:?--dataset needs a value}"; shift 2 ;;
    --split) SPLIT="${2:?--split needs a value}"; shift 2 ;;
    --parts) PARTS="${2:?--parts needs a value}"; shift 2 ;;
    --drives) DRIVES="${2:?--drives needs a value}"; shift 2 ;;
    --workers) WORKERS="${2:?--workers needs a value}"; shift 2 ;;
    --dest) DEST="${2:?--dest needs a value}"; shift 2 ;;
    --repo-url) REPO_URL="${2:?--repo-url needs a value}"; shift 2 ;;
    --ref) REF="${2:?--ref needs a value}"; shift 2 ;;
    --repo-dir) REPO_DIR="${2:?--repo-dir needs a value}"; shift 2 ;;
    --skip-install) SKIP_INSTALL=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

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
  if [[ -z "$ENV_FILE" ]]; then
    echo "error: --env-file is required" >&2
    exit 2
  fi
  if [[ ! -f "$ENV_FILE" ]]; then
    echo "error: env file not found: $ENV_FILE" >&2
    exit 2
  fi
fi

PULL_ARGS=(--dataset "$DATASET" --dest "$DEST")
if [[ -n "$SPLIT" ]]; then PULL_ARGS+=(--split "$SPLIT"); fi
if [[ -n "$PARTS" ]]; then PULL_ARGS+=(--parts "$PARTS"); fi
if [[ -n "$DRIVES" ]]; then PULL_ARGS+=(--drives "$DRIVES"); fi
if [[ -n "$WORKERS" ]]; then PULL_ARGS+=(--workers "$WORKERS"); fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "dry-run: no changes will be made"
  echo "  repo: git clone $REPO_URL -> $REPO_DIR (ref $REF)"
  if [[ -n "$ENV_FILE" ]]; then
    echo "  env: copy $ENV_FILE -> $REPO_DIR/.env (mode 600)"
  else
    echo "  env: copy <--env-file> -> $REPO_DIR/.env (mode 600)"
  fi
  echo "  install: apt-get install zstd git curl"
  if [[ "$SKIP_INSTALL" -eq 0 ]]; then
    echo "  install: curl -fsSL https://pixi.sh/install.sh | bash"
  fi
  echo "  install: pixi install -e data"
  echo "  pull: pixi run -e data python scripts/data/pull.py ${PULL_ARGS[*]}"
  exit 0
fi

if [[ "$SKIP_INSTALL" -eq 0 ]]; then
  SUDO=()
  if [[ "$EUID" -ne 0 ]]; then SUDO=(sudo); fi
  "${SUDO[@]}" apt-get update -qq
  "${SUDO[@]}" apt-get install -y -qq --no-install-recommends zstd git curl
fi

if [[ "$SKIP_INSTALL" -eq 0 ]] && ! command -v pixi >/dev/null 2>&1; then
  curl -fsSL https://pixi.sh/install.sh | bash
fi
export PATH="$HOME/.pixi/bin:$PATH"
if ! command -v pixi >/dev/null 2>&1; then
  echo "error: pixi not found after install" >&2
  exit 1
fi

if [[ -d "$REPO_DIR/.git" ]]; then
  git -C "$REPO_DIR" fetch --depth 1 origin "$REF"
else
  mkdir -p "$(dirname "$REPO_DIR")"
  git clone --no-checkout "$REPO_URL" "$REPO_DIR"
  git -C "$REPO_DIR" fetch --depth 1 origin "$REF"
fi
git -C "$REPO_DIR" checkout --detach FETCH_HEAD

# Copy silently so secrets never reach logs; install sets mode 600.
install -m 600 "$ENV_FILE" "$REPO_DIR/.env"
echo "[bootstrap] installed .env (mode 600)"

cd "$REPO_DIR"
pixi install -e data
pixi run -e data python scripts/data/pull.py "${PULL_ARGS[@]}"
echo "[bootstrap] done; data root: $DEST"
