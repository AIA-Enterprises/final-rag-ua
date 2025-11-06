#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: scripts/backup.sh [options]

Creates an encrypted tarball containing data/openwebui/webui.db and the entire
Qdrant storage directory. The archive is encrypted with AES-256-CBC using
OpenSSL with PBKDF2 hardening.

Options:
  -o, --output-dir DIR     Directory to place the backup (default: backups)
  -f, --filename NAME      Override generated filename
  -p, --passphrase-file F  Read encryption passphrase from file
  -P, --passphrase TEXT    Provide passphrase via argument (discouraged)
  --stdout                 Write encrypted archive to stdout instead of file
  --no-checksum            Skip SHA256 checksum generation
  -h, --help               Show this message and exit

Environment overrides:
  BACKUP_OUTPUT_DIR, BACKUP_FILENAME, BACKUP_PASSPHRASE_FILE,
  BACKUP_PASSPHRASE
USAGE
}

require_cmd() {
  local cmd=$1
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "error: required command '$cmd' not found" >&2
    exit 1
  fi
}

OUTPUT_DIR=${BACKUP_OUTPUT_DIR:-backups}
FILENAME=${BACKUP_FILENAME:-}
PASSPHRASE_FILE=${BACKUP_PASSPHRASE_FILE:-}
PASSPHRASE=${BACKUP_PASSPHRASE:-}
WRITE_STDOUT=false
WRITE_CHECKSUM=true

while [[ $# -gt 0 ]]; do
  case "$1" in
    -o|--output-dir)
      OUTPUT_DIR=$2
      shift 2
      ;;
    -f|--filename)
      FILENAME=$2
      shift 2
      ;;
    -p|--passphrase-file)
      PASSPHRASE_FILE=$2
      shift 2
      ;;
    -P|--passphrase)
      PASSPHRASE=$2
      shift 2
      ;;
    --stdout)
      WRITE_STDOUT=true
      shift
      ;;
    --no-checksum)
      WRITE_CHECKSUM=false
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown option '$1'" >&2
      usage >&2
      exit 1
      ;;
  esac
done

require_cmd tar
require_cmd openssl
require_cmd date
if $WRITE_CHECKSUM; then
  require_cmd sha256sum
fi

WEBUI_DB="data/openwebui/webui.db"
QDRANT_DIR="data/qdrant"

if [[ ! -f $WEBUI_DB ]]; then
  echo "error: missing $WEBUI_DB" >&2
  exit 1
fi

if [[ ! -d $QDRANT_DIR ]]; then
  echo "error: missing $QDRANT_DIR" >&2
  exit 1
fi

if [[ -n $PASSPHRASE_FILE ]]; then
  if [[ ! -f $PASSPHRASE_FILE ]]; then
    echo "error: passphrase file '$PASSPHRASE_FILE' not found" >&2
    exit 1
  fi
  PASSPHRASE=$(<"$PASSPHRASE_FILE")
  PASSPHRASE=${PASSPHRASE%$'\r'}
  PASSPHRASE=${PASSPHRASE%$'\n'}
fi

if [[ -z $PASSPHRASE ]]; then
  echo "error: provide passphrase via --passphrase-file or BACKUP_PASSPHRASE" >&2
  exit 1
fi

TMP_PASS=$(mktemp)
trap 'rm -f "$TMP_PASS"' EXIT
printf '%s' "$PASSPHRASE" >"$TMP_PASS"
chmod 600 "$TMP_PASS"
unset PASSPHRASE

TIMESTAMP=$(date -u +%Y%m%dT%H%M%SZ)
if [[ -z $FILENAME ]]; then
  FILENAME="agentic-rag_backup_${TIMESTAMP}.tar.gz.enc"
fi

if $WRITE_STDOUT; then
  OUTPUT_TARGET=/dev/stdout
else
  mkdir -p "$OUTPUT_DIR"
  OUTPUT_TARGET="$OUTPUT_DIR/$FILENAME"
  if [[ -e $OUTPUT_TARGET ]]; then
    echo "error: output file $OUTPUT_TARGET already exists" >&2
    exit 1
  fi
fi

echo "[+] Creating encrypted backup ${OUTPUT_TARGET##*/}" >&2

tar -czf - \
  "$WEBUI_DB" \
  "$QDRANT_DIR" | \
  openssl enc -aes-256-cbc -pbkdf2 -iter 200000 -salt -out "$OUTPUT_TARGET" -pass file:"$TMP_PASS"

echo "[✓] Backup written to $OUTPUT_TARGET" >&2

if ! $WRITE_STDOUT && $WRITE_CHECKSUM; then
  CHECKSUM_FILE="$OUTPUT_TARGET.sha256"
  sha256sum "$OUTPUT_TARGET" >"$CHECKSUM_FILE"
  echo "[✓] Checksum saved to $CHECKSUM_FILE" >&2
fi

exit 0
