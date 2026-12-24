#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
name="${1:-v1}"
case "$name" in
    v1|v1-holdout|v1-long|v2|investigation|focused-facts|focused-quality|results) ;;
    *) printf 'Usage: %s [v1|v1-holdout|v1-long|v2|investigation|focused-facts|focused-quality|results]\n' "$0" >&2; exit 2 ;;
esac
pandoc --from=gfm+yaml_metadata_block --pdf-engine=typst "$name.md" -o "$name.pdf"
