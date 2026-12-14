#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export RUNTIME="${RUNTIME:-$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies}"
if [[ -z "${SKILL_DIR:-}" ]]; then
    SKILL_DIR=$(find "$HOME/.codex/plugins/cache/openai-primary-runtime/presentations" -type d -path '*/skills/presentations' | sort -V | tail -1)
fi
export SKILL_DIR
export RUNTIME_NODE_MODULES="$RUNTIME/node/node_modules"
: "${SKILL_DIR:?Set SKILL_DIR to the presentations skill directory}"
work=$(mktemp -d "${TMPDIR:-/tmp}/sm-talk.XXXXXXXX")
printf 'Build directory: %s\n' "$work"
ln -s "$RUNTIME/node/node_modules" "$work/node_modules"
"$RUNTIME/node/bin/node" --check build.mjs
"$RUNTIME/node/bin/node" build.mjs "$work"
base="$work/out/SuperMimic-R0-R1"
libreoffice "-env:UserInstallation=file://$work/office" --headless --convert-to pdf --outdir "$work/out" "$base.pptx"
/usr/bin/pdftoppm -scale-to 1500 -png "$base.pdf" "$work/slide"
"$RUNTIME/python/bin/python3" verify.py "$work/out"
printf 'Review the three renders in %s before archiving the two deliverables from out/.\n' "$work"
