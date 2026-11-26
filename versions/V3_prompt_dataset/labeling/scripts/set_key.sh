#!/usr/bin/env bash
# Store the OpenAI API key in the project's git-ignored .env (permissions 600) without echoing it.
# Run in a normal terminal:  bash versions/V3_prompt_dataset/labeling/scripts/set_key.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
ENV_FILE="$ROOT/.env"
umask 077
printf 'Paste the OpenAI API key (input hidden), then press Enter: '
IFS= read -rs KEY
echo
if [ -z "${KEY}" ]; then echo "No key entered; nothing written."; exit 1; fi
TMP="$(mktemp "$ROOT/.env.XXXXXX")"
if [ -f "$ENV_FILE" ]; then grep -v '^OPENAI_API_KEY=' "$ENV_FILE" > "$TMP" || true; fi
printf 'OPENAI_API_KEY=%s\n' "$KEY" >> "$TMP"
unset KEY
chmod 600 "$TMP"
mv "$TMP" "$ENV_FILE"
grep -qxF '.env' "$ROOT/.gitignore" 2>/dev/null || echo '.env' >> "$ROOT/.gitignore"
echo "Saved to $ENV_FILE (permissions 600). The key was not printed."
