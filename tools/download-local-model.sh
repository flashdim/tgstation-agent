#!/bin/sh
set -eu

# Override both URL and checksum together to use a different, license-compatible GGUF.
url=${MODEL_URL:-https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf}
checksum=${MODEL_SHA256:-3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597}
directory=${MODEL_DIRECTORY:-models}
mkdir -p "$directory"
model="$directory/model.gguf"
if [ -f "$model" ]; then
    printf '%s  %s\n' "$checksum" "$model" | sha256sum --check
    exit 0
fi

temporary=$(mktemp "$directory/model.gguf.XXXXXX")
trap 'rm -f "$temporary"' EXIT
curl --fail --location --retry 3 --connect-timeout 20 --max-time 900 "$url" -o "$temporary"
printf '%s  %s\n' "$checksum" "$temporary" | sha256sum --check
mv "$temporary" "$model"
