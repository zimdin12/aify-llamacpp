#!/usr/bin/env bash
# Check for (and optionally apply) a llama.cpp update.
#
# Two things have to move together and neither fails loudly on its own:
#   1. the pinned :server-cuda image digest
#   2. the CUDA runtime base, which must match the CUDA version upstream builds
#      against -- stage 1 ships only llama-server + ggml libs, so libcudart and
#      libcublas come from our stage-2 base. A mismatch links a binary against a
#      different cuBLAS than it was built for.
#
# Usage:
#   scripts/update-llamacpp.sh            # report what would change
#   scripts/update-llamacpp.sh --apply    # rewrite the Dockerfile
set -euo pipefail

DOCKERFILE="$(cd "$(dirname "$0")/.." && pwd)/Dockerfile"
APPLY="${1:-}"
REPO="ggml-org/llama.cpp"
TAG="server-cuda"

say() { printf '%s\n' "$*"; }
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

command -v curl >/dev/null || fail "curl is required"

say "== current =="
CUR_DIGEST=$(grep -oE 'llama\.cpp:server-cuda@sha256:[a-f0-9]+' "$DOCKERFILE" | head -1 | cut -d@ -f2 || true)
CUR_CUDA=$(grep -oE 'nvidia/cuda:[0-9]+\.[0-9]+\.[0-9]+' "$DOCKERFILE" | head -1 | cut -d: -f2 || true)
say "  pinned digest : ${CUR_DIGEST:-none}"
say "  cuda runtime  : ${CUR_CUDA:-none}"

say ""
say "== upstream =="
TOKEN=$(curl -fsSL "https://ghcr.io/token?scope=repository:${REPO}:pull&service=ghcr.io" \
  | sed -n 's/.*"token":"\([^"]*\)".*/\1/p')
[ -n "$TOKEN" ] || fail "could not get a ghcr.io pull token"
NEW_DIGEST=$(curl -fsS -I \
  -H "Authorization: Bearer $TOKEN" \
  -H "Accept: application/vnd.oci.image.index.v1+json,application/vnd.docker.distribution.manifest.list.v2+json" \
  "https://ghcr.io/v2/${REPO}/manifests/${TAG}" \
  | tr -d '\r' | awk -F': ' 'tolower($1)=="docker-content-digest"{print $2}')
[ -n "$NEW_DIGEST" ] || fail "could not read the upstream digest"

# CUDA version upstream currently builds against
NEW_CUDA=$(curl -fsSL "https://raw.githubusercontent.com/${REPO}/master/.devops/cuda.Dockerfile" \
  | grep -oE 'ARG CUDA_VERSION=[0-9]+\.[0-9]+\.[0-9]+' | head -1 | cut -d= -f2)
[ -n "$NEW_CUDA" ] || fail "could not read upstream CUDA_VERSION"

say "  latest digest : $NEW_DIGEST"
say "  builds against CUDA $NEW_CUDA"

say ""
say "== patches =="
PATCH_DIR="$(dirname "$DOCKERFILE")/patches"
if compgen -G "$PATCH_DIR/*.patch" >/dev/null 2>&1; then
  for p in "$PATCH_DIR"/*.patch; do say "  $(basename "$p")"; done
  say "  NOTE: patches are applied during a source build and are NOT validated here."
  say "        After bumping, run: docker compose build --build-arg LLAMACPP_SOURCE_BUILD=1"
else
  say "  none (using the prebuilt upstream binary)"
fi

say ""
if [ "$CUR_DIGEST" = "${NEW_DIGEST#sha256:}" ] || [ "sha256:$CUR_DIGEST" = "$NEW_DIGEST" ]; then
  say "== already up to date =="
  [ "$CUR_CUDA" = "$NEW_CUDA" ] || say "  WARNING: cuda runtime $CUR_CUDA != upstream $NEW_CUDA"
  exit 0
fi

say "== would change =="
say "  digest: ${CUR_DIGEST:-none}"
say "      -> ${NEW_DIGEST}"
[ "$CUR_CUDA" = "$NEW_CUDA" ] && say "  cuda  : $CUR_CUDA (unchanged)" \
                              || say "  cuda  : ${CUR_CUDA:-none} -> $NEW_CUDA"

if [ "$APPLY" != "--apply" ]; then
  say ""
  say "Re-run with --apply to write these to the Dockerfile."
  exit 0
fi

sed -i -E "s|(llama\.cpp:server-cuda@)sha256:[a-f0-9]+|\1${NEW_DIGEST}|" "$DOCKERFILE"
sed -i -E "s|(nvidia/cuda:)[0-9]+\.[0-9]+\.[0-9]+|\1${NEW_CUDA}|" "$DOCKERFILE"
say ""
say "Dockerfile updated. Now:"
say "  1. docker compose build"
say "  2. docker run --rm --gpus all aify-llamacpp:latest llama-server --version"
say "  3. docker tag aify-llamacpp-inference:latest aify-llamacpp:latest"
say "  4. in the router: docker compose up -d   (stale sub-containers are recreated automatically)"
