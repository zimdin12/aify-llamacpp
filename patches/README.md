# llama.cpp patches

Patches applied on top of **upstream** llama.cpp when building from source, so we
can borrow features from forks without adopting a fork wholesale (and without
falling behind upstream, which moves fast).

Empty by default. With no patches here, use the prebuilt path — it is faster and
there is nothing to apply.

## How it works

`../Dockerfile` has two stage-1 variants:

| variant | what it does | when |
|---|---|---|
| `prebuilt` (default) | copies the official `:server-cuda` binary | no patches needed |
| `source` | clones upstream at `LLAMACPP_REF`, applies `*.patch` in filename order, builds | you want patched features |

```bash
# default, no compile
docker compose build

# patched build (tens of minutes: it compiles CUDA kernels)
docker compose build \
  --build-arg LLAMACPP_VARIANT=source \
  --build-arg LLAMACPP_REF=b10133
```

`CUDA_ARCHITECTURES` defaults to `89` (Ada / RTX 4090). Set it for other cards —
building all architectures is much slower.

## Adding a patch

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git remote add fork <fork-url> && git fetch fork
git format-patch -1 <fork-commit> --stdout > ../patches/010-short-description.patch
```

Number them so the apply order is explicit. Keep each patch to one feature — when
one stops applying after an upstream bump you want to drop or rewrite just that one.

## Rules

- **Patches must apply cleanly or the build fails.** Deliberate: a patch that was
  upstreamed, or that has bit-rotted, should be noticed rather than silently skipped.
- **Pin `LLAMACPP_REF`** to the tag the patches were generated against. Bumping the
  ref and the patches are separate decisions.
- **Re-verify after any bump.** `scripts/update-llamacpp.sh` reports which patches
  exist but cannot check they still apply — only a source build proves that.
- **Prefer upstreaming.** A patch merged upstream is one you stop maintaining.

## After a patched build

The router's sub-containers pin the image they were created from, so a rebuild does
not reach them on its own. The router detects the changed image and recreates them
on next use — but confirm:

```bash
docker tag aify-llamacpp-inference:latest aify-llamacpp:latest
docker exec llamacpp-router-service curl -s localhost:11434/ready
```

And re-run the tokenizer parity check: a patched build could in principle change
tokenization, which is exactly the kind of silent difference the gate exists for.

```bash
docker exec llamacpp-router-service python scripts/verify_tokenizer_parity.py --all
```
