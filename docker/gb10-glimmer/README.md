# Muse Glimmer 1.5 on one GB10

A package that installs UnieInfer and Muse Glimmer 1.5 30B (NVFP4, with its
draft) on a GB10 with one command:

```bash
bash install.sh
```

It checks the computer, loads the image, downloads and verifies the models,
starts the server and asks it a test question. Running it again is safe.

- **Needs:** a GB10 with Docker, Docker Compose and the NVIDIA driver, 65 GB of
  available memory, 130 GB of free disk, and internet access the first time.
- **Address:** `http://127.0.0.1:8101/v1`, model name `glimmer`, no API key. Only
  this computer can reach it. Containers on a network joined to
  `unieinfer-glimmer` use `http://unieinfer-glimmer:8000/v1`.
- **After a power cycle** the server starts by itself.
- **Memory:** the server ends itself when less than 12 GB is available on the
  computer, and Docker starts it again.
- **Conversations:** the KV cache of past prompts stays on disk, up to 200 GB, in
  the volume `unieinfer_kv`.

| Task | Command, in this directory |
| --- | --- |
| Stop | `docker compose stop` |
| Start | `docker compose up -d` |
| Log | `docker compose logs --tail 100` |
| Forget all cached conversations | `docker compose down -v`, then `bash install.sh` |
| Remove | `docker compose down -v`, then delete this directory |

## Install without internet access

Put the image next to `install.sh` as `image.tar` (from `docker save`) and the two
model directories under `models/`. `install.sh` then downloads nothing.

## Licences

The image carries UnieInfer's licence in `/licenses/UnieInfer`. The model files
include `LICENSE` (Apache 2.0) and `USAGE_POLICY.md`, which excludes some uses,
among them use by people under 18, military use and operating critical
infrastructure. Read it before you hand the server to users.

## Build the package

On a GB10, from the repository root, with the kernel cache of a server that has
answered with these flags (its `/root/.cache`) copied to `CACHE`:

```bash
docker build -f docker/Dockerfile.gb10 -t unieinfer:base .
mkdir context && cp -a CACHE context/cache
cp LICENSE docker/gb10-glimmer/guard.sh context/
docker build -f docker/gb10-glimmer/Dockerfile --build-arg BASE=unieinfer:base -t IMAGE context
```

Copy `compose.yaml`, `install.sh`, `models.txt`, `models.sha256`, `LICENSE` and this
file to a directory and write `UNIEINFER_IMAGE=IMAGE` to `.env` there.
