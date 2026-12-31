# Delivery image: a GB10 image plus the kernels one server run compiled, so the
# first start compiles nothing. See README.md in this directory.
ARG BASE
FROM ${BASE}
# FlashInfer's ninja rebuilds a kernel that is older than its sources.
RUN SP=$(python3 -c "import flashinfer,os;print(os.path.dirname(flashinfer.__file__))") && \
    find "$SP" -exec touch -h -d 2026-01-01 {} +
COPY cache /root/.cache
COPY guard.sh /guard.sh
COPY LICENSE /licenses/UnieInfer/LICENSE
ENV TRITON_CACHE_DIR=/root/.cache/triton
