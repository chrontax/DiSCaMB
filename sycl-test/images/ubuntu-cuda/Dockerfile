# Ubuntu + CUDA test image. Build context: sycl-test/images/
# DPC++ is the self-built toolchain from the chrontax/DiSCaMB release below,
# built with CUDA 13.5. The kernels are compiled to PTX with CUDA_VERSION, the
# minimum CUDA the tests support: the host driver must support at least it
# (see "Backend versions" in sycl-test/README.md).
ARG CUDA_VERSION=13.0.1
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    MAMBA_ROOT_PREFIX=/opt/micromamba \
    DPCPP_ROOT=/opt/dpcpp \
    DPCPP_URL=https://github.com/chrontax/DiSCaMB/releases/download/toolchain-b76d4c434346735e16e94fa28b7db7e9f0b42afd/b76d4c434346735e16e94fa28b7db7e9f0b42afd-CU13.5-RocM10.2-static-noble.tar.zst \
    TEST_SYSTEM=ubuntu \
    TEST_BACKEND=cuda \
    BUILD_KIND=sycl \
    SYCL_TARGETS=nvptx64-nvidia-cuda \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential git curl ca-certificates bzip2 tar zstd \
    && rm -rf /var/lib/apt/lists/*

# Own layer, so changes to the environment do not download DPC++ again.
COPY common/install-toolchain.sh /opt/discamb-testing/
RUN /opt/discamb-testing/install-toolchain.sh "$DPCPP_URL" "$DPCPP_ROOT"

# Heavy, rarely changing layer: micromamba and the environment.
COPY common/provision.sh common/environment.yml /opt/discamb-testing/
RUN /opt/discamb-testing/provision.sh

# The nsys report importer of the CUDA image needs libdw (set 6 profiling).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libdw1 \
    && rm -rf /var/lib/apt/lists/*

COPY common/env-exec common/check-backend.sh common/build-pydiscamb.sh common/run-tests.sh /opt/discamb-testing/
WORKDIR /work
ENTRYPOINT ["/opt/discamb-testing/run-tests.sh"]
