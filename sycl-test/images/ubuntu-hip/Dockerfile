# Ubuntu + ROCm (HIP) test image. Build context: sycl-test/images/
# SYCL_TARGETS (amd_gpu_<gfx>) is passed by test-linux.sh at run time: HIP code
# is compiled ahead of time for the host's GPU architectures.
# DPC++ is the self-built toolchain from the chrontax/DiSCaMB release below; its
# HIP adapter links libamdhip64.so.7, hence ROCm 7.x.
ARG ROCM_VERSION=7.2.4
FROM rocm/dev-ubuntu-24.04:${ROCM_VERSION}

ENV DEBIAN_FRONTEND=noninteractive \
    MAMBA_ROOT_PREFIX=/opt/micromamba \
    DPCPP_ROOT=/opt/dpcpp \
    DPCPP_URL=https://github.com/chrontax/DiSCaMB/releases/download/toolchain-b76d4c434346735e16e94fa28b7db7e9f0b42afd/b76d4c434346735e16e94fa28b7db7e9f0b42afd-CU13.5-RocM10.2-static-noble.tar.zst \
    TEST_SYSTEM=ubuntu \
    TEST_BACKEND=hip \
    BUILD_KIND=sycl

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

COPY common/env-exec common/check-backend.sh common/build-pydiscamb.sh common/run-tests.sh /opt/discamb-testing/
WORKDIR /work
ENTRYPOINT ["/opt/discamb-testing/run-tests.sh"]
