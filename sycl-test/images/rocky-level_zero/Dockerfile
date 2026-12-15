# Rocky Linux + Intel GPU (Level Zero) test image. Build context: sycl-test/images/
# Level Zero over Intel's compute-runtime, JIT SPIR-V (spir64) so one build runs
# on integrated Xe and Arc alike. Xe-LP/Xe-LPG integrated GPUs and Arc A-series
# have no FP64 hardware; the two compute-runtime settings below turn on its FP64
# emulation (Xe2: Arc B-series, Lunar Lake, has native FP64). The persistent
# SYCL cache keeps JIT results across processes, so the warm-up carries over.
# Intel's GPU repository has no RHEL 10 section; EPEL 10 packages the stack.
# DPC++ is the self-built toolchain from the chrontax/DiSCaMB release below; its
# Level Zero adapter is built into the SYCL runtime.
FROM rockylinux/rockylinux:10

ENV MAMBA_ROOT_PREFIX=/opt/micromamba \
    DPCPP_ROOT=/opt/dpcpp \
    DPCPP_URL=https://github.com/chrontax/DiSCaMB/releases/download/toolchain-b76d4c434346735e16e94fa28b7db7e9f0b42afd/b76d4c434346735e16e94fa28b7db7e9f0b42afd-CU13.5-RocM10.2-static-noble.tar.zst \
    TEST_SYSTEM=rocky \
    TEST_BACKEND=level_zero \
    BUILD_KIND=sycl \
    SYCL_TARGETS=spir64 \
    SYCL_CACHE_PERSISTENT=1 \
    OverrideDefaultFP64Settings=1 \
    IGC_EnableDPEmulation=1

RUN dnf install -y epel-release \
    && dnf install -y --allowerasing \
        gcc gcc-c++ make git curl ca-certificates bzip2 tar zstd findutils \
        oneapi-level-zero intel-level-zero intel-opencl \
    && dnf clean all

# Own layer, so changes to the environment do not download DPC++ again.
COPY common/install-toolchain.sh /opt/discamb-testing/
RUN /opt/discamb-testing/install-toolchain.sh "$DPCPP_URL" "$DPCPP_ROOT"

# Heavy, rarely changing layer: micromamba and the environment.
COPY common/provision.sh common/environment.yml /opt/discamb-testing/
RUN /opt/discamb-testing/provision.sh

COPY common/env-exec common/check-backend.sh common/build-pydiscamb.sh common/run-tests.sh /opt/discamb-testing/
WORKDIR /work
ENTRYPOINT ["/opt/discamb-testing/run-tests.sh"]
