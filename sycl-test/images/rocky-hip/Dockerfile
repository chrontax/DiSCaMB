# Rocky Linux + ROCm (HIP) test image. Build context: sycl-test/images/
# SYCL_TARGETS (amd_gpu_<gfx>) is passed by test-linux.sh at run time: HIP code
# is compiled ahead of time for the host's GPU architectures.
# DPC++ is the self-built toolchain from the chrontax/DiSCaMB release below; its
# HIP adapter links libamdhip64.so.7, hence ROCm 7.x (AMD ships only 7.x for
# Rocky Linux 10).
FROM rockylinux/rockylinux:10

ARG ROCM_VERSION=7.2.4
ENV MAMBA_ROOT_PREFIX=/opt/micromamba \
    DPCPP_ROOT=/opt/dpcpp \
    DPCPP_URL=https://github.com/chrontax/DiSCaMB/releases/download/toolchain-b76d4c434346735e16e94fa28b7db7e9f0b42afd/b76d4c434346735e16e94fa28b7db7e9f0b42afd-CU13.5-RocM10.2-static-noble.tar.zst \
    TEST_SYSTEM=rocky \
    TEST_BACKEND=hip \
    BUILD_KIND=sycl

RUN printf '[rocm]\nname=ROCm %s\nbaseurl=https://repo.radeon.com/rocm/el10/%s/main\nenabled=1\ngpgcheck=1\ngpgkey=https://repo.radeon.com/rocm/rocm.gpg.key\n' \
        "$ROCM_VERSION" "$ROCM_VERSION" >/etc/yum.repos.d/rocm.repo \
    && dnf install -y --allowerasing \
        gcc gcc-c++ make git curl ca-certificates bzip2 tar zstd findutils \
        hip-runtime-amd rocm-device-libs rocminfo \
    && dnf clean all \
    && echo /opt/rocm/lib >/etc/ld.so.conf.d/rocm.conf && ldconfig

# Own layer, so changes to the environment do not download DPC++ again.
COPY common/install-toolchain.sh /opt/discamb-testing/
RUN /opt/discamb-testing/install-toolchain.sh "$DPCPP_URL" "$DPCPP_ROOT"

# Heavy, rarely changing layer: micromamba and the environment.
COPY common/provision.sh common/environment.yml /opt/discamb-testing/
RUN /opt/discamb-testing/provision.sh

COPY common/env-exec common/check-backend.sh common/build-pydiscamb.sh common/run-tests.sh /opt/discamb-testing/
WORKDIR /work
ENTRYPOINT ["/opt/discamb-testing/run-tests.sh"]
