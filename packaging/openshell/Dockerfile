# The Prometheus image, shaped for an OpenShell sandbox. Guide: docs/guide/openshell.md.
#
#   docker build -f packaging/openshell/Dockerfile -t prometheus-sandbox .
#   openshell sandbox create --name prometheus --from prometheus-sandbox \
#     --policy packaging/openshell/policy.yaml -- oara daemon
#
# A thin layer, because the official image (the root Dockerfile) already keeps every setting in ENV and
# every path under HOME, and never relies on its ENTRYPOINT: the sandbox replaces ENTRYPOINT and CMD with
# its own supervisor and runs the command given after `--`. What a sandbox needs on top:
#
#   /sandbox    the workspace, writable by the image's user. It becomes HOME too, so the config,
#               memory, logs and ~/.config/prometheus/env (the API token) live in the one place the
#               filesystem policy makes writable.
#   iproute2    for the sandbox's network namespace isolation.
#   PROMETHEUS_NONDUMPABLE=0  keeps /proc/<tid>/mem readable to OpenShell 0.1.12's
#                             seccomp-unotify network broker.
#
# The user stays the official image's 10001:10001, numeric and non-root, which the sandbox requires.
# BASE_IMAGE is a released tag; to build on an image you built yourself, pass --build-arg BASE_IMAGE=<tag>.

ARG BASE_IMAGE=ghcr.io/oaralabs/prometheus:latest
FROM ${BASE_IMAGE}

USER root
RUN set -eu; \
    apt-get update; \
    apt-get install -y --no-install-recommends iproute2; \
    rm -rf /var/lib/apt/lists/*; \
    install -d -o 10001 -g 10001 -m 0700 /sandbox

ENV HOME=/sandbox
# OpenShell 0.1.12's seccomp-unotify network broker intercepts connect(2) and
# reads the target sockaddr via process_vm_readv with a fallback to
# /proc/<tid>/mem; in our Docker-driver runs process_vm_readv returned EPERM
# (observed, cause not confirmed), so the fallback was used. Clearing the
# Linux dumpable flag (PR_SET_DUMPABLE=0) makes /proc/<tid>/mem root-owned
# (EACCES) for the same-UID broker, blocking all daemon egress. Little is lost
# by keeping the process dumpable here: the sandbox shell runs as the same user
# inside writable /sandbox and can already read ~/.config/prometheus/env (the
# API token file); note that /proc/<pid>/environ is also readable to same-UID
# children, so prefer OpenShell --provider over --env for upstream API keys.
# OpenShell's Landlock and egress network policy are the isolation boundary.
ENV PROMETHEUS_NONDUMPABLE=0
WORKDIR /sandbox
USER 10001:10001
