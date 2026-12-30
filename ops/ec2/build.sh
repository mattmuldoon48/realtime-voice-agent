#!/usr/bin/env bash
# Build and exercise the ARM64 worker without AWS credentials or a registry push.
set -euo pipefail
cd "$(dirname "$0")/../.."
tag=realtime-voice-agent:ec2

if [[ $# -gt 1 || ( $# -eq 1 && $1 != --from-export && $1 != --prepare ) ]]; then
    echo "Usage: bash ops/ec2/build.sh [--prepare|--from-export]" >&2
    exit 2
fi

mkdir -p dist
work=$(mktemp -d dist/.ec2.XXXXXXXX)
trap 'rm -rf "$work"' EXIT
if [[ ${1:-} == --from-export ]]; then
    # Use the frozen inputs in a portable source kit, even outside a Git clone.
    cp dist/ec2-source/{context.tar,smoke.py,REVISION,SHA256SUMS} "$work/"
    if ! (cd "$work" && shasum -a 256 context.tar smoke.py REVISION | cmp - SHA256SUMS); then
        echo "The frozen source checksum list is incomplete or does not match." >&2
        exit 1
    fi
else
    rev=$(git rev-parse --verify HEAD)
    if ! git diff --quiet "$rev" --; then
        echo "Commit or set aside tracked edits before preparing a release." >&2
        exit 1
    fi
    git archive --format=tar "$rev" -- .dockerignore Dockerfile README.md pyproject.toml uv.lock src > "$work/context.tar"
    git show "$rev:ops/ec2/smoke.py" > "$work/smoke.py"
    printf '%s\n' "$rev" > "$work/REVISION"
    if [[ ${1:-} == --prepare ]]; then
        (cd "$work" && shasum -a 256 context.tar smoke.py REVISION > SHA256SUMS)
        if [[ -e dist/ec2-source ]]; then
            echo "Move the existing dist/ec2-source folder before preparing another kit." >&2
            exit 1
        fi
        mv "$work" dist/ec2-source
        echo "Prepared Docker inputs only. Run bash ops/ec2/build.sh --from-export to build."
        exit 0
    fi
fi

rev=$(cat "$work/REVISION")
[[ $rev =~ ^[0-9a-f]{40}$ ]] || { echo "Invalid source revision" >&2; exit 1; }
out="dist/ec2-$rev"
if [[ -e $out ]]; then
    echo "Move the existing $out folder before rebuilding." >&2
    exit 1
fi
docker build --platform linux/arm64 --label "org.opencontainers.image.revision=$rev" \
    --tag "$tag" - < "$work/context.tar"
inspect() {
    docker image inspect --format '{{.Os}}/{{.Architecture}} {{index .Config.Labels "org.opencontainers.image.revision"}} {{.Id}}' "$tag"
}
identity=$(inspect)
image=${identity##* }
if [[ ! $image =~ ^sha256:[0-9a-f]{64}$ || $identity != "linux/arm64 $rev $image" ]]; then
    echo "Unexpected worker platform, revision or image ID." >&2
    exit 1
fi
docker run --rm -i --pull=never --platform linux/arm64 --network none --read-only \
    --cap-drop ALL --security-opt no-new-privileges --memory 600m --pids-limit 140 \
    --tmpfs /tmp:rw,nosuid,nodev,noexec,size=12m "$image" python -I - < "$work/smoke.py"

# Saving the tag is required by upload.py. Check it still names the tested image.
mkdir "$work/output"
docker image save --platform linux/arm64 "$tag" | gzip -n -1 > "$work/output/voice.tar.gz"
if [[ $(inspect) != "$identity" ]]; then
    echo "The image tag changed during the build." >&2
    exit 1
fi
printf '%s\n' "$identity" > "$work/output/BUILD"
(cd "$work/output" && shasum -a 256 voice.tar.gz BUILD > SHA256SUMS)
mv "$work/output" "$out"
echo "Built and smoke-tested $out/voice.tar.gz. No upload or restart performed."
