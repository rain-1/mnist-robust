#!/usr/bin/env bash
set -euo pipefail
# Arguments after the architecture are passed through to src.train.
architecture=${1:-SmallMLP}
if (( $# )); then shift; fi
case "$architecture" in
    SmallMLP) prefix=; name=small ;;
    TinyMLP) prefix=tiny-; name=tiny ;;
    SmallCNN) prefix=; name=cnn ;;
    *) echo "Choose TinyMLP, SmallMLP or SmallCNN" >&2; exit 2 ;;
esac
for seed in 42 43 44; do
    for method in baseline pgd ibp dual; do
        python -m src.train --config "configs/$prefix$method.yaml" --architecture "$architecture" \
            --seed "$seed" --output "artifacts/models/$name-$method-$seed.pt" "$@"
    done
done
