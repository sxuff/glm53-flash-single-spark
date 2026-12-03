#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
image="${IMAGE:-sxuff/glm53f-gr8-opt4:1}"
revision=e4950b44d2cc0454b3919b28b1a483583b8ccd97
source_tree=1c0cb6423b086f472af1f061bf717e7f81568c80
patch_sha=afe142e48d34e923be9c88429860f449844e6bdc8afcb0b11b23a11543f75501

(cd "$here" && printf '%s  glm53f-opt4.patch\n' "$patch_sha" | sha256sum --check)
build_dir="$(mktemp -d)"
trap 'rm -rf -- "$build_dir"' EXIT
src="$build_dir/gr8"
git init -q "$src"
git -C "$src" fetch -q --depth=1 https://github.com/kindlingai/gr8.git "$revision"
git -C "$src" checkout -q --detach FETCH_HEAD
if [[ "$(git -C "$src" rev-parse HEAD)" != "$revision" || "$(git -C "$src" rev-parse 'HEAD^{tree}')" != "$source_tree" ]]; then
  echo "Unexpected GR8 source revision or tree." >&2
  exit 1
fi
git -C "$src" apply --check "$here/glm53f-opt4.patch"
git -C "$src" apply "$here/glm53f-opt4.patch"
cp "$here/entrypoint-opt4.sh" "$src/docker/entrypoint-opt4.sh"
# Append only the packaging stage onto GR8's Dockerfile so BuildKit copies the
# freshly built Rust binaries and Flash INT4 engine onto the pinned runtime image.
cat "$src/Dockerfile" > "$build_dir/Dockerfile"
printf '\n' >> "$build_dir/Dockerfile"
cat "$here/Dockerfile.opt4" >> "$build_dir/Dockerfile"
docker buildx build --platform linux/arm64 --target sxuff-glm53f-opt4 --load \
  --tag "$image" --file "$build_dir/Dockerfile" "$src"
docker image inspect --format 'Built {{.Id}}' "$image"
