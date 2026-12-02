#!/usr/bin/env bash
# Build and test plugin/sdk outside the workspace, against the root module of
# this tree rather than the published version its go.mod requires: a change may
# touch both modules.
#
# The replace goes into a copy of go.mod, never into the committed one. -mod=mod
# lets go update that copy when the root module raises a dependency the sdk
# shares; it would also let go add a requirement the committed go.mod lacks,
# so the copy must not end up with a direct requirement the committed go.mod
# does not list.
set -euo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd)
sdk="$root/plugin/sdk"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

cp "$sdk/go.mod" "$sdk/go.sum" "$tmp"/

cd "$sdk"
go mod edit -modfile="$tmp/go.mod" -replace "github.com/bornholm/genai=$root"

export GOWORK=off
go build -mod=mod -modfile="$tmp/go.mod" ./...
go test -mod=mod -modfile="$tmp/go.mod" ./...

# The paths of the direct requirements of a go.mod file.
direct() {
	awk '
		/^require \($/ { block = 1; next }
		block && /^\)$/ { block = 0; next }
		/\/\/ indirect/ { next }
		block { print $1; next }
		/^require / { print $2 }
	' "$1" | sort
}

missing=$(comm -13 <(direct "$sdk/go.mod") <(direct "$tmp/go.mod"))
if [ -n "$missing" ]; then
	echo "plugin/sdk/go.mod lacks direct requirements its code needs:" >&2
	echo "$missing" | sed 's/^/  /' >&2
	echo "run 'cd plugin/sdk && GOWORK=off go mod tidy' (with the root module tagged) and commit the result" >&2
	exit 1
fi
