#!/bin/bash
set -eu
cd "$(dirname "$0")"
game="${STS2_APP:-$HOME/Library/Application Support/Steam/steamapps/common/Slay the Spire 2/SlayTheSpire2.app}"
resources="$game/Contents/Resources"
assemblies="$resources/data_sts2_macos_arm64"
destination="$game/Contents/MacOS/mods/SpireCoach"
test -f "$assemblies/sts2.dll"
grep -Eq '"version"[[:space:]]*:[[:space:]]*"v0\.111\.1"' "$resources/release_info.json" || {
  echo "This adapter only supports v0.111.1." >&2
  exit 1
}
if [[ -x ../../.local/sdk/dotnet ]]; then
  export DOTNET_ROOT="$PWD/../../.local/sdk" DOTNET_CLI_HOME="$PWD/../../.local"
  export PATH="$DOTNET_ROOT:$PATH"
fi
dotnet build SpireCoach.csproj -c Release -p:GameDir="$assemblies" -p:NuGetAudit=false
mkdir -p "$destination"
cp bin/Release/net9.0/SpireCoach.dll SpireCoach.json "$destination/"
echo "Installed in $destination. Restart STS2 through Steam."
