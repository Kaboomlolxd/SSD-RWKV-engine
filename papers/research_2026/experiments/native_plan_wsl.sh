#!/usr/bin/env bash
# Run as bash native_plan_wsl.sh "/mnt/c/.../SSD mamba" "/mnt/c/.../evidence/new-study".
set -euo pipefail

workspace=$1
evidence=$2
export PATH="$HOME/.local/bin:$PATH"
runtime_zip="$workspace/papers/research_2026/release/2026-11-25-engine-v5/runtime-source.zip"
reference="$workspace/papers/research_2026/evidence/2026-11-25-native-plan-small"
experiment="$workspace/papers/research_2026/experiments/native_plan_portability.py"
stage=$(mktemp -d "$HOME/ssd-rwkv-study-XXXXXXXX")
mkdir -p "$evidence"
(
    set -C
    {
        printf 'Source SHA-256: '; sha256sum "$runtime_zip"
        printf 'Native probe SHA-256: '; sha256sum "$experiment"
        printf 'Driver SHA-256: '; sha256sum "$0"
        printf 'Fresh directory: %s\n' "$stage"
        uname -a
        cat /etc/os-release
        gcc --version
        uv --version
    } > "$evidence/environment.log"
)
exec > "$evidence/build-and-probe.log" 2>&1
trap 'printf "%s\n" "$?" > "$evidence/exit-status.txt"' EXIT
unzip -q "$runtime_zip" -d "$stage/source"
python3 "$stage/source/verify_runtime_source.py" | tee "$evidence/source-audit.log"
mkdir -p "$stage/inputs/pack"
cp -- "$reference/rwkv7-g1d-0.1b.plan" "$stage/inputs/"
cp -- "$workspace/test_model/rwkv7-g1d-0.1b-20260129-ctx8192-FP16.bin" "$stage/inputs/"
for name in manifest.json meta.json weights.bin; do
    cp -- "$workspace/test_model/runtime_pack/$name" "$stage/inputs/pack/"
done
cp -- "$experiment" "$stage/"
cd "$stage"
uv venv --python 3.12 "$stage/venv"
uv pip install --python "$stage/venv/bin/python" --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python "$stage/venv/bin/python" 'cmake>=3.21,<4' 'numpy>=1.24' 'safetensors>=0.4' 'pyyaml>=6' 'numba>=0.66'
uv pip freeze --python "$stage/venv/bin/python" > "$evidence/python-dependencies.txt"
cmake="$stage/venv/bin/cmake"
"$cmake" --version
"$cmake" -S source/backends/rwkvcpp_ref -B compiled -DCMAKE_BUILD_TYPE=Release \
  -DRWKV_STANDALONE=ON -DRWKV_NATIVE=ON -DRWKV_LTO=OFF
"$cmake" --build compiled --config Release --parallel 2
mapfile -t libraries < <(find "$stage/compiled" -type f -name librwkv.so)
if [ "${#libraries[@]}" -ne 1 ]; then
    printf 'Expected one librwkv.so under %s\n' "$stage/compiled"
    exit 1
fi
ldd "${libraries[0]}" > "$evidence/native-linked-libraries.log"
cp -- "$stage/source/SOURCE-IDENTITY.json" "$evidence/runtime-source-identity.json"
"$stage/venv/bin/python" -u "$stage/native_plan_portability.py" --root "$stage/source" \
  --inputs "$stage/inputs" --library "${libraries[0]}" --evidence "$evidence" \
  --reference "$reference/protocol.json" --windows "$reference/results.json"
