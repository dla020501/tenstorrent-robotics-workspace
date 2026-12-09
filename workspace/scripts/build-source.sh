#!/usr/bin/env bash
# Run inside tt-minseok. Builds stay in the bind-mounted checkout.
set -eo pipefail
source /etc/tt-env.sh
tt-env tools
export UV_INDEX_STRATEGY=unsafe-best-match
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-16}"
prepare_toolchain() {
    mkdir -p "$TTMLIR_TOOLCHAIN_DIR"
    # The image keeps prebuilt LLVM immutable; grant ownership only for a source build.
    if [[ ! -w "$TTMLIR_TOOLCHAIN_DIR/venv" ]]; then
        sudo chown -R "$(id -u):$(id -g)" "$TTMLIR_TOOLCHAIN_DIR"
    fi
}
case "${1:-}" in
    metal)
        cd /workspace/repos/tt-metal
        git submodule update --init --recursive --depth 1 --jobs 4
        # Install only this checkout's SFPI into the container, never the host.
        sudo bash install_dependencies.sh --sfpi
        ./build_metal.sh
        ./create_venv.sh --python-version 3.12
        ;;
    mlir)
        prepare_toolchain
        cd /workspace/repos/tt-mlir
        # Refresh the environment when the checkout pins a newer LLVM revision.
        cmake -G Ninja -B env/build env \
            -DCMAKE_C_COMPILER=clang-20 -DCMAKE_CXX_COMPILER=clang++-20
        cmake --build env/build
        source env/activate
        cmake -G Ninja -B build \
            -DCMAKE_C_COMPILER=clang-20 -DCMAKE_CXX_COMPILER=clang++-20 \
            -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
        cmake --build build
        ;;
    xla)
        prepare_toolchain
        cd /workspace/repos/tt-xla
        git submodule update --init --recursive --depth 1 --jobs 4
        source venv/activate
        cmake -G Ninja -B build \
            -DCMAKE_C_COMPILER=clang-20 -DCMAKE_CXX_COMPILER=clang++-20 \
            -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
        cmake --build build
        ;;
    onnx)
        prepare_toolchain
        cd /workspace/repos/tt-forge-onnx
        git submodule update --init --recursive --depth 1 --jobs 4
        source env/activate
        cmake -G Ninja -B env/build env \
            -DCMAKE_C_COMPILER=clang-17 -DCMAKE_CXX_COMPILER=clang++-17
        cmake --build env/build
        source env/activate
        cmake -G Ninja -B build \
            -DCMAKE_C_COMPILER=clang-17 -DCMAKE_CXX_COMPILER=clang++-17 \
            -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
        cmake --build build
        ;;
    sfpi)
        cd /workspace/repos/sfpi
        git submodule update --init --recursive --depth 1 --jobs 3
        scripts/build.sh --full --small --checking=release
        ;;
    toplike)
        cd /workspace/repos/tt-toplike
        cargo build --release --locked --bin tt-toplike --bin tt-toplike-tui
        ;;
    exalens)
        cd /workspace/repos/tt-exalens
        git submodule update --init --recursive --depth 1 --jobs 3
        uv pip install --python /opt/venvs/exalens/bin/python -e .
        ;;
    *) echo 'Usage: bash /workspace/scripts/build-source.sh {metal|mlir|xla|onnx|sfpi|toplike|exalens}' >&2; exit 2 ;;
esac
