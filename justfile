# Standalone `wchannel` tooling. Run `just --list` for the public surface.

set shell := ["bash", "-uc"]
set positional-arguments

_default:
    @just --list --unsorted

# Verify required tools and toolchains are installed on this node.
doctor:
    @command -v cargo >/dev/null || (echo "missing cargo" >&2; exit 1)
    @command -v rustc >/dev/null || (echo "missing rustc" >&2; exit 1)
    @rustc --version
    @cargo --version
    @command -v cargo-nextest >/dev/null 2>&1 || echo "note: cargo-nextest not installed (falling back to cargo test)"
    @command -v cargo-llvm-cov >/dev/null 2>&1 || echo "note: cargo-llvm-cov not installed"

# Run the crate test suite (`--locked` by default).
test *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    if command -v cargo-nextest >/dev/null 2>&1; then
        cargo nextest run --locked "$@"
        cargo test --locked --doc
    else
        cargo test --locked "$@"
    fi

# Run the PR validation gate (`all`), or one check (lint, deps, doc, test-release, coverage, package, publish-dry).
validate CHECK="all":
    #!/usr/bin/env bash
    set -euo pipefail
    case "{{CHECK}}" in
        all)
            just validate lint
            just validate deps
            just validate doc
            just test
            just validate test-release
            just validate coverage
            echo "wchannel: validated"
            ;;
        deps)
            # Standalone verification tool (U5/U8): zero etale deps; direct runtime deps are rand + rand_chacha only.
            allowed=$(printf '%s\n' wchannel rand rand_chacha | sort -u)
            tree=$(cargo tree --locked -e normal --depth 1 --prefix none 2>/dev/null)
            found=$(echo "${tree}" | awk 'NF {print $1}' | sed 's/^[^a-zA-Z0-9_-]*//' | sort -u)
            extra=$(comm -23 <(echo "${found}") <(echo "${allowed}"))
            if [[ -n "${extra}" ]]; then
                echo "unapproved direct runtime dependencies for wchannel (U5/U8):" >&2
                echo "${extra}" >&2
                exit 1
            fi
            dups=$(cargo tree --locked -e normal --duplicates)
            if [[ -n "${dups}" ]]; then
                echo "duplicate runtime dependency versions detected (U4):" >&2
                echo "${dups}" >&2
                exit 1
            fi
            echo "runtime dependency set matches U5/U8 tooling contract"
            ;;
        lint)
            cargo fmt --all -- --check
            cargo clippy --locked --all-targets -- -D warnings
            ;;
        doc)
            RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps
            ;;
        test-release)
            cargo test --locked --release
            ;;
        coverage)
            cargo llvm-cov clean --workspace
            cargo llvm-cov --locked --lib --tests --fail-under-lines 95
            ;;
        package)
            cargo package --locked
            ;;
        publish-dry)
            cargo publish --locked --dry-run
            ;;
        *)
            printf 'validate: unknown check "%s"\n' "{{CHECK}}" >&2
            printf 'valid checks: all lint deps doc test-release coverage package publish-dry\n' >&2
            exit 2
            ;;
    esac

# Run steady-state throughput benchmarks (run under target host benchmark lock and ETALE_CORE pin).
bench *ARGS:
    cargo bench --locked --bench throughput {{ARGS}}
