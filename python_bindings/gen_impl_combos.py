#!/usr/bin/env python3
# Generate the AnyImpl variant list + makeImpl + makeImplForLoad block
# (the (numSubspaces, dim) dispatch section) of mn_bindings.hpp from the
# dataset configs in OQG/example/dataset_config.py.
#
# Included combos (deduplicated):
#   1. flexible design : M = suggested_subspaces[ds], dim padded to multiple of M
#   2. fixed-bit ablation: for b in BIT_LIST, M = round(b * dim / 8), dim padded
#
# Usage:
#   python gen_impl_combos.py            # print generated code to stdout
#   python gen_impl_combos.py --apply    # rewrite the block inside mn_bindings.hpp
import os
import sys
import argparse

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OQG_EXAMPLE_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "example")
sys.path.insert(0, OQG_EXAMPLE_DIR)
from dataset_config import datasets, suggested_subspaces

BINDINGS_PATH = os.path.join(SCRIPT_DIR, "mn_bindings.hpp")

# fixed-bit ablation settings; keep consistent with
# example/fixed_bit_ablation/train_fixed_bit.py
INCLUDE_FIXED_BIT = False
BIT_LIST = [0.5, 1, 2, 3]

INCLUDE_SUGGESTED = True

# extra combos required by other experiments (e.g. large-subspace sensitivity on GIST)
EXTRA_COMBOS = [(128, 1024), (256, 1024), (512, 1024), (1024, 1024)]
EXTRA_COMBOS = [(48, 960)]  # gist default suggested combo (memory_breakdown uses it)

def padded_dim(dim: int, mod: int) -> int:
    return ((dim + mod - 1) // mod) * mod


def subspaces_for_bit(bit: float, dim: int) -> int:
    # 8 bits per PQ subspace; round half up (四舍五入), at least 1
    return max(1, int(bit * dim / 8.0 + 0.5))


def collect_combos(only_datasets=None) -> list[tuple[int, int]]:
    combos = set(EXTRA_COMBOS)
    for name, conf in datasets.items():
        if only_datasets is not None and name not in only_datasets:
            continue
        dim = conf["dim"]

        if INCLUDE_SUGGESTED:
            if name in suggested_subspaces:
                m = suggested_subspaces[name]
                combos.add((m, padded_dim(dim, m)))
            else:
                print(f"// [warn] {name}: not in suggested_subspaces, skipped", file=sys.stderr)

        if INCLUDE_FIXED_BIT:
            for bit in BIT_LIST:
                m = subspaces_for_bit(bit, dim)
                combos.add((m, padded_dim(dim, m)))

    return sorted(combos)  # sorted & deduplicated by (numSubspaces, dim)


def gen_code(combos: list[tuple[int, int]]) -> str:
    variant_items = ", ".join(f"Impl<{m},{d}>" for m, d in combos)

    # group dims by numSubspaces, keeping sorted order
    by_m: dict[int, list[int]] = {}
    for m, d in combos:
        by_m.setdefault(m, []).append(d)

    def switch_body(with_args: bool) -> str:
        args = ", M, efC" if with_args else ""
        lines = []
        for m in sorted(by_m):
            lines.append(f"            case {m}:")
            for d in by_m[m]:
                lines.append(
                    f"                if (dim == {d}) return AnyImpl{{std::in_place_type<Impl<{m},{d}>>{args}}};")
            lines.append("                break;")
        lines.append("            default:")
        lines.append("                break;")
        return "\n".join(lines)

    return f"""    using AnyImpl = std::variant<
        {variant_items}
    >;

    AnyImpl impl;

    static AnyImpl makeImpl(size_t dim, size_t numSubspaces, size_t M, size_t efC) {{
        switch (numSubspaces) {{
{switch_body(True)}
        }}
        printf("Input (numSubspaces, dim) is (%lu,%lu)\\n", numSubspaces, dim);
        throw std::invalid_argument("Unsupported (numSubspaces, dim) combination");
    }}
    static AnyImpl makeImplForLoad(size_t dim, size_t numSubspaces) {{
        switch (numSubspaces) {{
{switch_body(False)}
        }}
        printf("Input (numSubspaces, dim) is (%lu,%lu)\\n", numSubspaces, dim);
        throw std::invalid_argument("Unsupported (numSubspaces, dim) combination");
    }}"""


def apply_to_bindings(code: str):
    with open(BINDINGS_PATH, "r") as f:
        src = f.read()

    start_anchor = "    using AnyImpl = std::variant<"
    start = src.find(start_anchor)
    if start < 0:
        raise RuntimeError("start anchor 'using AnyImpl = std::variant<' not found")

    # end = closing "    }" right after the second (makeImplForLoad's) throw
    throw_anchor = 'throw std::invalid_argument("Unsupported (numSubspaces, dim) combination");'
    first = src.find(throw_anchor, start)
    second = src.find(throw_anchor, first + 1)
    if first < 0 or second < 0:
        raise RuntimeError("throw anchors not found (expect 2 occurrences)")
    end = src.find("\n    }", second)
    if end < 0:
        raise RuntimeError("closing brace of makeImplForLoad not found")
    end += len("\n    }")

    backup = BINDINGS_PATH + ".bak"
    with open(backup, "w") as f:
        f.write(src)

    with open(BINDINGS_PATH, "w") as f:
        f.write(src[:start] + code + src[end:])
    print(f"Applied {BINDINGS_PATH} (backup: {backup})", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description="Generate AnyImpl combos for mn_bindings.hpp")
    parser.add_argument("--apply", action="store_true",
                        help="rewrite the block in mn_bindings.hpp (default: print to stdout)")
    parser.add_argument("--ds", type=str, default=None,
                        help="comma-separated dataset names; default: all datasets in dataset_config")
    args = parser.parse_args()

    suggested_subspaces['gist'] = 768

    only = None
    if args.ds:
        only = set(args.ds.split(","))
        unknown = only - set(datasets.keys())
        if unknown:
            raise SystemExit(f"unknown datasets: {sorted(unknown)}")

    combos = collect_combos(only)
    print(f"// {len(combos)} unique (numSubspaces, dim) combos "
          f"from {len(only) if only else len(datasets)} datasets "
          f"(suggested={INCLUDE_SUGGESTED}, fixed_bit={BIT_LIST if INCLUDE_FIXED_BIT else None})",
          file=sys.stderr)

    code = gen_code(combos)
    if args.apply:
        apply_to_bindings(code)
    else:
        print(code)


if __name__ == "__main__":
    main()
