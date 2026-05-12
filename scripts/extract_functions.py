#!/usr/bin/env python3
"""
ResAudit Phase 1: Extract function-level boundaries from all .move source files.
v1.1 — supports both `module Addr::Name` and `module Name` syntax.
Also adds full-run mode to process all 1057 files.
"""

import os, re, csv
from pathlib import Path

# === Config ===
DATASET_DIR = Path("d:/Users/aaron/Downloads/test/dataset")
OUTPUT_CSV  = Path("d:/Users/aaron/Downloads/test/data/extracted_functions.csv")
SKIP_DIRS   = {"build", ".git", "dependencies", "source_maps", "node_modules", "__pycache__"}

# === Regex ===
FUN_LINE = re.compile(
    r'^\s*'
    r'(?:(?P<vis>public\s*(?:\(\s*\w+\s*\))?|entry|inline)\s+)*'
    r'fun\s+'
    r'(?P<name>\w+)'
    r'\s*(?:<[^>]*>)?'
    r'\s*\(.*?\)'
    r'\s*(?::\s*\w+)?'
    r'(?:\s+acquires\s+\w+(?:\s*,\s*\w+)*)?'
    r'\s*\{?'
)

MODULE_RE   = re.compile(r'module\s+(?:(\w+)::)?(\w+)')
SPEC_START  = re.compile(r'^\s*spec\s+')
STRUCT_LIKE = re.compile(r'^\s*(?:struct|const|enum)\s+')

# === Helpers ===
def module_name(lines):
    for line in lines[:30]:
        m = MODULE_RE.search(line)
        if m:
            addr = m.group(1) or "0x0"
            return f"{addr}::{m.group(2)}"
    return "UNKNOWN::unknown"

def delta(line):
    return line.count('{') - line.count('}')

def extract_functions(filepath: Path):
    with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
        lines = f.readlines()

    mod = module_name(lines)
    funcs = []
    skip, sd = False, 0  # skip-block state
    i = 0

    while i < len(lines):
        line = lines[i].rstrip('\n\r')

        # Inside a skip block (spec / struct / const)?
        if skip:
            sd += delta(line)
            if sd <= 0:
                skip, sd = False, 0
            i += 1; continue

        if SPEC_START.match(line):
            sd = delta(line); skip = (sd > 0)
            i += 1; continue

        if STRUCT_LIKE.match(line):
            sd = delta(line); skip = (sd > 0)
            i += 1; continue

        m = FUN_LINE.match(line)
        if not m:
            i += 1; continue

        name = m.group('name')
        vis  = (m.group('vis') or '').strip()
        entry = 'entry' in vis

        if vis.startswith('public'):
            vis = 'public'
        elif vis == 'entry':
            vis = 'entry'
        elif vis == 'inline':
            vis = 'inline'
        else:
            vis = 'private'

        start = i + 1        # 1-based
        bpos = line.find('{')
        fd = delta(line[bpos:]) if bpos >= 0 else 0

        if fd == 0:
            j = i + 1
            while j < len(lines) and fd == 0:
                bp = lines[j].find('{')
                if bp >= 0:
                    fd = delta(lines[j][bp:])
                j += 1
            if fd == 0:       # no brace — single-line / forward-decl
                funcs.append(dict(file_path=str(filepath.relative_to(DATASET_DIR.parent)),
                                  module=mod, function=name,
                                  start_line=start, end_line=start,
                                  visibility=vis, is_entry=entry))
                i += 1; continue

        j = i + 1
        while j < len(lines) and fd > 0:
            fd += delta(lines[j])
            j += 1
        end = j

        funcs.append(dict(file_path=str(filepath.relative_to(DATASET_DIR.parent)),
                          module=mod, function=name,
                          start_line=start, end_line=end,
                          visibility=vis, is_entry=entry))
        i = j

    return funcs

# === Main ===
def main(full=False):
    move_files = []
    for root, dirs, files in os.walk(DATASET_DIR):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in files:
            if f.endswith('.move'):
                move_files.append(Path(root) / f)
    print(f"Found {len(move_files)} .move source files (excluding build/)")

    if not full:
        # -- Small batch --
        test_files = [
            DATASET_DIR / "Sui/basic-coin/sources/BasicCoin.move",
            DATASET_DIR / "Starcoin/starswap-core/sources/swap/TokenSwap.move",
            DATASET_DIR / "Sui/wormhole/sources/publish_message.move",
        ]
        print(f"\n=== SMALL BATCH ({len(test_files)} files) ===\n")
    else:
        test_files = move_files
        print(f"\n=== FULL RUN ({len(move_files)} files) ===\n")

    all_funcs = []
    for fp in test_files:
        if not fp.exists():
            continue
        fns = extract_functions(fp)
        all_funcs.extend(fns)
        if not full:
            print(f"[{fp.relative_to(DATASET_DIR.parent)}] → {len(fns)} funcs")
            for fn in fns:
                tag = "entry" if fn['is_entry'] else fn['visibility']
                print(f"  {tag:10s} fun {fn['function']} (L{fn['start_line']}-{fn['end_line']})")

    print(f"\nTotal: {len(all_funcs)} functions from {len(test_files)} files")

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['file_path','module','function','start_line','end_line','visibility','is_entry'])
        w.writeheader()
        w.writerows(all_funcs)
    print(f"Saved → {OUTPUT_CSV}")

if __name__ == '__main__':
    import sys
    main(full='--full' in sys.argv)
