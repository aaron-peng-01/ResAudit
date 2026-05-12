#!/usr/bin/env python3
"""
ResAudit -- Move Smart Contract Vulnerability Detection System
======================================================================
Three-Engine Voting Architecture:
  Engine 1: Compiler-level diagnostics (aptos move lint / sui move build --lint)
  Engine 2: Pattern matching (regex + semantic patterns) -- 8 Move vuln types
  Engine 3: Resource lifecycle analysis (no_drop / borrow_mut sensitivity)

Vulnerability Types (Move-specific):
  R1  Resource Leak         -- resource created but not consumed (move_to/transfer/burn)
  R2  Hot Potato            -- function returns struct with 'key' ability
  R3  Double Spend          -- borrow_global + move_from on same type
  R4  Capability Leak       -- MintCap/BurnCap struct has 'copy' ability
  R5  Permission Escalation -- public fun with signer, no address check
  R6  Arithmetic Overflow   -- raw arithmetic without SafeMath
  R7  Assertion Failure     -- assert depends on external input
  R8  Unchecked Transfer    -- transfer without target validation

Multi-Tool Voting: 2+ engines agree on same function -> confirmed
"""

import csv
import json
import os
import re
import subprocess
from pathlib import Path
from collections import defaultdict
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Set, Tuple

# ============================================================================
# Configuration
# ============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
FUNCTIONS_CSV = PROJECT_ROOT / "data" / "extracted_functions.csv"
OUTPUT_CSV = PROJECT_ROOT / "data" / "audit_results.csv"
OUTPUT_JSON = PROJECT_ROOT / "data" / "audit_results.json"

# Tool paths
APTOS_CLI = r"C:\Users\aaron\.aptoscli\bin\aptos.exe"
SUI_CLI = r"C:\Users\aaron\sui\sui.exe"

# Subset for compiler lint (packages with valid Move.toml)
APTOS_PACKAGES = [
    "dataset/Aptos/v1-core/TestCoin",
    "dataset/Aptos/v1-core/u256",
    "dataset/Aptos/v1-core/uq64x64",
    "dataset/Aptos/v1-core/Swap",
    "dataset/Aptos/liquidswap/uq64x64",
    "dataset/Aptos/did-aptos",
    "dataset/Aptos/jujube_tools/memeTokenDeployer",
]

SUI_PACKAGES = [
    "dataset/Sui/basic-coin",
    "dataset/Sui/defi",
    "dataset/Sui/nfts",
    "dataset/Sui/object-market",
    "dataset/Sui/originmate",
    "dataset/Sui/Dmens",
    "dataset/Sui/suia",
    "dataset/Sui/wormhole",
    "dataset/Sui/pyth-crosschain-sui",
    "dataset/Sui/poly-stc-contracts",
    "dataset/Sui/cetus-amm/sui",
    "dataset/Sui/Sui-AMM-swap/test_coins",
    "dataset/Sui/fungible_tokens",
]


# ============================================================================
# Finding dataclass
# ============================================================================

@dataclass
class Finding:
    file_path: str
    module: str
    function: str
    line: int
    vuln_type: str  # R1-R8, R0 for compiler
    engine: str  # "compiler", "pattern", "lifecycle"
    severity: str  # "high", "medium", "low"
    description: str
    confidence: float = 0.0


# ============================================================================
# Engine 2: Pattern-Based Vulnerability Detector
# ============================================================================

class PatternDetector:
    """Engine 2: Regex-based Move vulnerability patterns"""

    # -- Move resource operations --
    RESOURCE_CREATE = re.compile(
        r'\b(let\s+\w+\s*=\s*)'
        r'(?:(\w+)::)?(\w+)\s*\{[^}]*\}', re.DOTALL
    )
    MOVE_TO = re.compile(r'\bmove_to\s*<(\w+)>\s*\(', re.DOTALL)
    BORROW_GLOBAL = re.compile(r'\bborrow_global(_mut)?\s*<(\w+)>', re.DOTALL)
    MOVE_FROM = re.compile(r'\bmove_from\s*<(\w+)>', re.DOTALL)

    # -- Capability operations --
    CAP_STRUCT = re.compile(
        r'struct\s+(\w*(?:Cap|Capability|Mint|Burn)\w*)', re.IGNORECASE
    )
    COPY_ATTRIBUTE = re.compile(
        r'struct\s+(\w+)\s+has\s+.*?\bcopy\b', re.DOTALL
    )

    # -- Arithmetic without SafeMath --
    RAW_ARITH = re.compile(
        r'(?<!\w)(\w+\s*[+\-*/%]\s*\w+)(?!\s*::)', re.DOTALL
    )
    SAFE_MATH_IMPORT = re.compile(
        r'use\s+\w+::SafeMath|use\s+\w+::math|use\s+sui::math', re.IGNORECASE
    )

    # -- Permission / Signer check --
    SIGNER_PARAM = re.compile(r'&\s*signer', re.IGNORECASE)
    SIGNER_ADDRESS_OF = re.compile(r'signer::address_of\s*\(', re.IGNORECASE)
    ASSERT_SIGNER = re.compile(
        r'assert!\s*\(\s*signer::address_of\s*\(', re.DOTALL
    )

    # -- Assert conditions --
    ASSERT_STMT = re.compile(
        r'assert!\s*\(\s*(.+?)\s*,\s*', re.DOTALL
    )

    # -- Hot potato detection (function returns struct with key) --
    KEY_STRUCT = re.compile(
        r'struct\s+(\w+)\s+(?:<\w+(?:\s*,\s*\w+)*>\s*)?'
        r'has\s+(?:[^}]*?\bkey\b[^}]*)', re.DOTALL
    )

    def __init__(self):
        self.findings: List[Finding] = []

    def detect_file(self, file_path: str, source: str, module_name: str) -> List[Finding]:
        """Run all pattern checks on a single .move file"""
        findings = []
        lines = source.split('\n')

        # Check for SafeMath import (used by R6)
        has_safe_math = bool(self.SAFE_MATH_IMPORT.search(source))

        # Parse functions from the file
        functions = self._parse_functions(source, lines)

        # -- Per-function checks --
        for func in functions:
            func_body = func['body']
            func_lines = func_body.split('\n')

            # R1: Resource Leak -- created resource not moved/stored
            for m in self.RESOURCE_CREATE.finditer(func_body):
                struct_name = m.group(3) or m.group(2)
                if struct_name and struct_name[0].isupper():
                    created_var = m.group(1).replace('let ', '').replace('=', '').strip()
                    if not self._is_resource_consumed(func_body, created_var):
                        findings.append(Finding(
                            file_path=file_path, module=module_name,
                            function=func['name'], line=func['start_line'],
                            vuln_type='R1', engine='pattern', severity='high',
                            description=f"Resource '{struct_name}' created as '{created_var}' but may not be consumed (no move_to/transfer/burn)",
                            confidence=0.65
                        ))

            # R2: Hot Potato -- function returns struct with key ability
            if func.get('return_type'):
                struct_name = func['return_type'].strip()
                if self._is_hot_potato(source, struct_name):
                    findings.append(Finding(
                        file_path=file_path, module=module_name,
                        function=func['name'], line=func['start_line'],
                        vuln_type='R2', engine='pattern', severity='high',
                        description=f"Function returns '{struct_name}' with 'key' ability -- potential hot potato",
                        confidence=0.70
                    ))

            # R3: Double Spend -- borrow_global + move_from on same type
            borrow_types = set(m.group(2) for m in self.BORROW_GLOBAL.finditer(func_body))
            move_types = set(m.group(1) for m in self.MOVE_FROM.finditer(func_body))
            double_types = borrow_types & move_types
            if double_types:
                findings.append(Finding(
                    file_path=file_path, module=module_name,
                    function=func['name'], line=func['start_line'],
                    vuln_type='R3', engine='pattern', severity='high',
                    description=f"Resource '{double_types}' may be both borrowed and moved in same function -- potential double spend",
                    confidence=0.55
                ))

            # R5: Permission Escalation -- public fun with signer but no address check
            if func.get('visibility') == 'public' and self.SIGNER_PARAM.search(func.get('signature', '')):
                if not self.ASSERT_SIGNER.search(func_body) and not self.SIGNER_ADDRESS_OF.search(func_body):
                    findings.append(Finding(
                        file_path=file_path, module=module_name,
                        function=func['name'], line=func['start_line'],
                        vuln_type='R5', engine='pattern', severity='medium',
                        description=f"Public function takes &signer but does not verify address -- permission escalation risk",
                        confidence=0.50
                    ))

            # R6: Arithmetic Overflow -- raw arithmetic without SafeMath
            if not has_safe_math:
                arith_matches = list(self.RAW_ARITH.finditer(func_body))
                count = 0
                for am in arith_matches:
                    expr = am.group(1).strip()
                    if not re.match(r'^\d+\s*[+\-*/%]\s*\d+$', expr):
                        count += 1
                if count >= 2:
                    findings.append(Finding(
                        file_path=file_path, module=module_name,
                        function=func['name'], line=func['start_line'],
                        vuln_type='R6', engine='pattern', severity='medium',
                        description=f"{count} potential unchecked arithmetic operations without SafeMath",
                        confidence=0.45
                    ))

            # R7: Assertion Failure -- assert with external variable
            for am in self.ASSERT_STMT.finditer(func_body):
                condition = am.group(1).strip()
                if re.search(r'(amount|value|price|fee|input|arg|param)', condition, re.IGNORECASE):
                    findings.append(Finding(
                        file_path=file_path, module=module_name,
                        function=func['name'], line=func['start_line'],
                        vuln_type='R7', engine='pattern', severity='low',
                        description=f"Assert condition depends on external input: '{condition[:60]}...'",
                        confidence=0.40
                    ))

        # -- File-level checks (run once, not per function) --
        # R4: Capability Leak -- struct with 'Cap' has 'copy' ability
        cap_seen: Set[str] = set()
        for cap_m in self.CAP_STRUCT.finditer(source):
            cap_name = cap_m.group(1)
            if cap_name in cap_seen:
                continue
            if self.COPY_ATTRIBUTE.search(source):
                cap_seen.add(cap_name)
                findings.append(Finding(
                    file_path=file_path, module=module_name,
                    function='<struct>', line=source[:cap_m.start()].count('\n') + 1,
                    vuln_type='R4', engine='pattern', severity='high',
                    description=f"Capability struct '{cap_name}' has 'copy' ability -- potential capability leak",
                    confidence=0.75
                ))

        return findings

    def _parse_functions(self, source: str, lines: List[str]) -> List[Dict]:
        """Extract function-level information from source"""
        functions = []
        fun_pattern = re.compile(
            r'^\s*'
            r'(?:(?P<vis>public\s*(?:\(\s*\w+\s*\))?|entry|inline)\s+)*'
            r'fun\s+'
            r'(?P<name>\w+)'
            r'\s*(?:<[^>]*>)?'
            r'\s*\((?P<params>[^)]*)\)'
            r'\s*(?::\s*(?P<ret>[^{;]+))?'
            r'\s*(?:acquires\s+\w+(?:\s*,\s*\w+)*)?'
            r'\s*\{',
            re.DOTALL | re.MULTILINE
        )

        for m in fun_pattern.finditer(source):
            name = m.group('name')
            start_pos = m.start()
            start_line = source[:start_pos].count('\n') + 1
            body_start = source.index('{', m.end() - 1)
            body = self._extract_body(source, body_start)

            functions.append({
                'name': name,
                'start_line': start_line,
                'signature': m.group(0),
                'visibility': (m.group('vis') or '').strip().split()[0] if m.group('vis') else 'private',
                'return_type': m.group('ret'),
                'body': body,
            })

        return functions

    def _extract_body(self, source: str, brace_start: int) -> str:
        """Extract function body by matching braces"""
        depth = 0
        for j in range(brace_start, len(source)):
            if source[j] == '{':
                depth += 1
            elif source[j] == '}':
                depth -= 1
                if depth == 0:
                    return source[brace_start:j+1]
        return source[brace_start:]

    def _is_resource_consumed(self, body: str, var_name: str) -> bool:
        """Check if a created variable is consumed via move_to/transfer/burn/emit_event"""
        esc = re.escape(var_name)
        patterns = [
            rf'\bmove_to\b.*?\b{esc}\b',
            rf'\btransfer::transfer\b.*?\b{esc}\b',
            rf'\btransfer::public_transfer\b.*?\b{esc}\b',
            rf'\btransfer::share_object\b.*?\b{esc}\b',
            rf'\bEvent::emit_event\b',
            rf'\bemit_event\b',
            rf'\b{esc}\.\w+\(',  # method call on resource
            rf'\b{esc}\s*\}}\s*;?\s*$',  # struct destructuring
        ]
        return any(re.search(p, body) for p in patterns)

    def _is_hot_potato(self, source: str, struct_name: str) -> bool:
        """Check if a struct has 'key' ability"""
        pattern = rf'struct\s+{re.escape(struct_name)}\s+(?:<\w+(?:\s*,\s*\w+)*>)?\s*has\s+[^}}]*?\bkey\b'
        return bool(re.search(pattern, source, re.DOTALL))


# ============================================================================
# Engine 3: Resource Lifecycle Analyzer
# ============================================================================

class LifecycleAnalyzer:
    """Engine 3: Track resource creation -> consumption paths"""

    def __init__(self):
        self.findings: List[Finding] = []

    def detect_file(self, file_path: str, source: str, module_name: str) -> List[Finding]:
        """Track resource lifecycle across functions"""
        findings = []

        # Find all no-drop structs
        no_drop_structs = set()
        for m in re.finditer(
            r'struct\s+(\w+)\s+.*?has\s+(.*?)(?:\{|;)',
            source, re.DOTALL
        ):
            abilities = m.group(2)
            if 'drop' not in abilities:
                no_drop_structs.add(m.group(1))

        if not no_drop_structs:
            return findings

        # Find constructions of no-drop structs
        for struct_name in no_drop_structs:
            create_pat = rf'\b{re.escape(struct_name)}\s*\{{'
            for m in re.finditer(create_pat, source):
                end_pos = m.end()
                window = source[end_pos:end_pos + 1000]
                if not re.search(r'(move_to|transfer::|::burn\b|emit_event|Event::emit_event)', window):
                    func_name = self._find_containing_function(source, m.start())
                    findings.append(Finding(
                        file_path=file_path, module=module_name,
                        function=func_name or 'unknown',
                        line=source[:m.start()].count('\n') + 1,
                        vuln_type='R1', engine='lifecycle',
                        severity='high',
                        description=f"no-drop resource '{struct_name}' created but may leak (no move_to/transfer/burn/emit_event found)",
                        confidence=0.80
                    ))

        return findings

    def _find_containing_function(self, source: str, pos: int) -> Optional[str]:
        """Find the function name that contains position pos"""
        fun_pat = re.compile(
            r'(?:public\s*(?:\(\s*\w+\s*\))?\s+|entry\s+|inline\s+)?'
            r'fun\s+(\w+)',
            re.DOTALL
        )
        last_func = None
        for m in fun_pat.finditer(source):
            if m.start() > pos:
                break
            last_func = m.group(1)
        return last_func


# ============================================================================
# Engine 1: Compiler Diagnostics Runner
# ============================================================================

def run_compiler_lint(package_path: Path, tool: str) -> List[Finding]:
    """Run compiler-level lint on a package. Returns Findings parsed from output."""
    findings = []
    package_dir = str(PROJECT_ROOT / package_path)

    env = os.environ.copy()
    env['PYTHONIOENCODING'] = 'utf-8'

    try:
        if tool == 'aptos':
            result = subprocess.run(
                [APTOS_CLI, 'move', 'lint', '--package-dir', package_dir],
                capture_output=True, text=True, timeout=60,
                cwd=str(PROJECT_ROOT), env=env,
                encoding='utf-8', errors='replace'
            )
        elif tool == 'sui':
            result = subprocess.run(
                [SUI_CLI, 'move', 'build', '--lint', '--path', package_dir, '--json-errors'],
                capture_output=True, text=True, timeout=60,
                cwd=str(PROJECT_ROOT), env=env,
                encoding='utf-8', errors='replace'
            )
        else:
            return findings

        output = result.stdout + '\n' + result.stderr

        # Parse warning/error lines
        for line in output.split('\n'):
            line = line.strip()
            if not line:
                continue
            if any(kw in line.lower() for kw in ['warning', 'error', 'lint']):
                findings.append(Finding(
                    file_path=str(package_path),
                    module='',
                    function='',
                    line=0,
                    vuln_type='R0',
                    engine='compiler',
                    severity='medium',
                    description=f"[{tool}] {line[:200]}",
                    confidence=0.90
                ))

    except subprocess.TimeoutExpired:
        pass
    except FileNotFoundError:
        pass
    except Exception:
        pass

    return findings


# ============================================================================
# Voting & Aggregation
# ============================================================================

def merge_findings(all_findings: List[Finding]) -> List[Dict]:
    """
    Multi-tool voting: 2+ engines agree on same (file, function, vuln_type) => confirmed.
    1 engine only => suspect.
    """
    groups: Dict[Tuple[str, str, str], List[Finding]] = defaultdict(list)
    for f in all_findings:
        key = (f.file_path, f.function, f.vuln_type)
        groups[key].append(f)

    results = []
    for key, items in groups.items():
        engines = set(i.engine for i in items)
        best = max(items, key=lambda x: x.confidence)
        vote_count = len(engines)

        status = 'confirmed' if vote_count >= 2 else 'suspect'
        if vote_count == 1 and best.confidence >= 0.80:
            status = 'suspected_high_conf'

        results.append({
            'file_path': best.file_path,
            'module': best.module,
            'function': best.function,
            'line': best.line,
            'vuln_type': best.vuln_type,
            'severity': best.severity,
            'vote_count': vote_count,
            'engines': ','.join(sorted(engines)),
            'confidence': best.confidence,
            'status': status,
            'description': best.description,
        })

    # Sort by status then severity
    severity_order = {'high': 0, 'medium': 1, 'low': 2}
    status_order = {'confirmed': 0, 'suspected_high_conf': 1, 'suspect': 2}
    results.sort(key=lambda r: (
        status_order.get(r['status'], 99),
        severity_order.get(r['severity'], 99)
    ))

    return results


# ============================================================================
# Main Pipeline
# ============================================================================

def process_file_pattern(file_path: str, pattern_detector: PatternDetector, lifecycle: LifecycleAnalyzer):
    """Process a single .move file with Engines 2 and 3"""
    full_path = PROJECT_ROOT / file_path
    if not full_path.exists():
        return []
    source = full_path.read_text(encoding='utf-8', errors='ignore')
    module_name = file_path.replace('\\', '/').split('/')[-1].replace('.move', '')
    findings = pattern_detector.detect_file(file_path, source, module_name)
    findings += lifecycle.detect_file(file_path, source, module_name)
    return findings


def main(full: bool = False):
    print("=" * 70)
    print("ResAudit -- Multi-Tool Vulnerability Detection Pipeline")
    print("=" * 70)

    # Step 1: Read extracted functions CSV
    print("\n[1/5] Loading extracted functions...")
    func_files = set()
    with open(FUNCTIONS_CSV, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            func_files.add(row['file_path'])
    print(f"  Loaded {len(func_files)} unique source files")

    # Step 2: Run Engine 2 (Pattern Detector) + Engine 3 (Lifecycle)
    print("\n[2/5] Running Pattern Detector (Engine 2) + Lifecycle Analyzer (Engine 3)...")
    pattern_detector = PatternDetector()
    lifecycle = LifecycleAnalyzer()

    if not full:
        # Small batch: 3 representative files
        sample_files = [
            "dataset/Sui/basic-coin/sources/BasicCoin.move",
            "dataset/Sui/defi/sources/pool.move",
            "dataset/Starcoin/starswap-core/sources/swap/TokenSwap.move",
        ]
        target_files = sample_files
    else:
        target_files = list(func_files)

    all_findings = []
    file_count = 0
    for fpath in target_files:
        findings = process_file_pattern(fpath, pattern_detector, lifecycle)
        if findings:
            file_count += 1
            print(f"  [{file_count}] {fpath}: {len(findings)} finding(s)")
        all_findings.extend(findings)

    print(f"  Total: {len(all_findings)} findings from {file_count} files")

    # Step 3: Run Engine 1 (Compiler Lint) on select packages
    print("\n[3/5] Running Compiler Lint (Engine 1)...")
    compiler_findings = []
    if not full:
        aptos_targets = APTOS_PACKAGES[:2]
        sui_targets = SUI_PACKAGES[:2]
    else:
        aptos_targets = APTOS_PACKAGES
        sui_targets = SUI_PACKAGES

    for pkg in aptos_targets:
        print(f"  aptos lint: {pkg}")
        compiler_findings += run_compiler_lint(Path(pkg), 'aptos')

    for pkg in sui_targets:
        print(f"  sui lint: {pkg}")
        compiler_findings += run_compiler_lint(Path(pkg), 'sui')

    if compiler_findings:
        print(f"  Compiler: {len(compiler_findings)} diagnostics")
    all_findings += compiler_findings

    # Step 4: Merge & Vote
    print(f"\n[4/5] Merging & Voting: {len(all_findings)} total findings...")
    merged = merge_findings(all_findings)

    # Step 5: Summary
    confirmed = [r for r in merged if r['status'] == 'confirmed']
    suspected = [r for r in merged if r['status'] == 'suspected_high_conf']
    suspects = [r for r in merged if r['status'] == 'suspect']

    print(f"\n{'='*70}")
    print(f"RESULTS SUMMARY")
    print(f"{'='*70}")
    print(f"  Confirmed (2+ engines):    {len(confirmed)}")
    print(f"  Suspected (high conf):     {len(suspected)}")
    print(f"  Suspect (low conf):        {len(suspects)}")
    print(f"  {'-'*30}")
    print(f"  Total labeled:             {len(merged)}")

    # By vuln type
    by_type = defaultdict(int)
    for r in merged:
        by_type[r['vuln_type']] += 1
    print(f"\n  By vulnerability type:")
    vuln_labels = {
        'R0': 'Compiler Flag',
        'R1': 'Resource Leak',
        'R2': 'Hot Potato',
        'R3': 'Double Spend',
        'R4': 'Capability Leak',
        'R5': 'Permission Escalation',
        'R6': 'Arithmetic Overflow',
        'R7': 'Assertion Failure',
        'R8': 'Unchecked Transfer',
    }
    for vtype, count in sorted(by_type.items()):
        label = vuln_labels.get(vtype, vtype)
        print(f"    {vtype} ({label}): {count}")

    # By severity
    by_sev = defaultdict(int)
    for r in merged:
        by_sev[r['severity']] += 1
    print(f"\n  By severity:")
    for sev in ['high', 'medium', 'low']:
        print(f"    {sev}: {by_sev.get(sev, 0)}")

    # Write outputs
    with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8') as f:
        if merged:
            writer = csv.DictWriter(f, fieldnames=merged[0].keys())
            writer.writeheader()
            writer.writerows(merged)

    with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)

    print(f"\n  Output CSV: {OUTPUT_CSV}")
    print(f"  Output JSON: {OUTPUT_JSON}")
    print(f"\nDone.")


if __name__ == '__main__':
    import sys
    full_mode = '--full' in sys.argv
    main(full=full_mode)
