#!/usr/bin/env python3
"""
ResAudit S-CPG Dataset Builder
================================
Constructs Semantic-enhanced Code Property Graphs (S-CPG) for Move functions
and exports them as a PyTorch Geometric dataset.

Graph Composition:
  - Nodes: Move AST operations (8 categories via keyword vectorization)
  - Edges:
    1. AST edges: sequential/call relations between operations
    2. CFG edges: if/while/loop control flow connections
    3. DFG edges: variable define-use chains
    4. Resource Lifecycle Edge (RLE): resource creation -> consumption
    5. Capability Authorization Edge (CAE): capability struct -> auth point
    6. Borrow-Mut Sensitivity Edge (BSE): borrow_global_mut -> move_from

Node Features (8-dim):
  [move_to, move_from, borrow_global, borrow_global_mut, transfer, 
   struct_construct, capability_op, other_op]

Labels (binary multi-label, 8 types):
  R1:Resource Leak, R2:Hot Potato, R3:Double Spend, R4:Capability Leak,
  R5:Permission Escalation, R6:Arithmetic Overflow, R7:Assertion Failure, R8:Unchecked Transfer

Output: data/resaudit_dataset.pt (PyG InMemoryDataset compatible)
"""

import csv
import os
import re
import json
import torch
import numpy as np
from pathlib import Path
from collections import defaultdict
from typing import List, Dict, Tuple, Set, Optional
from dataclasses import dataclass
from torch_geometric.data import Data, InMemoryDataset
from tqdm import tqdm

# ============================================================================
# Configuration
# ============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
FUNCTIONS_CSV = PROJECT_ROOT / "data" / "extracted_functions.csv"
AUDIT_CSV = PROJECT_ROOT / "data" / "audit_results.csv"
OUTPUT_PT = PROJECT_ROOT / "data" / "resaudit_dataset.pt"
OUTPUT_STATS = PROJECT_ROOT / "data" / "dataset_stats.json"

# 4 vulnerability labels in order (R2/R3/R4/R8 removed: zero/near-zero positive samples)
VULN_TYPES = ['R1', 'R5', 'R6', 'R7']

# Node operation categories for feature vectorization
NODE_CATEGORIES = [
    'move_to',          # 0: resource storage
    'move_from',        # 1: resource removal
    'borrow_global',    # 2: immutable borrow
    'borrow_mut',        # 3: mutable borrow (sensitive)
    'transfer',         # 4: token/resource transfer
    'struct_create',    # 5: struct/resource construction
    'capability_op',    # 6: capability-related operations
    'other_op',         # 7: all other operations
]


# ============================================================================
# Move Code Pattern Matchers for Node Extraction
# ============================================================================

class MoveNodeExtractor:
    """Extract operation-level nodes from Move function bodies"""

    # Patterns for recognized operations (ordered by specificity)
    NODE_PATTERNS = [
        # Capability patterns (must be first for specificity)
        (re.compile(r'\b(Mint|Burn)Capability\s*\{', re.IGNORECASE), 'capability_op'),
        (re.compile(r'Token::(register|mint|burn)_\w+\s*<', re.IGNORECASE), 'capability_op'),

        # Resource lifecycle patterns
        (re.compile(r'\bmove_to\s*<\s*\w+', re.IGNORECASE), 'move_to'),
        (re.compile(r'\bmove_from\s*<\s*\w+', re.IGNORECASE), 'move_from'),
        (re.compile(r'\bborrow_global_mut\s*<\s*\w+', re.IGNORECASE), 'borrow_mut'),
        (re.compile(r'\bborrow_global\s*<\s*\w+', re.IGNORECASE), 'borrow_global'),
        (re.compile(r'\bexists\s*<\s*\w+', re.IGNORECASE), 'borrow_global'),  # exists is similar to borrow

        # Transfer patterns
        (re.compile(r'(?:sui::)?transfer::(?:public_transfer|transfer|share_object)\s*\(', re.IGNORECASE), 'transfer'),
        (re.compile(r'Transfer::transfer\s*\(', re.IGNORECASE), 'transfer'),

        # Struct construction patterns
        (re.compile(r'(?:let\s+\w+\s*=\s*)?\w+(?:<[^>]+>)?\s*\{\s*[^}]*\}', re.DOTALL), 'struct_create'),
    ]

    # Pattern to match all statement-level operations
    STATEMENT_PAT = re.compile(r'([^;{}]+)(?:;|\{|$)')

    def extract_nodes(self, func_body: str) -> List[Tuple[str, int]]:
        """
        Extract nodes from function body.
        Returns list of (category, position_in_body)
        """
        nodes = []
        used_positions: Set[int] = set()

        # First pass: match specific patterns
        for pattern, category in self.NODE_PATTERNS:
            for match in pattern.finditer(func_body):
                pos = match.start()
                if pos not in used_positions:
                    nodes.append((category, pos))
                    if category != 'struct_create':  # struct_create can overlap with others
                        used_positions.add(pos)

        # Second pass: add 'other_op' nodes for remaining statements
        # Split into statements
        statements = re.split(r';\s*\n*', func_body)
        current_pos = 0
        for stmt in statements:
            stmt = stmt.strip()
            if not stmt or stmt in ['{', '}']:
                current_pos += len(stmt) + 1
                continue

            # Check if this position is already covered
            covered = any(abs(npos - current_pos) < 5 for _, npos in nodes)
            if not covered and len(stmt) > 3:
                nodes.append(('other_op', current_pos))

            current_pos += len(stmt) + 1

        # Sort by position
        nodes.sort(key=lambda x: x[1])

        # Limit to max nodes per function
        max_nodes = 256
        if len(nodes) > max_nodes:
            # Keep first and last plus evenly sample middle
            keep = set([0, len(nodes) - 1])
            step = max(1, len(nodes) // (max_nodes - 2))
            for i in range(0, len(nodes), step):
                keep.add(i)
            nodes = [n for i, n in enumerate(nodes) if i in keep]

        return nodes


# ============================================================================
# S-CPG Edge Builders
# ============================================================================

class SCPGBuilder:
    """Build S-CPG graph edges for a Move function"""

    def __init__(self, func_body: str):
        self.func_body = func_body
        self.extractor = MoveNodeExtractor()
        self.nodes = self.extractor.extract_nodes(func_body)
        self.node_categories = [cat for cat, _ in self.nodes]
        self.n = len(self.nodes)

    def build_ast_edges(self) -> List[Tuple[int, int]]:
        """AST edges: sequential connections between operations"""
        edges = []
        for i in range(self.n - 1):
            edges.append((i, i + 1))
            edges.append((i + 1, i))  # bidirectional
        return edges

    def build_cfg_edges(self) -> List[Tuple[int, int]]:
        """CFG edges: connect if/while/loop branches"""
        edges = []

        # Find control flow keywords and connect nearby nodes
        control_keywords = re.compile(r'\b(if|while|loop|else|let)\b', re.IGNORECASE)
        branch_starts = []

        for match in control_keywords.finditer(self.func_body):
            pos = match.start()
            # Find nearest node to this keyword
            nearest_node = None
            min_dist = float('inf')
            for i, (_, npos) in enumerate(self.nodes):
                dist = abs(npos - pos)
                if dist < min_dist:
                    min_dist = dist
                    nearest_node = i
            if nearest_node is not None and min_dist < 200:
                branch_starts.append(nearest_node)

        # Connect branch points to nodes after them
        for b in branch_starts:
            for j in range(b + 1, min(b + 5, self.n)):
                edges.append((b, j))

        return edges

    def build_df_edges(self) -> List[Tuple[int, int]]:
        """DFG edges: connect same variable uses"""
        edges = []

        # Extract variable names and their positions
        var_pattern = re.compile(r'\b(let\s+)?(\w+)\b')
        var_positions: Dict[str, List[int]] = defaultdict(list)

        for i, (_, pos) in enumerate(self.nodes):
            # Look at the code around this node
            window_start = max(0, pos - 50)
            window_end = min(len(self.func_body), pos + 100)
            window = self.func_body[window_start:window_end]

            for vm in var_pattern.finditer(window):
                var_name = vm.group(2)
                if var_name not in ('let', 'if', 'else', 'while', 'loop', 'fun', 'public',
                                     'struct', 'use', 'const', 'return', 'true', 'false',
                                     'assert', 'acquires', 'move_to', 'move_from',
                                     'borrow_global', 'borrow_global_mut', 'transfer',
                                     'address', 'signer', 'module', 'as', 'u8', 'u64',
                                     'u128', 'u256', 'bool', 'vector', 'has', 'key',
                                     'store', 'copy', 'drop', 'friend', 'inline', 'entry',
                                     'spec', 'schema', 'include', 'let', 'aborts_if',
                                     'ensures', 'pragma', 'phantom', 'mut'):
                    var_positions[var_name].append((i, pos))

        # Connect nodes that reference the same variable
        for var_name, positions in var_positions.items():
            for a, _ in positions:
                for b, _ in positions:
                    if a != b:
                        edges.append((a, b))

        return edges

    def build_resource_lifecycle_edges(self) -> List[Tuple[int, int]]:
        """RLE: Connect resource creation to consumption operations"""
        edges = []

        create_nodes = [i for i, cat in enumerate(self.node_categories) if cat == 'struct_create']
        consume_nodes = [i for i, cat in enumerate(self.node_categories)
                         if cat in ('move_to', 'transfer')]

        for ci in create_nodes:
            for di in consume_nodes:
                if ci < di:
                    edges.append((ci, di))

        return edges

    def build_capability_edges(self) -> List[Tuple[int, int]]:
        """CAE: Connect capability operations to signer/auth points"""
        edges = []

        cap_nodes = [i for i, cat in enumerate(self.node_categories) if cat == 'capability_op']

        # Signer operations as auth points
        signer_pattern = re.compile(r'signer::address_of\s*\(', re.IGNORECASE)
        auth_nodes = []
        for i, (_, pos) in enumerate(self.nodes):
            window = self.func_body[max(0, pos - 30):pos + 30]
            if signer_pattern.search(window):
                auth_nodes.append(i)

        for ci in cap_nodes:
            for ai in auth_nodes:
                edges.append((ci, ai))

        return edges

    def build_borrow_mut_edges(self) -> List[Tuple[int, int]]:
        """BSE: Connect borrow_global_mut to subsequent move_from (dangerous pattern)"""
        edges = []

        borrow_mut_nodes = [i for i, cat in enumerate(self.node_categories) if cat == 'borrow_mut']
        move_from_nodes = [i for i, cat in enumerate(self.node_categories) if cat == 'move_from']

        for bi in borrow_mut_nodes:
            for mi in move_from_nodes:
                if bi < mi:
                    edges.append((bi, mi))

        return edges

    def build_full_graph(self) -> Dict:
        """Build complete S-CPG with all edge types, separated into causal/spurious."""
        ast_edges = self.build_ast_edges()
        cfg_edges = self.build_cfg_edges()
        df_edges = self.build_df_edges()
        rle_edges = self.build_resource_lifecycle_edges()
        cae_edges = self.build_capability_edges()
        bse_edges = self.build_borrow_mut_edges()

        # Helper: list of (src, dst) tuples → [2, E] tensor
        def edges_to_tensor(es):
            if not es:
                return torch.zeros((2, 0), dtype=torch.long)
            return torch.tensor([[s, d] for s, d in es], dtype=torch.long).t().contiguous()

        # Separate causal (RLE/CAE/BSE) and spurious (AST/CFG/DFG) edge sets
        causal_edges   = set(rle_edges) | set(cae_edges) | set(bse_edges)
        spurious_edges = set(ast_edges) | set(cfg_edges) | set(df_edges)
        all_edges      = causal_edges | spurious_edges

        return {
            'num_nodes':           self.n,
            'edge_index':          edges_to_tensor(all_edges),
            'edge_index_causal':   edges_to_tensor(causal_edges),
            'edge_index_spurious': edges_to_tensor(spurious_edges),
            'node_categories':     self.node_categories,
            'num_rle':  len(rle_edges),
            'num_cae':  len(cae_edges),
            'num_bse':  len(bse_edges),
            'num_ast':  len(ast_edges),
            'num_cfg':  len(cfg_edges),
            'num_df':   len(df_edges),
        }


# ============================================================================
# Dataset Assembly
# ============================================================================

class ResAuditDataset(InMemoryDataset):
    """PyG InMemoryDataset for ResAudit S-CPG graphs"""

    def __init__(self, root: str = None):
        self.data_list: List[Data] = []
        super().__init__(root=root)

    @property
    def raw_file_names(self):
        return []

    @property
    def processed_file_names(self):
        return ['resaudit_dataset.pt']

    def download(self):
        pass

    def process(self):
        pass


def vectorize_node(category: str) -> torch.Tensor:
    """Convert node category string to 8-dim one-hot-ish feature vector"""
    vec = torch.zeros(len(NODE_CATEGORIES), dtype=torch.float)
    if category in NODE_CATEGORIES:
        idx = NODE_CATEGORIES.index(category)
        vec[idx] = 1.0
    else:
        vec[-1] = 1.0  # other_op
    return vec


def load_labels() -> Dict[Tuple[str, str], Set[str]]:
    """Load audit labels: (file_path_normalized, function) -> {R1, R3, ...}"""
    labels = defaultdict(set)
    if not AUDIT_CSV.exists():
        return labels

    with open(AUDIT_CSV, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Use all statuses for coverage
            if row['status'] in ('confirmed', 'suspected_high_conf', 'suspect'):
                # Normalize path separators
                normalized_path = row['file_path'].replace('\\', '/')
                key = (normalized_path, row['function'])
                labels[key].add(row['vuln_type'])

    return labels


def build_dataset():
    """Main dataset construction pipeline"""
    print("=" * 70)
    print("ResAudit S-CPG Dataset Builder")
    print("=" * 70)

    # Step 1: Load functions
    print("\n[1/4] Loading extracted functions...")
    functions = []
    with open(FUNCTIONS_CSV, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            functions.append(row)
    print(f"  Loaded {len(functions)} functions")

    # Step 2: Load labels
    print("\n[2/4] Loading vulnerability labels...")
    labels = load_labels()
    print(f"  Loaded {len(labels)} labeled (file, function) pairs")

    # Step 3: Build S-CPG for each function
    print("\n[3/4] Building S-CPG graphs...")
    data_list = []
    stats = {
        'total_functions': len(functions),
        'graphs_built': 0,
        'graphs_with_edges': 0,
        'graphs_labeled': 0,
        'total_nodes': 0,
        'total_rle_edges': 0,
        'total_cae_edges': 0,
        'total_bse_edges': 0,
        'total_causal_edges': 0,
        'total_spurious_edges': 0,
        'label_distribution': defaultdict(int),
    }

    builder = SCPGBuilder("")  # template, will recreate per function
    skipped = 0

    for func in tqdm(functions, desc="  Building graphs"):
        file_path = func['file_path']
        full_path = PROJECT_ROOT / file_path

        if not full_path.exists():
            skipped += 1
            continue

        try:
            source = full_path.read_text(encoding='utf-8', errors='ignore')
        except Exception:
            skipped += 1
            continue

        # Find function body in source
        func_name = func['function']
        normalized_path = file_path.replace('\\', '/')
        start_line = int(func['start_line'])
        end_line = int(func['end_line']) if func.get('end_line') else start_line + 50

        # Extract body by line range
        lines = source.split('\n')
        body_lines = lines[start_line - 1:end_line]
        body = '\n'.join(body_lines)

        if len(body) < 5:  # Too short to be meaningful
            skipped += 1
            continue

        # Build S-CPG
        scpg = SCPGBuilder(body)
        gdata = scpg.build_full_graph()

        if gdata['num_nodes'] < 2:  # Need at least 2 nodes for an edge
            skipped += 1
            continue

        # Create node features
        x = torch.stack([vectorize_node(cat) for cat in gdata['node_categories']])

        # Create labels
        label_key = (normalized_path, func_name)
        y = torch.zeros(len(VULN_TYPES), dtype=torch.float)
        if label_key in labels:
            for vt in labels[label_key]:
                if vt in VULN_TYPES:
                    idx = VULN_TYPES.index(vt)
                    y[idx] = 1.0

        # Create PyG Data object
        data = Data(
            x=x,
            edge_index=gdata['edge_index'],
            edge_index_causal=gdata['edge_index_causal'],
            edge_index_spurious=gdata['edge_index_spurious'],
            y=y,
            num_nodes=gdata['num_nodes'],
            file_path=file_path,
            func_name=func_name,
            num_rle=gdata['num_rle'],
            num_cae=gdata['num_cae'],
            num_bse=gdata['num_bse'],
        )
        data_list.append(data)

        # Update stats
        stats['graphs_built'] += 1
        if gdata['edge_index'].shape[1] > 0:
            stats['graphs_with_edges'] += 1
        if y.sum() > 0:
            stats['graphs_labeled'] += 1
            for vt in labels[label_key]:
                if vt in VULN_TYPES:
                    stats['label_distribution'][vt] += 1
        stats['total_nodes'] += gdata['num_nodes']
        stats['total_rle_edges'] += gdata['num_rle']
        stats['total_cae_edges'] += gdata['num_cae']
        stats['total_bse_edges'] += gdata['num_bse']
        stats['total_causal_edges'] += gdata['edge_index_causal'].shape[1]
        stats['total_spurious_edges'] += gdata['edge_index_spurious'].shape[1]

    print(f"  Built {len(data_list)} graphs (skipped {skipped})")

    # Step 4: Save dataset
    print(f"\n[4/4] Saving dataset...")
    output_dir = OUTPUT_PT.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.save({
        'data_list': data_list,
        'stats': stats,
        'config': {
            'vuln_types': VULN_TYPES,
            'node_categories': NODE_CATEGORIES,
            'num_features': len(NODE_CATEGORIES),
            'num_classes': len(VULN_TYPES),
        }
    }, OUTPUT_PT)

    # Save stats as JSON
    with open(OUTPUT_STATS, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    # Print summary
    print(f"\n{'='*70}")
    print(f"DATASET SUMMARY")
    print(f"{'='*70}")
    print(f"  Total functions processed:   {stats['total_functions']}")
    print(f"  Graphs built:                {stats['graphs_built']}")
    print(f"  Graphs with edges:           {stats['graphs_with_edges']}")
    print(f"  Labeled graphs:              {stats['graphs_labeled']}")
    print(f"  Total nodes:                 {stats['total_nodes']}")
    print(f"  Avg nodes/graph:             {stats['total_nodes'] / max(1, stats['graphs_built']):.1f}")
    print(f"  RLE edges:                   {stats['total_rle_edges']}")
    print(f"  CAE edges:                   {stats['total_cae_edges']}")
    print(f"  BSE edges:                   {stats['total_bse_edges']}")
    print(f"\n  Label distribution:")
    for vt in VULN_TYPES:
        count = stats['label_distribution'].get(vt, 0)
        print(f"    {vt}: {count}")

    print(f"\n  Dataset saved to: {OUTPUT_PT} ({OUTPUT_PT.stat().st_size / 1024 / 1024:.1f} MB)")
    print(f"  Stats saved to: {OUTPUT_STATS}")
    print(f"\nDone.")


if __name__ == '__main__':
    build_dataset()
