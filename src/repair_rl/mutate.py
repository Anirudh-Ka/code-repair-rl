"""Inject single-point bugs into Python source with AST mutation operators.

Each mutant differs from the original by exactly one small edit (a flipped
comparison, an off-by-one constant, a negated condition, ...), which is the
shape of bug a repair model should learn to find and undo.
"""

from __future__ import annotations

import ast
import copy
from dataclasses import dataclass
from typing import Callable

_COMPARE = {
    ast.Lt: ast.LtE, ast.LtE: ast.Lt,
    ast.Gt: ast.GtE, ast.GtE: ast.Gt,
    ast.Eq: ast.NotEq, ast.NotEq: ast.Eq,
}
_BINOP = {
    ast.Add: ast.Sub, ast.Sub: ast.Add,
    ast.Mult: ast.Add,
    ast.Div: ast.FloorDiv, ast.FloorDiv: ast.Div,
    ast.Mod: ast.FloorDiv,
}
_BOOLOP = {ast.And: ast.Or, ast.Or: ast.And}

Edit = tuple[str, Callable[[ast.AST], None]]


@dataclass(frozen=True)
class Mutant:
    label: str   # operator and detail, e.g. "compare:Lt->LtE"
    line: int    # line of the edit in the normalised original
    code: str


def normalise(source: str) -> str:
    """Canonical formatting, so original and mutant differ only by the bug."""
    return ast.unparse(ast.parse(source))


def _edits(node: ast.AST) -> list[Edit]:
    """The in-place edits available at one node."""
    edits: list[Edit] = []

    if isinstance(node, ast.Compare):
        for i, op in enumerate(node.ops):
            new = _COMPARE.get(type(op))
            if new is not None:
                def swap(n, i=i, new=new):
                    n.ops[i] = new()
                edits.append((f"compare:{type(op).__name__}->{new.__name__}", swap))

    elif isinstance(node, ast.BinOp):
        new = _BINOP.get(type(node.op))
        if new is not None:
            def swap(n, new=new):
                n.op = new()
            edits.append((f"binop:{type(node.op).__name__}->{new.__name__}", swap))

    elif isinstance(node, ast.BoolOp):
        new = _BOOLOP[type(node.op)]
        def swap(n, new=new):
            n.op = new()
        edits.append((f"boolop:{type(node.op).__name__}->{new.__name__}", swap))

    elif isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            def flip(n):
                n.value = not n.value
            edits.append(("const:flip-bool", flip))
        elif isinstance(node.value, int):
            for delta in (1, -1):
                def shift(n, delta=delta):
                    n.value = n.value + delta
                edits.append((f"const:{delta:+d}", shift))

    elif isinstance(node, (ast.If, ast.While, ast.IfExp)):
        def negate(n):
            n.test = ast.UnaryOp(op=ast.Not(), operand=n.test)
        edits.append(("cond:negate", negate))

    elif isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id == "range" and node.args:
            stop = 0 if len(node.args) == 1 else 1
            if not isinstance(node.args[stop], ast.Starred):
                def shrink(n, stop=stop):
                    n.args[stop] = ast.BinOp(
                        left=n.args[stop], op=ast.Sub(), right=ast.Constant(value=1)
                    )
                edits.append(("range:stop-1", shrink))

    elif isinstance(node, ast.Subscript):
        if isinstance(node.slice, (ast.Name, ast.BinOp)):
            def bump(n):
                n.slice = ast.BinOp(left=n.slice, op=ast.Add(), right=ast.Constant(value=1))
            edits.append(("index:+1", bump))

    return edits


def enumerate_mutants(source: str) -> list[Mutant]:
    """Every distinct single-edit mutant of `source` that still compiles."""
    tree = ast.parse(source)
    original = ast.unparse(tree)
    nodes = list(ast.walk(tree))

    mutants: list[Mutant] = []
    seen = {original}
    for node_index, node in enumerate(nodes):
        for edit_index, (label, _) in enumerate(_edits(node)):
            mutated = copy.deepcopy(tree)
            # ast.walk is deterministic, so the same index finds the same node.
            target = list(ast.walk(mutated))[node_index]
            _edits(target)[edit_index][1](target)
            ast.fix_missing_locations(mutated)
            try:
                code = ast.unparse(mutated)
                compile(code, "<mutant>", "exec")
            except (SyntaxError, ValueError):
                continue
            if code in seen:
                continue
            seen.add(code)
            mutants.append(Mutant(label=label, line=getattr(node, "lineno", 0), code=code))
    return mutants
