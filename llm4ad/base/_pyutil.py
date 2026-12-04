# SPDX-License-Identifier: BSD-2-Clause
"""Small helpers for reading LLM-written Python source (shared by sample.py and edit.py)."""
from __future__ import annotations

import ast
import re
from typing import Dict, List, Optional, Set, Tuple

_FENCE = re.compile(r'```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```', re.DOTALL)
_CODE_START = re.compile(r'^(import |from |def |async def |class |@|[A-Za-z_][A-Za-z0-9_]*\s*(:[^=]+)?=[^=])')

# Top-level statement kinds kept as auxiliary code; anything else (prints, `if __name__`, loops,
# bare expressions) is dropped because it would run at import time of the evaluated program.
AUX_STATEMENTS = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef,
                  ast.ClassDef, ast.Assign, ast.AnnAssign)


def fenced_blocks(text: str) -> List[str]:
    """Return the contents of Markdown code fences (non-Python languages excluded)."""
    blocks = []
    for lang, body in _FENCE.findall(text):
        if lang.lower() in ('', 'python', 'py', 'python3'):
            blocks.append(body)
    return blocks


def strip_leading_prose(text: str) -> str:
    """Drop lines before the first line that looks like top-level Python code."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if _CODE_START.match(line):
            return '\n'.join(lines[i:])
    return text


def parse_leniently(code: str) -> Tuple[Optional[ast.Module], str]:
    """Parse `code`, cutting trailing lines (e.g. explanations) until it parses.

    Returns (tree, parsed_code) or (None, '') if nothing parses.
    """
    while code.strip():
        try:
            return ast.parse(code), code
        except SyntaxError as error:
            lines = code.splitlines()
            cut = (error.lineno or len(lines)) - 1
            if cut >= len(lines):
                cut = len(lines) - 1
            code = '\n'.join(lines[:max(cut, 0)])
    return None, ''


def statement_source(lines: List[str], node: ast.stmt) -> str:
    """Full source lines of a top-level statement, including decorators."""
    start = min([node.lineno] + [d.lineno for d in getattr(node, 'decorator_list', [])])
    return '\n'.join(lines[start - 1:node.end_lineno])


def import_bindings(node: ast.stmt) -> Dict[str, Tuple[str, str]]:
    """Map each name bound by an import statement to (module, attribute)."""
    bindings = {}
    if isinstance(node, ast.Import):
        for alias in node.names:
            name = alias.asname or alias.name.split('.')[0]
            bindings[name] = (alias.name if alias.asname else alias.name.split('.')[0], '')
    elif isinstance(node, ast.ImportFrom):
        module = '.' * (node.level or 0) + (node.module or '')
        for alias in node.names:
            bindings[alias.asname or alias.name] = (module, alias.name)
    return bindings


def scope_bindings(node: ast.AST) -> List[Tuple[str, Optional[Tuple[str, str]]]]:
    """Every (name, import binding or None) a top-level statement binds in the module namespace.

    Nested statements (`if`, `try`, `for`, `with`, ...) and walrus expressions are included;
    function, class, lambda and comprehension bodies (their own scopes) are not.
    """
    found: List[Tuple[str, Optional[Tuple[str, str]]]] = []

    def visit(n: ast.AST) -> None:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found.append((n.name, None))
            for child in n.decorator_list:  # evaluated in the module scope
                visit(child)
            return
        if isinstance(n, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            return
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            found.extend(import_bindings(n).items())
            return
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            found.append((n.id, None))
        elif isinstance(n, ast.ExceptHandler) and n.name:
            found.append((n.name, None))
        elif type(n).__name__ in ('MatchAs', 'MatchStar') and getattr(n, 'name', None):
            found.append((n.name, None))
        elif type(n).__name__ == 'MatchMapping' and getattr(n, 'rest', None):
            found.append((n.rest, None))
        for child in ast.iter_child_nodes(n):
            visit(child)

    visit(node)
    return found


def bound_names(node: ast.AST) -> Set[str]:
    """Names a top-level statement binds in the module namespace (see `scope_bindings`)."""
    return {name for name, _ in scope_bindings(node)}


def module_bindings(tree: ast.Module) -> Tuple[Set[str], Dict[str, Tuple[str, str]]]:
    """(all names bound in the module namespace, import bindings) of a module."""
    names, imports = set(), {}
    for node in tree.body:
        for name, binding in scope_bindings(node):
            names.add(name)
            if binding is not None:
                imports[name] = binding
    return names, imports


def has_star_import(node: ast.stmt) -> bool:
    """Whether the statement is `from module import *`."""
    return isinstance(node, ast.ImportFrom) and any(alias.name == '*' for alias in node.names)


def dedupe_imports(node: ast.stmt, protected: Set[str],
                   imports: Dict[str, Tuple[str, str]]) -> Tuple[Optional[str], Set[str]]:
    """Remove aliases that repeat an identical protected import.

    Returns (remaining statement source or None, names that conflict with protected names).
    """
    kept, conflicts = [], set()
    for name, binding in import_bindings(node).items():
        if name in protected:
            if imports.get(name) != binding:
                conflicts.add(name)
            continue
        kept.append(name)
    if conflicts or not kept:
        return None, conflicts
    aliases = [alias for alias in node.names if (alias.asname or
               (alias.name.split('.')[0] if isinstance(node, ast.Import) else alias.name)) in kept]
    if isinstance(node, ast.Import):
        new = ast.Import(names=aliases)
    else:
        new = ast.ImportFrom(module=node.module, names=aliases, level=node.level)
    return ast.unparse(new), conflicts
