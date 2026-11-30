# SPDX-License-Identifier: BSD-2-Clause
"""Multi-component programs: templates with editable EVOLVE-BLOCK regions.

A template marks the code the LLM may change::

    import numpy as np

    # EVOLVE-BLOCK-START sampler
    class Sampler:
        ...
    # EVOLVE-BLOCK-END

    def sample(n, uniform):          # fixed code, never changed
        return Sampler(uniform).draw(n)

Markers must start at column 0, so every block holds complete top-level statements
(functions, classes, constants, imports). The name after ``EVOLVE-BLOCK-START`` is
optional (blocks are then named ``block_0``, ``block_1``, ...). A `Candidate` stores
only the block contents; the fixed code always comes from the template.
"""
from __future__ import annotations

import ast
import dataclasses
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from . import _pyutil

START_MARKER = '# EVOLVE-BLOCK-START'
END_MARKER = '# EVOLVE-BLOCK-END'
_START = re.compile(r'^# EVOLVE-BLOCK-START(?:[ \t]+([A-Za-z_][A-Za-z0-9_]*))?[ \t]*$')
_END = re.compile(r'^# EVOLVE-BLOCK-END[ \t]*$')
_ANY_MARKER = re.compile(r'^\s*# EVOLVE-BLOCK-(START|END)\b')


def _as_text(lines: Sequence[str]) -> str:
    return '\n'.join(lines).strip('\n')


@dataclasses.dataclass(frozen=True)
class CodeTemplate:
    """A program split into fixed segments and named editable blocks.

    `segments` alternates fixed text (block name None) and block default content.
    """
    segments: Tuple[Tuple[Optional[str], str], ...]
    entry_point: Tuple[str, ...]

    # ------------------------------------------------------------------ parsing
    @staticmethod
    def has_markers(source: str | Any) -> bool:
        """Whether `source` is a string containing EVOLVE-BLOCK marker lines."""
        return isinstance(source, str) and any(_ANY_MARKER.match(line) for line in source.splitlines())

    @classmethod
    def parse(cls, source: str, entry_point: Union[str, Sequence[str], None] = None) -> 'CodeTemplate':
        """Parse and validate a template; raises ValueError with the reason if it is invalid.

        Without `entry_point`, the entry is the only function in the fixed code, or the
        only function of the program if the fixed code defines none.
        """
        segments: List[Tuple[Optional[str], str]] = []
        fixed: List[str] = []
        block: Optional[List[str]] = None
        name = None
        names: List[str] = []
        for lineno, line in enumerate(source.splitlines(), 1):
            start, end = _START.match(line), _END.match(line)
            if not start and not end and _ANY_MARKER.match(line):
                raise ValueError(f'Line {lineno}: EVOLVE-BLOCK markers must start at column 0 '
                                 f'and be written as "{START_MARKER} [name]" / "{END_MARKER}".')
            if start:
                if block is not None:
                    raise ValueError(f'Line {lineno}: nested EVOLVE-BLOCK-START (blocks cannot be nested).')
                name = start.group(1) or f'block_{len(names)}'
                if name in names:
                    raise ValueError(f'Line {lineno}: duplicate block name "{name}".')
                names.append(name)
                segments.append((None, _as_text(fixed)))
                fixed, block = [], []
            elif end:
                if block is None:
                    raise ValueError(f'Line {lineno}: EVOLVE-BLOCK-END without a matching START.')
                segments.append((name, _as_text(block)))
                block = None
            elif block is not None:
                block.append(line)
            else:
                fixed.append(line)
        if block is not None:
            raise ValueError(f'Block "{name}" is not closed with "{END_MARKER}".')
        if not names:
            raise ValueError('The template has no EVOLVE-BLOCK regions.')
        segments.append((None, _as_text(fixed)))
        segments = tuple((n, t) for n, t in segments if n is not None or t)

        template = cls(segments=segments, entry_point=())
        for seg_name, text in segments:
            try:
                ast.parse(text)
            except SyntaxError as error:
                where = f'block "{seg_name}"' if seg_name else 'fixed code'
                raise ValueError(f'The {where} is not valid on its own ({error.msg}, line {error.lineno}); '
                                 f'blocks must contain complete top-level statements.') from None
        entries = template._resolve_entry(entry_point)
        template = dataclasses.replace(template, entry_point=entries)
        error = template.check(template.default_blocks())
        if error:
            raise ValueError(f'Invalid template: {error}')
        return template

    @classmethod
    def from_single_function(cls, source: str) -> 'CodeTemplate':
        """Wrap the only top-level function of a marker-free template into block `main`."""
        tree = ast.parse(source)
        defs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        if len(defs) != 1:
            raise ValueError(f'Expected exactly one top-level function, found {len(defs)}.')
        node = defs[0]
        lines = source.splitlines()
        start = min([node.lineno] + [d.lineno for d in node.decorator_list])
        marked = lines[:start - 1] + [f'{START_MARKER} main'] + lines[start - 1:node.end_lineno] + \
            [END_MARKER] + lines[node.end_lineno:]
        return cls.parse('\n'.join(marked), entry_point=node.name)

    def _resolve_entry(self, entry_point) -> Tuple[str, ...]:
        if entry_point:
            return (entry_point,) if isinstance(entry_point, str) else tuple(entry_point)
        fixed_defs = [n.name for n in ast.parse(self.fixed_code()).body
                      if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        if len(fixed_defs) == 1:
            return (fixed_defs[0],)
        if not fixed_defs:
            all_defs = [n.name for n in ast.parse(self.render(self.default_blocks())).body
                        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            if len(all_defs) == 1:
                return (all_defs[0],)
        raise ValueError('Cannot infer the entry point of the template; pass `entry_point=` to the Evaluation.')

    # ------------------------------------------------------------------ queries
    @property
    def block_names(self) -> Tuple[str, ...]:
        """Block names in template order."""
        return tuple(n for n, _ in self.segments if n is not None)

    def default_blocks(self) -> Dict[str, str]:
        """The block contents written in the template."""
        return {n: t for n, t in self.segments if n is not None}

    def fixed_code(self) -> str:
        """All code outside the blocks."""
        return '\n\n'.join(t for n, t in self.segments if n is None and t)

    def fixed_bindings(self) -> Tuple[Set[str], Dict[str, Tuple[str, str]]]:
        """(names bound by the fixed code, its import bindings)."""
        return _pyutil.module_bindings(ast.parse(self.fixed_code()))

    # ---------------------------------------------------------------- rendering
    def render(self, blocks: Mapping[str, str], *, markers: bool = False) -> str:
        """The full program. Blocks missing from `blocks` keep their template content."""
        parts = []
        for name, text in self.segments:
            if name is None:
                parts.append(text)
                continue
            content = blocks.get(name, text) if blocks is not None else text
            content = content.strip('\n')
            if markers:
                content = f'{START_MARKER} {name}\n{content}\n{END_MARKER}' if content else \
                    f'{START_MARKER} {name}\n{END_MARKER}'
            parts.append(content)
        return '\n\n'.join(p for p in parts if p) + '\n'

    def view(self, blocks: Mapping[str, str], *, fixed: str = 'full') -> str:
        """The program as shown to the LLM: blocks with markers, fixed code in full or redacted."""
        if fixed == 'full':
            return self.render(blocks, markers=True)
        if fixed != 'redacted':
            raise ValueError("fixed must be 'full' or 'redacted'")
        redacted = CodeTemplate(segments=tuple((n, t if n is not None else _redact(t))
                                               for n, t in self.segments), entry_point=self.entry_point)
        return redacted.render(blocks, markers=True)

    # --------------------------------------------------------------- validation
    def check(self, blocks: Mapping[str, str], *, max_chars: Optional[int] = None) -> Optional[str]:
        """Return an error message for the LLM, or None if `blocks` form a valid program."""
        unknown = set(blocks) - set(self.block_names)
        if unknown:
            return f'unknown block name(s): {", ".join(sorted(unknown))}.'
        protected, imports = self.fixed_bindings()
        defaults = self.default_blocks()
        for name in self.block_names:
            text = blocks.get(name, defaults[name])
            try:
                tree = ast.parse(text)
            except SyntaxError as error:
                return f'block "{name}" has a syntax error at line {error.lineno}: {error.msg}.'
            for node in tree.body:
                # identical re-imports of fixed imports are harmless; any other rebinding is not
                clashes = {n for n, b in _pyutil.scope_bindings(node)
                           if n in protected and (b is None or imports.get(n) != b)}
                if clashes:
                    return (f'block "{name}" redefines {", ".join(sorted(clashes))}, which is defined in the '
                            f'fixed code outside the EVOLVE-BLOCK regions. Use a different name.')
        program = self.render(blocks)
        try:
            tree = ast.parse(program)
        except SyntaxError as error:
            return f'the program has a syntax error at line {error.lineno}: {error.msg}.'
        defined = _pyutil.module_bindings(tree)[0]
        missing = [e for e in self.entry_point if e not in defined]
        if missing:
            return f'the program must define {", ".join(missing)} at the top level.'
        if max_chars is not None and len(program) > max_chars:
            return f'the program is too long ({len(program)} characters, limit {max_chars}).'
        return None


def _redact(text: str) -> str:
    """Keep imports/assignments; reduce fixed functions and classes to signature + docstring."""
    if not text:
        return text
    lines = text.splitlines()
    out = []
    for node in ast.parse(text).body:
        source = _pyutil.statement_source(lines, node)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body \
                and node.body[0].lineno > node.lineno:  # one-line definitions are kept as they are
            first = node.body[0]
            head_end = first.lineno - 1
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            head = lines[start - 1:head_end]
            indent = re.match(r'\s*', lines[first.lineno - 1]).group(0) or '    '
            if isinstance(first, ast.Expr) and isinstance(getattr(first, 'value', None), ast.Constant) \
                    and isinstance(first.value.value, str):
                head += lines[first.lineno - 1:first.end_lineno]
            source = '\n'.join(head + [f'{indent}...'])
        out.append(source)
    return '\n\n'.join(out)


@dataclasses.dataclass(eq=False)
class Candidate:
    """An individual of a block template: the content of every editable block plus metadata."""
    blocks: Dict[str, str]
    score: Any = None
    algorithm: str = ''
    operator: Optional[str] = 'Unknown'
    feedback: Optional[str] = None
    sample_time: Optional[float] = None
    evaluate_time: Optional[float] = None

    def __str__(self) -> str:
        parts = [f'{START_MARKER} {name}\n{text.strip(chr(10))}\n{END_MARKER}'
                 for name, text in self.blocks.items()]
        return '\n\n'.join(parts) + '\n'

    def __eq__(self, other) -> bool:
        return isinstance(other, Candidate) and self.blocks == other.blocks

    __hash__ = None

    def to_program(self, template: CodeTemplate) -> str:
        """The executable program (without markers)."""
        return template.render(self.blocks)

    @classmethod
    def from_text(cls, text: str) -> Optional['Candidate']:
        """Inverse of `str(candidate)` (used when a log has no `blocks` field)."""
        blocks, name, buf = {}, None, None
        for line in text.splitlines():
            start, end = _START.match(line), _END.match(line)
            if start:
                name, buf = start.group(1) or f'block_{len(blocks)}', []
            elif end and buf is not None:
                blocks[name] = _as_text(buf)
                buf = None
            elif buf is not None:
                buf.append(line)
        return cls(blocks=blocks) if blocks else None
