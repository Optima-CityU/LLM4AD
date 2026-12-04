# SPDX-License-Identifier: BSD-2-Clause
"""Turn LLM responses into `Candidate`s of a block template.

Two edit formats are supported:

- ``blocks``: the LLM writes the new content of one or more blocks between the same
  ``# EVOLVE-BLOCK-START <name>`` / ``# EVOLVE-BLOCK-END`` markers. Blocks it leaves out
  keep the parent's content.
- ``diff``: the LLM writes SEARCH/REPLACE edits. Every SEARCH text must match exactly one
  place inside the blocks (exact, then ignoring trailing whitespace, then ignoring
  indentation). If any edit fails, the whole response is rejected.

Fixed code is never taken from the response, so it cannot be changed. When a response
cannot be applied, `BlockCodec.sample` sends the error back to the LLM and asks again.
"""
from __future__ import annotations

import difflib
import re
import textwrap
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from . import _pyutil
from .blocks import Candidate, CodeTemplate, END_MARKER, START_MARKER

BLOCKS = 'blocks'
DIFF = 'diff'
FORMATS = (BLOCKS, DIFF)

_START = re.compile(r'^\s*# EVOLVE-BLOCK-START(?:[ \t]+([A-Za-z_][A-Za-z0-9_]*))?[ \t]*$')
_END = re.compile(r'^\s*# EVOLVE-BLOCK-END[ \t]*$')
_DIFF = re.compile(r'^[ \t]*<{5,9} SEARCH[ \t]*\n(.*?)\n?^[ \t]*={5,9}[ \t]*\n(.*?)\n?^[ \t]*>{5,9} REPLACE[ \t]*$',
                   re.DOTALL | re.MULTILINE)


class EditError(Exception):
    """A response that cannot be applied; the message is written for the LLM."""


def _strip_fences(text: str) -> str:
    return '\n'.join(line for line in text.splitlines() if not line.lstrip().startswith('```'))


class Editor:
    """Apply LLM responses in the 'blocks' or 'diff' format to the blocks of a `CodeTemplate`."""

    def __init__(self, template: CodeTemplate, *, max_code_chars: Optional[int] = 100_000):
        self.template = template
        self.max_code_chars = max_code_chars

    # ------------------------------------------------------------- instructions
    def instructions(self, fmt: str) -> str:
        """Prompt text describing the answer format `fmt`."""
        names = self.template.block_names
        if fmt == BLOCKS:
            if len(names) == 1:
                return (f'Only the code between "{START_MARKER} {names[0]}" and "{END_MARKER}" may be changed; '
                        f'all other code is fixed. Output the complete new content of this block, '
                        f'including both marker lines, in one ```python code block.')
            return (f'Only the code inside the EVOLVE-BLOCK regions ({", ".join(names)}) may be changed; all other '
                    f'code is fixed. For each block you change, output its complete new content between the same '
                    f'"{START_MARKER} <name>" and "{END_MARKER}" lines, in one ```python code block. '
                    f'Blocks you do not output stay unchanged.')
        if fmt == DIFF:
            return ('Only the code inside the EVOLVE-BLOCK regions may be changed; all other code is fixed. '
                    'Describe your changes as one or more SEARCH/REPLACE edits in exactly this format:\n'
                    '<<<<<<< SEARCH\n<lines copied exactly from an EVOLVE-BLOCK>\n=======\n<new lines>\n'
                    '>>>>>>> REPLACE\n'
                    'Each SEARCH text must match exactly one place in the blocks; include enough lines to make it '
                    'unique. SEARCH must not include the EVOLVE-BLOCK marker lines or any code outside the blocks.')
        raise ValueError(f'Unknown edit format {fmt!r}; use one of {FORMATS}.')

    # ------------------------------------------------------------------ applying
    def apply(self, response: str, fmt: str, parent: Optional[Candidate] = None) -> Candidate:
        """Return the edited candidate or raise `EditError` explaining what was wrong."""
        base = dict(parent.blocks) if parent is not None else self.template.default_blocks()
        if fmt == BLOCKS:
            blocks = self._apply_blocks(response, base)
        elif fmt == DIFF:
            blocks = self._apply_diff(response, base)
        else:
            raise ValueError(f'Unknown edit format {fmt!r}; use one of {FORMATS}.')
        error = self.template.check(blocks, max_chars=self.max_code_chars)
        if error:
            raise EditError(error[0].upper() + error[1:])
        if parent is not None and blocks == parent.blocks:
            raise EditError('The code is identical to the current program; make an actual change.')
        return Candidate(blocks=blocks)

    def _apply_blocks(self, response: str, base: Dict[str, str]) -> Dict[str, str]:
        names = self.template.block_names
        found: Dict[str, str] = {}
        name, buf = None, None
        for line in _strip_fences(response).splitlines():
            start, end = _START.match(line), _END.match(line)
            if start:
                if buf is not None:
                    raise EditError('An EVOLVE-BLOCK-START line appears before the previous block was closed.')
                name = start.group(1)
                if name is None:
                    if len(names) != 1:
                        raise EditError('Write the block name after EVOLVE-BLOCK-START, '
                                        f'e.g. "{START_MARKER} {names[0]}".')
                    name = names[0]
                if name not in names:
                    raise EditError(f'Unknown block "{name}"; the blocks are: {", ".join(names)}.')
                if name in found:
                    raise EditError(f'Block "{name}" is written more than once.')
                buf = []
            elif end:
                if buf is None:
                    raise EditError('An EVOLVE-BLOCK-END line has no matching START line.')
                found[name] = textwrap.dedent('\n'.join(buf)).strip('\n')
                buf = None
            elif buf is not None:
                buf.append(line)
        if buf is not None:
            raise EditError(f'Block "{name}" is not closed with "{END_MARKER}".')
        if not found:
            if len(names) != 1:
                raise EditError(f'No EVOLVE-BLOCK found in the answer. Output the blocks you change between '
                                f'"{START_MARKER} <name>" and "{END_MARKER}" lines.')
            fenced = _pyutil.fenced_blocks(response)
            code = fenced[0] if fenced else _pyutil.strip_leading_prose(response)
            if not code.strip():
                raise EditError('The answer contains no code.')
            found[names[0]] = textwrap.dedent(code).strip('\n')
        blocks = dict(base)
        blocks.update(found)
        return blocks

    def _apply_diff(self, response: str, base: Dict[str, str]) -> Dict[str, str]:
        edits = _DIFF.findall(response)
        if not edits:
            raise EditError('No SEARCH/REPLACE edit found. Use the "<<<<<<< SEARCH", "=======", '
                            '">>>>>>> REPLACE" lines exactly.')
        blocks = dict(base)
        for number, (search, replace) in enumerate(edits, 1):
            label = f'Edit {number}' if len(edits) > 1 else 'The edit'
            if _has_marker(search):  # LLMs often quote a whole block, with its markers and nearby fixed code
                search = _inside_markers(search)
                replace = _inside_markers(replace) if _has_marker(replace) else replace
            search, replace = (_drop_markers(search), _drop_markers(replace))
            if not search.strip():
                names = self.template.block_names
                if len(names) != 1:
                    raise EditError(f'{label} has an empty SEARCH; quote the lines to replace.')
                blocks[names[0]] = (blocks[names[0]].rstrip('\n') + '\n\n' + replace.strip('\n')).strip('\n')
                continue
            blocks = self._replace_once(blocks, search, replace, label)
        return blocks

    def _replace_once(self, blocks: Dict[str, str], search: str, replace: str, label: str) -> Dict[str, str]:
        search_lines = search.strip('\n').splitlines()
        replace_lines = replace.strip('\n').splitlines() if replace.strip('\n') else []
        for normalise, reindent in ((lambda s: s.rstrip(), False), (lambda s: s.strip(), True)):
            hits = []
            for name, text in blocks.items():
                lines = text.splitlines()
                for i in range(len(lines) - len(search_lines) + 1):
                    if all(normalise(lines[i + k]) == normalise(search_lines[k]) for k in range(len(search_lines))):
                        hits.append((name, i))
            if len(hits) > 1:
                raise EditError(f'{label}: the SEARCH text matches {len(hits)} places; '
                                f'include more surrounding lines so it matches exactly one.')
            if hits:
                name, i = hits[0]
                lines = blocks[name].splitlines()
                new = replace_lines
                if reindent:
                    new = _reindent(new, search_lines, lines[i:i + len(search_lines)])
                lines[i:i + len(search_lines)] = new
                result = dict(blocks)
                result[name] = '\n'.join(lines).strip('\n')
                return result
        fixed = self.template.fixed_code()
        if '\n'.join(l.strip() for l in search_lines) in '\n'.join(l.strip() for l in fixed.splitlines()):
            raise EditError(f'{label}: the SEARCH text is in the fixed code outside the EVOLVE-BLOCK regions, '
                            f'which cannot be changed.')
        all_lines = [l for t in blocks.values() for l in t.splitlines() if l.strip()]
        first = next((l for l in search_lines if l.strip()), '')
        close = difflib.get_close_matches(first, all_lines, n=3, cutoff=0.5)
        hint = ('\nThe most similar lines in the blocks are:\n' + '\n'.join(close)) if close else ''
        raise EditError(f'{label}: the SEARCH text was not found in the EVOLVE-BLOCK regions. '
                        f'Copy the lines exactly from the current program.{hint}')


def _has_marker(text: str) -> bool:
    return any(_START.match(l) or _END.match(l) for l in text.splitlines())


def _inside_markers(text: str) -> str:
    """The lines between the first START marker and the next END marker (either may be missing)."""
    lines = text.splitlines()
    start = next((i for i, l in enumerate(lines) if _START.match(l)), None)
    lines = lines[start + 1:] if start is not None else lines
    end = next((i for i, l in enumerate(lines) if _END.match(l)), None)
    return '\n'.join(lines[:end] if end is not None else lines)


def _drop_markers(text: str) -> str:
    return '\n'.join(l for l in text.splitlines() if not (_START.match(l) or _END.match(l)))


def _indent(line: str) -> str:
    return line[:len(line) - len(line.lstrip())]


def _reindent(new: List[str], search: List[str], matched: List[str]) -> List[str]:
    """Shift `new` by the indentation difference between the SEARCH text and the matched code."""
    pairs = [(s, m) for s, m in zip(search, matched) if s.strip()]
    if not pairs:
        return new
    s, m = pairs[0]
    shift = len(_indent(m).expandtabs(4)) - len(_indent(s).expandtabs(4))
    out = []
    for line in new:
        if not line.strip():
            out.append(line)
            continue
        width = max(0, len(_indent(line).expandtabs(4)) + shift)
        out.append(' ' * width + line.lstrip())
    return out


class BlockCodec:
    """Everything a search method needs to evolve a block template.

    Args:
        template_program: template source with EVOLVE-BLOCK markers.
        entry_point     : name(s) the evaluator receives as `callable_func`; inferred when None.
        edit_format     : 'blocks' or 'diff'.
        max_retries     : how many times a response that cannot be applied is sent back to the LLM.
        fixed_view      : 'full' shows the fixed code to the LLM; 'redacted' shows only signatures.
    """

    def __init__(self, template_program: str, *, entry_point: Union[str, Sequence[str], None] = None,
                 edit_format: str = BLOCKS, max_retries: int = 2, fixed_view: str = 'full',
                 max_code_chars: Optional[int] = 100_000):
        """Parse the template (raises ValueError if it is invalid)."""
        if edit_format not in FORMATS:
            raise ValueError(f'Unknown edit format {edit_format!r}; use one of {FORMATS}.')
        if fixed_view not in ('full', 'redacted'):
            raise ValueError("fixed_view must be 'full' or 'redacted'")
        if type(max_retries) is not int or max_retries < 0:
            raise ValueError('max_retries must be a nonnegative integer')
        self.template = CodeTemplate.parse(template_program, entry_point)
        self.editor = Editor(self.template, max_code_chars=max_code_chars)
        self.edit_format = edit_format
        self.max_retries = max_retries
        self.fixed_view = fixed_view

    @classmethod
    def for_evaluation(cls, evaluation, **kwargs) -> Optional['BlockCodec']:
        """A codec if the evaluation's template has EVOLVE-BLOCK markers, else None."""
        template = getattr(evaluation, 'template_program', None)
        if not CodeTemplate.has_markers(template):
            return None
        return cls(template, entry_point=getattr(evaluation, 'entry_point', None), **kwargs)

    def seed(self) -> Candidate:
        """A candidate with the template's own block contents."""
        return Candidate(blocks=self.template.default_blocks())

    def to_program(self, candidate: Candidate) -> str:
        """The executable program of `candidate`."""
        return self.template.render(candidate.blocks)

    def view(self, candidate: Optional[Candidate] = None) -> str:
        """The program shown to the LLM (the template if `candidate` is None)."""
        blocks = candidate.blocks if candidate is not None else self.template.default_blocks()
        return self.template.view(blocks, fixed=self.fixed_view)

    def instructions(self) -> str:
        """Prompt text describing the configured answer format."""
        return self.editor.instructions(self.edit_format)

    def sample(self, llm, prompt: Union[str, List[Dict[str, str]]],
               parent: Optional[Candidate] = None) -> Tuple[Optional[Candidate], str]:
        """Query `llm` and apply the response; on failure explain the error and ask again.

        Returns (candidate or None, the last response). `sample_time` covers all attempts.
        """
        started = time.time()
        messages = prompt
        response = ''
        for attempt in range(self.max_retries + 1):
            response = llm.draw_sample(messages)
            try:
                candidate = self.editor.apply(response, self.edit_format, parent)
                candidate.sample_time = time.time() - started
                return candidate, response
            except EditError as error:
                if attempt == self.max_retries:
                    break
                history = messages if isinstance(messages, list) else [{'role': 'user', 'content': messages}]
                messages = history + [
                    {'role': 'assistant', 'content': response},
                    {'role': 'user', 'content': f'Your answer could not be applied: {error}\n'
                                                f'Please answer again in the required format.'}]
        return None, response
