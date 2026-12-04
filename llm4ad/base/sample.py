# SPDX-License-Identifier: BSD-2-Clause
# This file is part of the LLM4AD project (https://github.com/Optima-CityU/llm4ad).
# Last Revision: 2025/2/16
#
# ------------------------------- Copyright --------------------------------
# Copyright (c) 2025 Optima Group.
# 
# Licensed under BSD-2-Clause; see the project LICENSE file.
# Academic citation is appreciated, but is not a license condition.
# Suggested reference:
# 
# Fei Liu, Rui Zhang, Zhuoliang Xie, Rui Sun, Kai Li, Xi Lin, Zhenkun Wang, 
# Zhichao Lu, and Qingfu Zhang, "LLM4AD: A Platform for Algorithm Design 
# with Large Language Model," arXiv preprint arXiv:2412.17287 (2024).
# 
# For voluntary commercial collaboration inquiries, please contact
# http://www.llm4ad.com/contact.html
# --------------------------------------------------------------------------

from __future__ import annotations

import ast
import copy
import io
import re
import tokenize
from abc import abstractmethod
from typing import Any, List

from . import _pyutil
from .code import Program, Function, TextFunctionProgramConverter


class LLM:
    def __init__(self, *, do_auto_trim=True, debug_mode=False):
        """Language model interface.
        This interface defines how to interact with LLM api / deployed LLM.
        Args:
            do_auto_trim: if set to True, then automatically trim the code from response content.
        """
        self.do_auto_trim = do_auto_trim
        self.debug_mode = debug_mode

    @abstractmethod
    def draw_sample(self, prompt: str | Any, *args, **kwargs) -> str:
        """Returns a predicted continuation of `prompt`.
        -For example, the response content of the LLM is:
        ------------------------------------------------------------------------------------------------------------------
        Here is the function.
        def priority_v2(..., ...) -> Any:
            a = np.array([1, 2, 3])
            if len(a) > 2:
                return a / a.sum()
            else:
                return a / a.mean()
        This function is going to ..., and returns ...[Descriptions by LLM]
        ------------------------------------------------------------------------------------------------------------------
        """
        pass

    def draw_samples(self, prompts: List[str | Any], *args, **kwargs) -> List[str]:
        """Returns multiple predicted continuations of `prompt`.
        """
        return [self.draw_sample(p, *args, **kwargs) for p in prompts]

    def close(self):
        """Defines how to close the connection to API,
        or release the GPU resources at the end of the program search.
        """
        pass


class SampleTrimmer:
    def __init__(self, llm: LLM, *, trim: bool = True):
        """Args:
            trim: if False, never trim responses (the raw response is needed to keep auxiliary code).
        """
        self.llm = llm
        self._trim = trim

    def _should_trim(self) -> bool:
        return self._trim and self.llm.do_auto_trim

    def draw_sample(self, prompt: str | Any, *args, **kwargs) -> str:
        """Get a sample based on the provided 'LLM' instance.
        If the inner sampler sets 'auto_trim' to True, trim anything before the function body.
        """
        generated_code = self.llm.draw_sample(prompt, *args, **kwargs)
        if self._should_trim():
            generated_code = self.__class__.auto_trim(generated_code)
        return generated_code

    def draw_samples(self, prompts: List[str | Any], *args, **kwargs) -> List[str]:
        """Get samples based on the provided 'Sampler' instance.
        If the inner sampler sets 'auto_trim' to True, trim anything before the function body.
        """
        ret = self.llm.draw_samples(prompts, *args, **kwargs)
        if self._should_trim():
            ret = [self.__class__.auto_trim(code) for code in ret]
        return ret

    @classmethod
    def _check_indent_if_code_completion(cls, generated_code: str) -> bool:
        """Judge if the content is generated through code completion model or instruct model.
        """
        generated_code = generated_code.strip('\n')
        if not generated_code:
            return False
        line = generated_code.splitlines()[0]
        if line.startswith('\t'):
            return True
        if line.startswith(' ' * 2):
            return True
        if line.startswith(' ' * 4):
            return True
        return False

    @classmethod
    def trim_preface_of_function(cls, generated_code: str):
        """Trim the redundant descriptions/symbols/'def' declaration BEFORE the function body.
        Example of a generated content from an LLM:
        --------------------------------------------------------------------------
        This is the optimized function ...

        def priority_v2(...) -> ...:
            a = random.random()
            return a * a

        This function aims to ...
        --------------------------------------------------------------------------
        Example return of this function:
        --------------------------------------------------------------------------
            a = random.random()
            return a * a

        This function aims to ...
        --------------------------------------------------------------------------
        """
        lines = generated_code.splitlines()
        func_body_lineno = 0
        find_def_declaration = False
        for lineno, line in enumerate(lines):
            # find the first 'def' statement in the given code
            if line.startswith(('def ', 'def\t')):
                func_body_lineno = lineno
                find_def_declaration = True
                break
        if find_def_declaration:
            # Find the colon ending the entire signature, including multiline
            # arguments, defaults and return annotations. Tokenization stops
            # before any trailing prose or incomplete generated body.
            signature = '\n'.join(lines[func_body_lineno:])
            depth = 0
            try:
                for token in tokenize.generate_tokens(io.StringIO(signature).readline):
                    if token.type != tokenize.OP:
                        continue
                    if token.string in '([{':
                        depth += 1
                    elif token.string in ')]}':
                        depth -= 1
                    elif token.string == ':' and depth == 0:
                        end_line = func_body_lineno + token.end[0] - 1
                        inline_body = lines[end_line][token.end[1]:].strip()
                        body = lines[end_line + 1:]
                        if inline_body and not inline_body.startswith('#'):
                            body.insert(0, '    ' + inline_body)
                        return '\n'.join(body) + '\n'
            except (tokenize.TokenError, IndentationError):
                return generated_code
        return generated_code

    @classmethod
    def auto_trim(cls, generated_code: str) -> str:
        """Automatically trim the preface of the generated content.
        """
        is_code_complete = cls._check_indent_if_code_completion(generated_code)
        if is_code_complete:
            return generated_code
        generated_code = cls.trim_preface_of_function(generated_code)
        return generated_code

    @classmethod
    def sample_to_function(cls, generated_code: str, template_program: str | Program) -> Function | None:
        """Convert the generated content (with redundant component)
        to a Function instance. If the convert fails, return None.
        Please note that the modified Function instance is not executable,
        as it lacks 'import ...' statements.
        """
        program = cls.sample_to_program(generated_code, template_program)
        if program is None:
            return None
        return TextFunctionProgramConverter.program_to_function(program)

    @classmethod
    def sample_to_program(cls, generated_code: str, template_program: str | Program) -> Program | None:
        """Convert the generated content (with redundant component)
        to a Function instance. If the convert fails, return None.
        """
        try:
            generated_code = cls.trim_function_body(generated_code)
            # convert program to Program instance
            if isinstance(template_program, str):
                template_program = TextFunctionProgramConverter.text_to_program(template_program)
            else:
                template_program = copy.deepcopy(template_program)
            # store a docstring copy
            docstr_copy = template_program.functions[0].docstring
            # replace the function body with the generated body
            template_program.functions[0].body = generated_code
            # ------------------------------------------------------------------------------------------------
            # Add new operation on July 7, 2024: remove redundant docstrings.
            # 1. Remove all docstrings.
            template_program.functions[0] = cls.remove_docstrings(template_program.functions[0])
            # 2. Check if the function body is 'None'.
            if template_program.functions[0].body == '' or template_program.functions[0].body is None:
                return None
            # 3. Add the docstring copy.
            template_program.functions[0].docstring = docstr_copy
            # ------------------------------------------------------------------------------------------------
            return template_program
        except ValueError as value_err:
            raise value_err
        except:
            return None

    @classmethod
    def response_to_function(cls, response: str, template_program: str | Program, *,
                             allow_aux: bool = False) -> Function | None:
        """Convert a raw LLM response to a Function (keeping auxiliary code if `allow_aux`)."""
        if allow_aux:
            return cls.sample_to_function_with_aux(response, template_program)
        return cls.sample_to_function(cls.trim_preface_of_function(response), template_program)

    @classmethod
    def sample_to_function_with_aux(cls, generated: str, template_program: str | Program) -> Function | None:
        """Like `sample_to_function`, but keeps the top-level helper code the LLM wrote.

        `generated` should be the raw (untrimmed) response. The target function is chosen by
        name (exact, then the highest `<name>_v<k>`, then the last top-level function). Other
        top-level imports, functions, classes and assignments become `Function.auxiliary`;
        statements of other kinds (prints, `if __name__ == ...`, loops) are dropped.
        Imports and statements identical to the template's are removed. The sample is rejected
        (None) if the auxiliary code rebinds a name defined by the template (e.g. a different `np`).
        Responses without a top-level function (body-only completions) use the classic path.
        """
        try:
            if isinstance(template_program, str):
                template_program = TextFunctionProgramConverter.text_to_program(template_program)
            target_name = template_program.functions[0].name

            blocks = _pyutil.fenced_blocks(generated)
            if blocks:
                pattern = re.compile(rf'^def\s+{re.escape(target_name)}(_v\d+)?\s*\(', re.M)
                matched = [b for b in blocks if pattern.search(b)]
                code = matched[0] if matched else '\n'.join(blocks)
            else:
                code = _pyutil.strip_leading_prose(generated)
            tree, code = _pyutil.parse_leniently(code)
            defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)] if tree else []
            if not defs:
                return cls.sample_to_function(cls.trim_preface_of_function(generated), template_program)

            versioned = re.compile(rf'{re.escape(target_name)}_v(\d+)$')
            exact = [n for n in defs if n.name == target_name]
            by_version = sorted((int(versioned.match(n.name).group(1)), i)
                                for i, n in enumerate(defs) if versioned.match(n.name))
            if exact:
                target = exact[-1]
            elif by_version:
                target = defs[by_version[-1][1]]
            else:
                target = defs[-1]

            lines = code.splitlines()
            function = cls.sample_to_function(
                cls.trim_preface_of_function(_pyutil.statement_source(lines, target)), template_program)
            if function is None:
                return None

            preface_tree = ast.parse(template_program.preface or '')
            protected, template_imports = _pyutil.module_bindings(preface_tree)
            protected.add(target_name)
            template_statements = {ast.dump(n) for n in preface_tree.body}
            aux_parts = []
            for node in tree.body:
                if node is target or not isinstance(node, _pyutil.AUX_STATEMENTS):
                    continue
                if ast.dump(node) in template_statements:
                    continue  # an unchanged copy of template code (e.g. its constants)
                if isinstance(node, ast.FunctionDef) and (node.name == target_name or versioned.match(node.name)):
                    continue  # other copies / versions of the target function
                if _pyutil.has_star_import(node):
                    continue
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    source, conflicts = _pyutil.dedupe_imports(node, protected, template_imports)
                    if conflicts:
                        return None
                    if source:
                        aux_parts.append(source)
                    continue
                if _pyutil.bound_names(node) & protected:
                    return None
                aux_parts.append(_pyutil.statement_source(lines, node))
            function.auxiliary = '\n\n'.join(aux_parts) or None
            return function
        except ValueError as value_err:
            raise value_err
        except Exception:
            return None

    @classmethod
    def trim_function_body(cls, generated_code: str) -> str | None:
        """Extracts the body of the generated function, trimming anything after it.
        """
        try:
            if not generated_code:
                return ''
            code = f'def fake_function_header():\n{generated_code}'

            # keep trying and deleting code from the end until the parser succeeds
            tree = None
            while tree is None:
                try:
                    tree = ast.parse(code)
                except SyntaxError as e:
                    # "e.lineno - 1" locates the line number of the lost python code
                    code = '\n'.join(code.splitlines()[:e.lineno - 1])

            if not code:
                # Nothing could be saved from `generated_code`
                return ''

            visitor = _FunctionLineVisitor('fake_function_header')
            visitor.visit(tree)
            body_lines = code.splitlines()[1:visitor.function_end_line]
            return '\n'.join(body_lines) + '\n\n'
        except:
            return None

    @classmethod
    def remove_docstrings(cls, func: Function | str):
        func_ = copy.deepcopy(func)
        func_ = TextFunctionProgramConverter.text_to_function(str(func_))  # convert to Function instance
        docstring = func_.docstring
        while not (docstring == "" or docstring is None):
            func_.docstring = ""
            func_str = str(func_)
            func_ = TextFunctionProgramConverter.text_to_function(func_str)
            docstring = func_.docstring

        if isinstance(func, Function):
            for key, value in func.__dict__.items():
                if key != 'docstring' and key != 'body':
                    setattr(func_, key, value)
            return func_
        else:
            return str(func_)


class _FunctionLineVisitor(ast.NodeVisitor):
    """Visitor that finds the last line number of a function with a given name."""

    def __init__(self, target_function_name: str) -> None:
        self._target_function_name: str = target_function_name
        self._function_end_line: int | None = None

    def visit_FunctionDef(self, node: Any) -> None:  # pylint: disable=invalid-name
        """Collects the end line number of the target function."""
        if node.name == self._target_function_name:
            self._function_end_line = node.end_lineno
        self.generic_visit(node)

    @property
    def function_end_line(self) -> int:
        """Line number of the final line of function `target_function_name`."""
        assert self._function_end_line is not None  # Check internal correctness.
        return self._function_end_line
