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
import dataclasses
import linecache
import uuid
import multiprocessing
import queue
import sys
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

from . import _pyutil
from .blocks import CodeTemplate
from .code import TextFunctionProgramConverter, Program
from .modify_code import ModifyCode
import traceback

_FEEDBACK_CHARS = 2000


@dataclasses.dataclass
class EvalResult:
    """Detailed evaluation result.

    `Evaluation.evaluate_program` may return an `EvalResult` instead of a plain score to
    pass extra information on. `SecureEvaluator.evaluate_full` always returns one; when the
    program fails, `score` is None and `feedback` holds the error (e.g. the traceback),
    which methods can show to the LLM.
    """
    score: Any = None
    feedback: Optional[str] = None
    metrics: Optional[Dict[str, Any]] = None
    evaluate_time: Optional[float] = None


def _short(text: str, limit: int = _FEEDBACK_CHARS) -> str:
    return text if len(text) <= limit else '...' + text[-limit:]


class Evaluation(ABC):
    def __init__(
            self,
            template_program: str | Program,
            task_description: str = '',
            use_numba_accelerate: bool = False,
            use_protected_div: bool = False,
            protected_div_delta: float = 1e-5,
            random_seed: int | None = None,
            timeout_seconds: int | float = None,
            *,
            exec_code: bool = True,
            safe_evaluate: bool = True,
            daemon_eval_process: bool = False,
            fork_proc: Literal['auto'] | bool = 'auto',
            entry_point: str | Sequence[str] | None = None,
            allow_aux_code: bool = False
    ):
        """Evaluation interface for executing generated code.

        The template is either a single function (classic mode) or a program with
        ``# EVOLVE-BLOCK-START [name]`` / ``# EVOLVE-BLOCK-END`` regions that methods
        supporting block templates may edit (see `llm4ad.base.blocks`).
        Args:
            use_numba_accelerate: Wrap the function with '@numba.jit(nopython=True)'.
            use_protected_div   : Modify 'a / b' => 'a / (b + delta)'. Maybe useful for mathematical tasks.
            protected_div_delta : Delta value in protected div.
            random_seed         : If is not None, set random seed in the first line of the function body.
            timeout_seconds     : Terminate the evaluation after timeout seconds.
            exec_code           : Using 'exec()' to compile the code and provide the callable function.
                If is set to 'False', the 'callable_func' argument in 'self.evaluate_program' is always 'None'.
                If is set to 'False', the user should provide the score of the program based on 'program_str' argument in 'self.evaluate_program'.
            safe_evaluate       : Evaluate in safe mode using a new process. If is set to False,
                the evaluation will not be terminated after timeout seconds. The user should consider how to
                terminate evaluating in time.
            daemon_eval_process : Set the evaluate process as a daemon process. If set to True,
                you can not set new processes in the evaluator. Which means in self.evaluate_program(),
                you can not create new processes.
            fork_proc           : This arg is valid when safe_evaluate=True, which determines to 'fork' process or 'spawn' a safe process.
                If set to 'auto', the process creating method will depend on OS. Set to 'True' to use 'fork', 'False' to use 'spawn'.
            entry_point         : Top-level name(s) passed to `evaluate_program` as `callable_func` (a function or a
                class; a tuple of objects for several names). Defaults to the template function, or for block
                templates to the only function in the fixed code.
            allow_aux_code      : Classic mode only. Keep the imports, helper functions, classes and constants the
                LLM writes next to the function (stored in `Function.auxiliary`). Off by default so that results
                stay comparable with earlier releases. Not supported by FunSearch.

        -Assume that: use_numba_accelerate=True, self.use_protected_div=True, and self.random_seed=2024.
        -The original function:
        --------------------------------------------------------------------------------
        import numpy as np

        def f(a, b):
            a = np.random.random()
            return a / b
        --------------------------------------------------------------------------------
        -In the Evaluation phase, the modified function will be:
        --------------------------------------------------------------------------------
        import numpy as np
        import numba

        @numba.jit(nopython=True)
        def f():
            np.random.seed(2024)
            a = np.random.random()
            return _protected_div(a, b)

        def _protected_div(a, b, delta=1e-5):
            return a / (b + delta)
        --------------------------------------------------------------------------------
        As shown above, the 'import numba', 'numba.jit()' decorator, and '_protected_dev' will be added by this function.
        """
        self.template_program = template_program
        self.task_description = task_description
        self.use_numba_accelerate = use_numba_accelerate
        self.use_protected_div = use_protected_div
        self.protected_div_delta = protected_div_delta
        self.random_seed = random_seed
        self.timeout_seconds = timeout_seconds
        self.exec_code = exec_code
        self.safe_evaluate = safe_evaluate
        self.daemon_eval_process = daemon_eval_process
        self.fork_proc = fork_proc
        self.entry_point = entry_point
        self.allow_aux_code = allow_aux_code

    @abstractmethod
    def evaluate_program(self, program_str: str, callable_func: callable, **kwargs) -> Any | None:
        r"""Evaluate a given function. You can use compiled function (function_callable),
        as well as the original function strings for evaluation.
        Args:
            program_str: The function in string. You can _ignore this argument when implementation. (See below).
            callable_func: The callable heuristic function. You can call it using `callable_func(args, kwargs)`.
                It is the object named by `entry_point` (a function or a class, or a tuple for several names).
        Return:
            Returns the fitness value, or an `EvalResult` to also return feedback/metrics.

        Assume that: self.use_numba_accelerate = True, self.use_protected_div = True,
        and self.random_seed = 2024, the argument 'function_str' will be something like below:
        --------------------------------------------------------------------------------
        import numpy as np
        import numba

        @numba.jit(nopython=True)
        def f(a, b):
            np.random.seed(2024)
            a = a + np.random.random()
            return _protected_div(a, b)

        def _protected_div(a, b, delta=1e-5):
            return a / (b + delta)
        --------------------------------------------------------------------------------
        As shown above, the 'import numba', 'numba.jit()' decorator,
        and '_protected_dev' will be added by this function.
        """
        raise NotImplementedError('Must provide a evaluator for a function.')


class SecureEvaluator:
    """Evaluate in a separate process with optional wall-clock termination.

    The historical name is retained for compatibility. This is not a security
    sandbox: candidate code retains the user's file, network and OS permissions.
    See SECURITY.md for resource limits and the threat model.
    """
    def __init__(self,
                 evaluator: Evaluation,
                 debug_mode=False,
                 **kwargs):
        self._evaluator = evaluator
        self._debug_mode = debug_mode
        fork_proc = self._evaluator.fork_proc

        if fork_proc == 'auto':
            self._start_method = 'fork' if sys.platform.startswith(('darwin', 'linux')) else 'spawn'
        elif isinstance(fork_proc, bool):
            self._start_method = 'fork' if fork_proc else 'spawn'
        else:
            raise ValueError("fork_proc must be 'auto', True or False")

    # ---------------------------------------------------------------- program preparation
    def _block_template(self) -> CodeTemplate | None:
        template = self._evaluator.template_program
        if not CodeTemplate.has_markers(template):
            return None
        if getattr(self, '_parsed_template', None) is None:
            self._parsed_template = CodeTemplate.parse(template, getattr(self._evaluator, 'entry_point', None))
        return self._parsed_template

    def _entry_names(self, program_str: str) -> Tuple[str, ...]:
        """Top-level names handed to `evaluate_program` as `callable_func`."""
        block_template = self._block_template()
        if block_template is not None:
            return block_template.entry_point
        explicit = getattr(self._evaluator, 'entry_point', None)
        if explicit:
            return (explicit,) if isinstance(explicit, str) else tuple(explicit)
        program = TextFunctionProgramConverter.text_to_program(program_str)
        if program is not None and len(program.functions) == 1:
            return (program.functions[0].name,)  # historical behaviour
        # several functions: auxiliary code next to the template function
        return (TextFunctionProgramConverter.text_to_function(str(self._evaluator.template_program)).name,)

    def _fixed_names(self) -> set:
        """Names defined by code the LLM cannot change (never numba-compiled automatically)."""
        block_template = self._block_template()
        if block_template is not None:
            return block_template.fixed_bindings()[0]
        template = TextFunctionProgramConverter.text_to_program(str(self._evaluator.template_program))
        if template is None or not template.preface:
            return set()
        return _pyutil.module_bindings(ast.parse(template.preface))[0]

    def _modify_program_code(self, program_str: str, entries: Sequence[str] | None = None) -> str:
        if entries is None:
            entries = self._entry_names(program_str)
        tree = ast.parse(program_str)
        top_functions = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
        if self._evaluator.use_numba_accelerate:
            fixed = self._fixed_names()
            if any(isinstance(n, ast.ClassDef) and n.name not in fixed for n in tree.body):
                raise ValueError('use_numba_accelerate cannot compile classes; '
                                 'disable numba or avoid classes in the generated code.')
            if len(top_functions) == 1 and self._block_template() is None:
                targets = list(entries[:1])  # historical behaviour
            else:
                targets = [name for name in top_functions if name not in fixed]
            program_str = ModifyCode.add_numba_decorator(program_str, function_name=targets)
        if self._evaluator.use_protected_div:
            program_str = ModifyCode.replace_div_with_protected_div(
                program_str, self._evaluator.protected_div_delta, self._evaluator.use_numba_accelerate
            )
        if self._evaluator.random_seed is not None:
            if entries[0] in top_functions:
                program_str = ModifyCode.add_numpy_random_seed_to_func(
                    program_str, entries[0], self._evaluator.random_seed
                )
            else:
                program_str = ModifyCode.add_np_random_seed_below_numpy_import(
                    program_str, self._evaluator.random_seed
                )
        return program_str

    # --------------------------------------------------------------------- evaluation
    def evaluate_program(self, program: str | Program, **kwargs):
        """Return the score of `program`, or None if it fails."""
        result = self._run(program, False, **kwargs)
        return result.score if isinstance(result, EvalResult) else result

    def evaluate_program_record_time(self, program: str | Program, **kwargs):
        evaluate_start = time.time()
        result = self.evaluate_program(program, **kwargs)
        return result, time.time() - evaluate_start

    def evaluate_full(self, program: str | Program, **kwargs) -> EvalResult:
        """Return an `EvalResult`; on failure `feedback` explains the error (for the LLM)."""
        evaluate_start = time.time()
        result = self._run(program, True, **kwargs)
        if not isinstance(result, EvalResult):
            result = EvalResult(score=result)
        result.evaluate_time = time.time() - evaluate_start
        return result

    def _run(self, program, full: bool, **kwargs):
        try:
            program_str = str(program)
            # record the entry names BEFORE modifying program code
            entries = self._entry_names(program_str)
            program_str = self._modify_program_code(program_str, entries)
            if self._debug_mode:
                print(f'DEBUG: evaluated program:\n{program_str}\n')

            # safe evaluate
            if self._evaluator.safe_evaluate:
                return self._evaluate_in_subprocess(program_str, entries, full, **kwargs)
            else:
                return self._evaluate(program_str, entries, full, **kwargs)
        except Exception as e:
            if self._debug_mode:
                print("DEBUG: Exception occurred in evaluate_program:")
                traceback.print_exc()  # Print the complete traceback when debugging.
            return EvalResult(feedback=_short(f'The program could not be prepared for evaluation: '
                                              f'{type(e).__name__}: {e}')) if full else None

    def _evaluate_in_subprocess(self, program_str, entries, full=False, **kwargs):
        # A local context avoids changing the embedding application's global
        # multiprocessing start method, and supports explicit spawn tests.
        context = multiprocessing.get_context(self._start_method)
        result_queue = context.Queue()
        process = context.Process(
            target=self._evaluate_in_safe_process,
            args=(program_str, entries, result_queue, full), kwargs=kwargs,
            daemon=self._evaluator.daemon_eval_process)
        timeout = self._evaluator.timeout_seconds
        deadline = None if timeout is None else time.monotonic() + timeout
        timed_out = EvalResult(feedback=f'The evaluation timed out after {timeout} seconds.') if full else None
        no_result = EvalResult(feedback='The evaluation process exited without returning a result.') if full else None
        try:
            process.start()
            while True:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return timed_out
                try:
                    return result_queue.get(timeout=0.1 if remaining is None else min(0.1, remaining))
                except queue.Empty:
                    if not process.is_alive():
                        # Drain a result flushed as the worker was exiting.
                        try:
                            return result_queue.get(timeout=0.1)
                        except queue.Empty:
                            return no_result
        finally:
            if process.pid is not None:
                if process.is_alive():
                    process.terminate()
                process.join(timeout=5)
                if process.is_alive():
                    process.kill()
                    process.join()
            process.close()
            result_queue.close()
            result_queue.join_thread()

    def _evaluate_in_safe_process(self, program_str: str, entries, result_queue: multiprocessing.Queue,
                                  full=False, **kwargs):
        result_queue.put(self._evaluate(program_str, entries, full, **kwargs))

    def _evaluate(self, program_str: str, entries, full=False, **kwargs):
        if isinstance(entries, str):
            entries = (entries,)
        # a unique source name lets tracebacks show this program's lines, even with threads
        filename = f'<candidate-{uuid.uuid4().hex[:12]}>'
        try:
            if self._evaluator.exec_code:
                # compile the program, and maps the global func/var/class name to its address
                all_globals_namespace = {}
                # execute the program, map func/var/class to global namespace
                if full:
                    linecache.cache[filename] = (len(program_str), None, program_str.splitlines(True), filename)
                    exec(compile(program_str, filename, 'exec'), all_globals_namespace)
                else:
                    exec(program_str, all_globals_namespace)
                # get the pointer of the entry function(s) / class(es)
                if len(entries) == 1:
                    program_callable = all_globals_namespace[entries[0]]
                else:
                    program_callable = tuple(all_globals_namespace[name] for name in entries)
            else:
                program_callable = None

            # get evaluate result
            res = self._evaluator.evaluate_program(program_str, program_callable, **kwargs)
            if full and not isinstance(res, EvalResult):
                res = EvalResult(score=res)
            return res
        except Exception as e:
            if self._debug_mode:
                print("DEBUG: Exception occurred in evaluate_program:")
                traceback.print_exc()  # Print the complete traceback when debugging.
            if not full:
                return None
            lines = traceback.format_exc().splitlines()
            # drop the evaluator-internal frames before the first candidate frame
            first = next((i for i, l in enumerate(lines) if filename in l), 1)
            lines = [l.replace(filename, '<candidate>') for l in lines[:1] + lines[first:]]
            return EvalResult(feedback=_short('\n'.join(lines)))
        finally:
            linecache.cache.pop(filename, None)
