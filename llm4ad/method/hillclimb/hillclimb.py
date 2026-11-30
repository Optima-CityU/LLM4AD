# SPDX-License-Identifier: BSD-2-Clause
# Module Name: HillClimb
# Last Revision: 2025/2/16
# This file is part of the LLM4AD project (https://github.com/Optima-CityU/llm4ad).
#
# Reference:
#   - Rui Zhang, Fei Liu, Xi Lin, Zhenkun Wang, Zhichao Lu, and Qingfu Zhang.
#       "Understanding the importance of evolutionary search in automated heuristic design with large language models."
#       In International Conference on Parallel Problem Solving from Nature (PPSN), pp. 185-202. 2024.
#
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

from ...base.errors import FatalSearchError
from .._runtime import (_SearchStopped, _SearchThread, _claim_sample, _complete_sample, _is_stopped, _managed_run, _raise_worker_error, _aux_code_enabled)

import concurrent.futures
import threading
import copy
import time
import traceback
from typing import Literal, Optional

from .profiler import HillClimbProfiler
from ...base import *


class HillClimb:
    def __init__(self,
                 llm: LLM,
                 evaluation: Evaluation,
                 profiler: HillClimbProfiler = None,
                 max_sample_nums: Optional[int] = 20,
                 num_samplers: int = 4,
                 num_evaluators: int = 4,
                 *,
                 resume_mode: bool = False,
                 debug_mode: bool = False,
                 multi_thread_or_process_eval: Literal['thread', 'process'] = 'thread',
                 edit_format: str = 'diff',
                 max_edit_retries: int = 2,
                 **kwargs):
        """Hill Climbing Search.
        Args:
            llm             : an instance of 'llm4ad.base.LLM', which provides the way to query LLM.
            evaluation      : an instance of 'llm4ad.base.Evaluator', which defines the way to calculate the score of a generated function.
            profiler        : an instance of 'llm4ad.method.hillclimb.HillClimbProfiler'. If you do not want to use it, you can pass a 'None'.
            max_sample_nums : maximum reserved candidate attempts, including malformed output and failed evaluations; reflection calls are separate.
            num_samplers    : number of independent Samplers in the experiment.
            num_evaluators  : number of independent program Evaluators in the experiment.
            resume_mode     : in resume_mode, hillclimb will not evaluate the template_program, and will skip the init process. TODO: More detailed usage.
            debug_mode      : if set to True, we will print detailed information.
            multi_thread_or_process_eval: use 'concurrent.futures.ThreadPoolExecutor' or 'concurrent.futures.ProcessPoolExecutor' for the usage of
                multi-core CPU while evaluation. Please note that both settings can leverage multi-core CPU. As a result on my personal computer (Mac OS, Intel chip),
                setting this parameter to 'process' will faster than 'thread'. However, I do not sure if this happens on all platform so I set the default to 'thread'.
                Please note that there is one case that cannot utilize multi-core CPU: if you set 'safe_evaluate' argument in 'evaluator' to 'False',
                and you set this argument to 'thread'.
            edit_format     : templates with EVOLVE-BLOCK regions only: 'diff' (SEARCH/REPLACE) or 'blocks'.
            max_edit_retries: templates with EVOLVE-BLOCK regions only: how often an answer that cannot be applied
                              is sent back to the LLM with the error (counts as one sample attempt).
            **kwargs        : some args pass to 'llm4ad.base.SecureEvaluator'. Such as 'fork_proc'.
        """
        # arguments and keywords
        self._template_program_str = evaluation.template_program
        self._task_description_str = evaluation.task_description
        # templates with EVOLVE-BLOCK regions evolve `Candidate`s through a codec
        self._codec = BlockCodec.for_evaluation(evaluation, edit_format=edit_format, max_retries=max_edit_retries)
        self._allow_aux = self._codec is None and _aux_code_enabled(evaluation, 'HillClimb')
        self._max_sample_nums = max_sample_nums
        self._num_samplers = num_samplers
        self._num_evaluators = num_evaluators
        self._debug_mode = debug_mode
        self._resume_mode = resume_mode

        # function to be evolved (the codec plays this role for block templates)
        if self._codec is None:
            self._function_to_evolve: Function = TextFunctionProgramConverter.text_to_function(self._template_program_str)
            self._function_to_evolve_name: str = self._function_to_evolve.name
            self._template_program: Program = TextFunctionProgramConverter.text_to_program(self._template_program_str)
        else:
            self._function_to_evolve = self._codec
            self._function_to_evolve_name = None
            self._template_program = None

        # sampler and evaluator
        self._sampler = SampleTrimmer(llm, trim=not self._allow_aux)
        llm.debug_mode = debug_mode
        self._evaluator = SecureEvaluator(evaluation, debug_mode=debug_mode, **kwargs)
        self._profiler = profiler

        # statistics
        self._tot_sample_nums = 0
        self._best_lock = threading.Lock()
        # set to the template function at the beginning
        self._best_function_found = self._codec.seed() if self._codec is not None else self._function_to_evolve

        # multi-thread executor for evaluation
        assert multi_thread_or_process_eval in ['thread', 'process']
        if multi_thread_or_process_eval == 'thread':
            self._evaluation_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=self._num_evaluators
            )
        else:
            self._evaluation_executor = concurrent.futures.ProcessPoolExecutor(
                max_workers=self._num_evaluators
            )

        # threads for sampling
        self._sampler_threads = [
            _SearchThread(owner=self, target=self._sample_evaluate_register) for _ in range(self._num_samplers)
        ]

        # pass parameters to profiler
        if profiler is not None:
            self._profiler.record_parameters(llm, evaluation, self)  # ZL: necessary

    def _init(self):
        if self._codec is not None:
            seed = self._best_function_found
            program = self._codec.to_program(seed)
            result = self._evaluator.evaluate_full(program)
            if result.score is None:
                raise RuntimeError(f'The score of the template program must not be "None".\n{result.feedback or ""}')
            seed.score, seed.evaluate_time, seed.feedback = result.score, result.evaluate_time, result.feedback
            if self._profiler:
                self._profiler.register_function(seed, program=program)
            return
        # evaluate the template program, make sure the score of which is not 'None'
        score, eval_time = self._evaluator.evaluate_program_record_time(program=self._template_program)
        if score is None:
            raise RuntimeError('The score of the template function must not be "None".')
        self._best_function_found.score = score

        # register the template program to the program database
        if self._profiler:
            self._function_to_evolve.score = score
            self._function_to_evolve.evaluate_time = eval_time
            self._profiler.register_function(self._function_to_evolve, program=str(self._template_program))

    def _get_prompt(self) -> str:
        if self._codec is not None:
            best = self._best_function_found
            task = f'{self._task_description_str}\n\n' if self._task_description_str else ''
            return (f'{task}The current best program (score: {best.score}) is:\n'
                    f'```python\n{self._codec.view(best)}```\n'
                    f'Improve it to obtain a higher score.\n{self._codec.instructions()}')
        template = TextFunctionProgramConverter.function_to_program(self._best_function_found, self._template_program)
        template.functions[0].name += '_v0'
        func_to_be_complete = copy.deepcopy(self._function_to_evolve)
        func_to_be_complete.name = self._function_to_evolve_name + '_v1'
        func_to_be_complete.docstring = f'    """Improved version of \'{self._function_to_evolve_name}_v0\'."""'
        func_to_be_complete.body = ''
        return '\n'.join([str(template), str(func_to_be_complete)])

    # def _sample_evaluate_register(self):
    #     while (self._max_sample_nums is None) or (self._tot_sample_nums < self._max_sample_nums):
    #         try:
    #             # do sample
    #             prompt_content = self._get_prompt()
    #             draw_sample_start = time.time()
    #             sampled_funcs = self._sampler.draw_samples([prompt_content])
    #             draw_sample_times = time.time() - draw_sample_start
    #             avg_time_for_each_sample = draw_sample_times / len(sampled_funcs)
    #
    #             # convert to program instance
    #             programs_to_be_eval = []
    #             for func in sampled_funcs:
    #                 program = SampleTrimmer.sample_to_program(func, self._template_program)
    #                 # if sample to program success
    #                 if program is not None:
    #                     programs_to_be_eval.append(program)
    #
    #             # submit tasks to the thread pool and evaluate
    #             futures = []
    #             for program in programs_to_be_eval:
    #                 future = self._evaluation_executor.submit(self._evaluator.evaluate_program_record_time, program)
    #                 futures.append(future)
    #             # get evaluate scores and evaluate times
    #             scores_times = [f.result() for f in futures]
    #             scores, times = [i[0] for i in scores_times], [i[1] for i in scores_times]
    #
    #             # update register to program database
    #             for program, score, eval_time in zip(programs_to_be_eval, scores, times):
    #                 # convert to Function instance
    #                 function = TextFunctionProgramConverter.program_to_function(program)
    #                 # check if the function has converted to Function instance successfully
    #                 if function is None:
    #                     continue
    #                 function.score = score
    #                 function.evaluate_time = eval_time
    #                 function.sample_time = avg_time_for_each_sample
    #                 # update best function found
    #                 if score is not None and score > self._best_function_found.score:
    #                     self._best_function_found = function
    #                 # register to profiler
    #                 if self._profiler:
    #                     self._profiler.register_function(function)
    #                 # update
    #                 self._tot_sample_nums += 1
    #         except KeyboardInterrupt:
    #             break
    #         except Exception as e:
    #             if self._debug_mode:
    #                 traceback.print_exc()
    #                 exit()
    #             continue
    #
    #     # shutdown evaluation_executor
    #     try:
    #         self._evaluation_executor.shutdown(cancel_futures=True)
    #     except:
    #         pass

    def _sample_evaluate_register(self):
        while not _is_stopped(self) and ((self._max_sample_nums is None) or (self._tot_sample_nums < self._max_sample_nums)):
            try:
                # do sample
                prompt_content = self._get_prompt()
                if self._codec is not None:
                    self._sample_evaluate_register_blocks(prompt_content)
                    continue
                draw_sample_start = time.time()
                _claim_sample(self)
                try:
                    sampled_func = self._sampler.draw_sample(prompt_content)
                finally:
                    _complete_sample(self)
                draw_sample_time = time.time() - draw_sample_start

                # convert samples to program instances
                if self._allow_aux:
                    function = SampleTrimmer.sample_to_function_with_aux(sampled_func, self._template_program)
                    program_to_be_eval = None if function is None else \
                        TextFunctionProgramConverter.function_to_program(function, self._template_program)
                else:
                    program_to_be_eval = SampleTrimmer.sample_to_program(sampled_func, self._template_program)
                if program_to_be_eval is None:
                    continue

                # submit tasks to the thread pool and evaluate
                future = self._evaluation_executor.submit(
                    self._evaluator.evaluate_program_record_time, program_to_be_eval
                )

                # get evaluate scores and evaluate times
                score, eval_time = future.result()

                # convert to Function instance
                if not self._allow_aux:
                    function = TextFunctionProgramConverter.program_to_function(program_to_be_eval)

                # check if the function has converted to Function instance successfully
                if function is None:
                    continue
                function.score = score
                function.evaluate_time = eval_time
                function.sample_time = draw_sample_time

                # update best function found
                if score is not None and score > self._best_function_found.score:
                    self._best_function_found = function

                # register to profiler
                if self._profiler:
                    self._profiler.register_function(function, program=str(program_to_be_eval))

                # update

            except KeyboardInterrupt:
                break
            except (FatalSearchError, _SearchStopped):
                raise
            except Exception as e:
                if self._debug_mode:
                    traceback.print_exc()
                    exit()
                continue

        # shutdown evaluation_executor
            pass

    def _sample_evaluate_register_blocks(self, prompt_content):
        """One attempt for templates with EVOLVE-BLOCK regions (the parent is the best program)."""
        parent = self._best_function_found
        _claim_sample(self)
        try:
            candidate, _ = self._codec.sample(self._sampler.llm, prompt_content, parent=parent)
        finally:
            _complete_sample(self)
        if candidate is None:
            return
        program = self._codec.to_program(candidate)
        result = self._evaluation_executor.submit(self._evaluator.evaluate_full, program).result()
        candidate.score, candidate.evaluate_time, candidate.feedback = \
            result.score, result.evaluate_time, result.feedback
        with self._best_lock:
            if candidate.score is not None and candidate.score > self._best_function_found.score:
                self._best_function_found = candidate
        if self._profiler:
            self._profiler.register_function(candidate, program=program)

    @_managed_run
    def run(self):
        if not self._resume_mode:
            # do init
            self._init()

        # start sampling using multiple threads
        for t in self._sampler_threads:
            t.start()

        # join all threads to the main thread
        for t in self._sampler_threads:
            t.join()
        _raise_worker_error(self)
