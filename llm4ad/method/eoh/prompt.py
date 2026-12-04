# SPDX-License-Identifier: BSD-2-Clause
from __future__ import annotations

import copy
from typing import List, Dict

from ...base import *


class EoHPrompt:
    """EoH prompts. `template_function` is the template Function (classic mode) or a
    `BlockCodec` (templates with EVOLVE-BLOCK regions); classic prompts are unchanged."""

    @classmethod
    def _implement(cls, template_function: Function | BlockCodec, parent=None) -> str:
        if isinstance(template_function, BlockCodec):
            # the program shown is the one the answer is applied to (the parent for m1/m2)
            return (f'implement the code blocks of the following Python program:\n'
                    f'```python\n{template_function.view(parent)}```\n{template_function.instructions()}')
        temp_func = copy.deepcopy(template_function)
        temp_func.body = ''
        return f'implement the following Python function:\n{str(temp_func)}'

    @classmethod
    def _parent(cls, indi, template_function):
        return indi if isinstance(template_function, BlockCodec) else None

    @classmethod
    def _single_parent_code(cls, indi, template_function) -> str:
        if isinstance(template_function, BlockCodec):
            return 'Its code is the program below.'
        return f'Code:\n{cls._code(indi, False)}'

    @classmethod
    def _code(cls, indi: Function | Candidate, strip_docstring: bool) -> str:
        if strip_docstring and isinstance(indi, Function):
            indi.docstring = ''
        return str(indi)

    @classmethod
    def create_instruct_prompt(cls, prompt: str) -> List[Dict]:
        content = [
            {'role': 'system', 'message': cls.get_system_prompt()},
            {'role': 'user', 'message': prompt}
        ]
        return content

    @classmethod
    def get_system_prompt(cls) -> str:
        return ''

    @classmethod
    def get_prompt_i1(cls, task_prompt: str, template_function: Function | BlockCodec):
        # create prompt content
        prompt_content = f'''{task_prompt}
1. First, describe your new algorithm and main steps in one sentence. The description must be inside within boxed {{}}. 
2. Next, {cls._implement(template_function)}
Do not give additional explanations.'''
        return prompt_content

    @classmethod
    def get_prompt_e1(cls, task_prompt: str, indivs: List[Function], template_function: Function | BlockCodec):
        for indi in indivs:
            assert hasattr(indi, 'algorithm')
        # create prompt content for all individuals
        indivs_prompt = ''
        for i, indi in enumerate(indivs):
            indivs_prompt += f'No. {i + 1} algorithm and the corresponding code are:\n{indi.algorithm}\n{cls._code(indi, True)}'
        # create prmpt content
        prompt_content = f'''{task_prompt}
I have {len(indivs)} existing algorithms with their codes as follows:
{indivs_prompt}
Please help me create a new algorithm that has a totally different form from the given ones. 
1. First, describe your new algorithm and main steps in one sentence. The description must be inside within boxed {{}}.
2. Next, {cls._implement(template_function)}
Do not give additional explanations.'''
        return prompt_content

    @classmethod
    def get_prompt_e2(cls, task_prompt: str, indivs: List[Function], template_function: Function | BlockCodec):
        for indi in indivs:
            assert hasattr(indi, 'algorithm')

        # create prompt content for all individuals
        indivs_prompt = ''
        for i, indi in enumerate(indivs):
            indivs_prompt += f'No. {i + 1} algorithm and the corresponding code are:\n{indi.algorithm}\n{cls._code(indi, True)}'
        # create prmpt content
        prompt_content = f'''{task_prompt}
I have {len(indivs)} existing algorithms with their codes as follows:
{indivs_prompt}
Please help me create a new algorithm that has a totally different form from the given ones but can be motivated from them.
1. Firstly, identify the common backbone idea in the provided algorithms. 
2. Secondly, based on the backbone idea describe your new algorithm in one sentence. The description must be inside within boxed {{}}.
3. Thirdly, {cls._implement(template_function)}
Do not give additional explanations.'''
        return prompt_content

    @classmethod
    def get_prompt_m1(cls, task_prompt: str, indi: Function, template_function: Function | BlockCodec):
        assert hasattr(indi, 'algorithm')

        # create prmpt content
        prompt_content = f'''{task_prompt}
I have one algorithm with its code as follows. Algorithm description:
{indi.algorithm}
{cls._single_parent_code(indi, template_function)}
Please assist me in creating a new algorithm that has a different form but can be a modified version of the algorithm provided.
1. First, describe your new algorithm and main steps in one sentence. The description must be inside within boxed {{}}.
2. Next, {cls._implement(template_function, cls._parent(indi, template_function))}
Do not give additional explanations.'''
        return prompt_content

    @classmethod
    def get_prompt_m2(cls, task_prompt: str, indi: Function, template_function: Function | BlockCodec):
        assert hasattr(indi, 'algorithm')
        # create prmpt content
        prompt_content = f'''{task_prompt}
I have one algorithm with its code as follows. Algorithm description:
{indi.algorithm}
{cls._single_parent_code(indi, template_function)}
Please identify the main algorithm parameters and assist me in creating a new algorithm that has a different parameter settings of the score function provided.
1. First, describe your new algorithm and main steps in one sentence. The description must be inside within boxed {{}}.
2. Next, {cls._implement(template_function, cls._parent(indi, template_function))}
Do not give additional explanations.'''
        return prompt_content
