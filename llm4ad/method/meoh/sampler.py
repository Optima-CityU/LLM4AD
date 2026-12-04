# SPDX-License-Identifier: BSD-2-Clause
from __future__ import annotations

import re
from typing import Tuple, List, Dict

from .prompt import MEoHPrompt
from ...base import LLM, SampleTrimmer, Function, Program, TextFunctionProgramConverter


class MEoHSampler:
    def __init__(self, llm: LLM, template_program: str | Program, *, allow_aux: bool = False):
        self.llm = llm
        self._template_program = template_program
        self._allow_aux = allow_aux

    def get_thought_and_function(self, prompt: str) -> Tuple[str, Function]:
        response = self.llm.draw_sample(prompt)
        thought = self.__class__.trim_thought_from_response(response)
        if self._allow_aux:
            function = SampleTrimmer.sample_to_function_with_aux(response, self._template_program)
            if function is not None:
                function.entire_code = str(TextFunctionProgramConverter.function_to_program(function, self._template_program))
            return thought, function
        code = SampleTrimmer.trim_preface_of_function(response)
        function = SampleTrimmer.sample_to_function(code, self._template_program)
        if function is not None:
            function.entire_code = str(SampleTrimmer.sample_to_program(code, self._template_program))
        return thought, function

    @classmethod
    def trim_thought_from_response(cls, response: str) -> str | None:
        try:
            pattern = r'\{.*?\}'  # Compared with r'\{(.*)\}'
            bracketed_texts = re.findall(pattern, response)
            return bracketed_texts[0]
        except:
            return None
