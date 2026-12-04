# SPDX-License-Identifier: BSD-2-Clause
from __future__ import annotations

import re
from typing import Tuple, List, Dict

from .prompt import NSGA2Prompt
from ...base import LLM, SampleTrimmer, Function, Program


class NSGA2Sampler:
    def __init__(self, llm: LLM, template_program: str | Program, *, allow_aux: bool = False):
        self.llm = llm
        self._template_program = template_program
        self._allow_aux = allow_aux

    def get_thought_and_function(self, prompt: str) -> Tuple[str, Function]:
        response = self.llm.draw_sample(prompt)
        thought = self.__class__.trim_thought_from_response(response)
        function = SampleTrimmer.response_to_function(response, self._template_program,
                                                       allow_aux=self._allow_aux)
        return thought, function

    @classmethod
    def trim_thought_from_response(cls, response: str) -> str | None:
        try:
            pattern = r'\{.*?\}'  # Compared with r'\{(.*)\}'
            bracketed_texts = re.findall(pattern, response)
            return bracketed_texts[0]
        except:
            return None
