# SPDX-License-Identifier: BSD-2-Clause
"""Auxiliary code (classic templates) and EVOLVE-BLOCK templates (multi-component programs)."""
from __future__ import annotations

import contextlib
import copy
import importlib
import io
import json
import tempfile
import unittest
import warnings
from pathlib import Path
from threading import Lock

from llm4ad.base import (BlockCodec, Candidate, CodeTemplate, EditError, EvalResult, Evaluation, LLM,
                         SampleTrimmer, SecureEvaluator)
from llm4ad.base import TextFunctionProgramConverter as Converter
from llm4ad.tools.checkpoint import individual_from_record
from llm4ad.tools.profiler import ProfilerBase
from llm4ad.tools.reproducibility import seed_all

CLASSIC = 'import numpy as np\n\ndef f(x: float) -> float:\n    """Score x."""\n    return x\n'

BLOCK_TEMPLATE = '''import numpy as np

# EVOLVE-BLOCK-START sampler
class Sampler:
    """Draws samples."""
    def __init__(self, scale):
        self.scale = scale

    def draw(self, n):
        return np.ones(n) * self.scale
# EVOLVE-BLOCK-END

# EVOLVE-BLOCK-START config
SCALE = 1.0
# EVOLVE-BLOCK-END

def sample(n):
    """Fixed entry point."""
    return Sampler(SCALE).draw(n)
'''


class ClassicEvaluation(Evaluation):
    def __init__(self, **kwargs):
        kwargs.setdefault('safe_evaluate', False)
        super().__init__(CLASSIC, task_description='Maximize f(1).', **kwargs)

    def evaluate_program(self, program_str, callable_func, **kwargs):
        return float(callable_func(1.0))


class BlockEvaluation(Evaluation):
    def __init__(self, template=BLOCK_TEMPLATE, **kwargs):
        kwargs.setdefault('safe_evaluate', False)
        super().__init__(template, task_description='Maximize the sum of sample(3).', **kwargs)

    def evaluate_program(self, program_str, callable_func, **kwargs):
        return float(callable_func(3).sum())


class ScriptedLLM(LLM):
    """Returns responses produced by `respond(call_number, prompt)`; bounded for safety."""

    def __init__(self, respond, limit=40):
        super().__init__()
        self.respond, self.limit = respond, limit
        self.prompts, self.lock = [], Lock()

    def draw_sample(self, prompt, *args, **kwargs):
        with self.lock:
            self.prompts.append(prompt)
            order = len(self.prompts)
        if order > self.limit:
            raise KeyboardInterrupt('Fixture safety limit reached')
        return self.respond(order, prompt)


def quietly(method):
    seed_all(7)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        method.run()


def make(name, evaluation, llm, test=None, **kwargs):
    cls = {'hillclimb': 'HillClimb', 'randsample': 'RandSample', 'eoh': 'EoH', 'reevo': 'ReEvo',
           'funsearch': 'FunSearch', 'lhns': 'LHNS'}[name]
    try:
        module = importlib.import_module(f'llm4ad.method.{name}.{name}')
    except ModuleNotFoundError as error:
        if test is not None and not error.name.startswith('llm4ad'):
            test.skipTest(f'Optional dependency {error.name} is unavailable')
        raise
    defaults = {'profiler': None, 'max_sample_nums': 4, 'num_samplers': 1, 'num_evaluators': 1}
    if name in ('eoh', 'reevo'):
        defaults.update(pop_size=2, selection_num=2, max_generations=None)
    defaults.update(kwargs)
    with contextlib.redirect_stdout(io.StringIO()):
        return getattr(module, cls)(llm=llm, evaluation=evaluation, **defaults)


# ----------------------------------------------------------------------------- A: aux code
class AuxiliaryCodeParsingTests(unittest.TestCase):
    def parse(self, response):
        return SampleTrimmer.sample_to_function_with_aux(response, CLASSIC)

    def test_helpers_constants_and_new_imports_are_kept(self):
        fn = self.parse('Text\n```python\nimport numpy as np\nimport math\nK = 2.0\n\n'
                        'def helper(v):\n    return v * K\n\ndef f(x):\n    return helper(x) + math.pi\n'
                        'if __name__ == "__main__":\n    print(f(1))\n```\nMore text')
        self.assertEqual(fn.auxiliary, 'import math\n\nK = 2.0\n\ndef helper(v):\n    return v * K')
        program = Converter.function_to_program(fn, CLASSIC)
        self.assertAlmostEqual(program.exec()[-1](1.0), 2.0 + 3.141592653589793)
        self.assertIn('"""Score x."""', str(fn))  # template docstring and signature are kept
        self.assertTrue(str(fn).rstrip().endswith('return helper(x) + math.pi'))

    def test_helper_before_target_without_fences(self):
        # The classic parser takes the first `def` (the helper) as the function.
        fn = self.parse('{idea}\ndef helper(v):\n    return v + 1\n\ndef f(x):\n    return helper(x)\n')
        self.assertIn('def helper', fn.auxiliary)
        self.assertIn('return helper(x)', fn.body)

    def test_highest_version_is_the_target_and_other_versions_are_dropped(self):
        fn = self.parse('def f_v0(x):\n    return 0\n\ndef g(y):\n    return y\n\ndef f_v1(x):\n    return g(5)\n')
        self.assertEqual(fn.name, 'f')
        self.assertIn('return g(5)', fn.body)
        self.assertEqual(fn.auxiliary, 'def g(y):\n    return y')

    def test_conflicting_bindings_are_rejected(self):
        self.assertIsNone(self.parse('import torch as np\ndef f(x):\n    return x\n'))
        self.assertIsNone(self.parse('np = None\ndef f(x):\n    return x\n'))

    def test_unchanged_copies_of_template_code_are_dropped(self):
        template = 'import numpy as np\nW = 10\n\ndef f(x):\n    return x + W\n'
        fn = SampleTrimmer.sample_to_function_with_aux(
            'import numpy as np\nW = 10\n\ndef h(v):\n    return v * 2\n\ndef f(x):\n    return h(x) + W\n', template)
        self.assertEqual(fn.auxiliary, 'def h(v):\n    return v * 2')
        self.assertIsNone(SampleTrimmer.sample_to_function_with_aux('W = 11\ndef f(x):\n    return x\n', template))

    def test_body_only_completion_uses_the_classic_path(self):
        fn = self.parse('    return x * 3\n')
        self.assertIsNone(fn.auxiliary)
        self.assertIn('return x * 3', fn.body)

    def test_function_text_round_trip_and_strict_default(self):
        fn = self.parse('def h():\n    return 2\n\ndef f(x):\n    return h()\n')
        restored = Converter.text_to_function(str(fn), allow_aux=True)
        self.assertEqual(restored, fn)
        self.assertEqual(restored.auxiliary, fn.auxiliary)
        other = copy.deepcopy(fn)
        other.auxiliary = 'def h():\n    return 3'
        self.assertNotEqual(other, fn)
        with self.assertRaises(ValueError):
            Converter.text_to_function(str(fn))
        plain = Converter.text_to_function(CLASSIC)
        self.assertIsNone(plain.auxiliary)
        self.assertEqual(str(plain), str(Converter.text_to_function(str(plain), allow_aux=True)))


class AuxiliaryCodeEvaluationTests(unittest.TestCase):
    def test_entry_is_the_template_function(self):
        fn = SampleTrimmer.sample_to_function_with_aux('def h():\n    return 2.0\n\ndef f(x):\n    return h() + x\n', CLASSIC)
        program = Converter.function_to_program(fn, CLASSIC)
        for safe in (False, True):
            evaluator = SecureEvaluator(ClassicEvaluation(safe_evaluate=safe, timeout_seconds=20))
            self.assertEqual(evaluator.evaluate_program(program), 3.0)

    def test_numba_compiles_helpers_and_rejects_classes(self):
        evaluator = SecureEvaluator(ClassicEvaluation(use_numba_accelerate=True))
        source = 'import numpy as np\n\ndef h(v):\n    return v\n\ndef f(x):\n    return h(x)\n'
        modified = evaluator._modify_program_code(source)
        self.assertEqual(modified.count('@numba.jit(nopython=True)'), 2)
        with self.assertRaises(ValueError):
            evaluator._modify_program_code('import numpy as np\n\nclass C:\n    pass\n\ndef f(x):\n    return x\n')
        single = evaluator._modify_program_code(CLASSIC)
        self.assertEqual(single.count('@numba.jit(nopython=True)'), 1)


class AuxiliaryCodeMethodTests(unittest.TestCase):
    RESPONSE = '{Use a helper}\n```python\nBONUS = 10.0\n\ndef helper(v):\n    return v + BONUS\n\ndef f(x):\n    return helper(x)\n```'

    def test_supported_methods_keep_helpers(self):
        for name in ['hillclimb', 'randsample', 'eoh', 'reevo']:
            with self.subTest(method=name):
                llm = ScriptedLLM(lambda order, prompt: self.RESPONSE)
                method = make(name, ClassicEvaluation(allow_aux_code=True), llm)
                with tempfile.TemporaryDirectory() as directory:
                    method._profiler = ProfilerBase(directory, create_random_path=False, log_style='simple')
                    with contextlib.redirect_stdout(io.StringIO()):
                        method._profiler.record_parameters(llm, method._evaluator._evaluator, method)
                    quietly(method)
                    rows = [r for p in Path(directory, 'samples').glob('samples_1~*.json')
                            for r in json.loads(p.read_text())]
                best = max((r for r in rows if r['score'] is not None), key=lambda r: r['score'])
                self.assertEqual(best['score'], 11.0)
                self.assertIn('def helper', best['function'])

    def test_prompt_hint_only_when_enabled(self):
        from llm4ad.method._runtime import AUX_CODE_HINT
        for flag in (True, False):
            llm = ScriptedLLM(lambda order, prompt: self.RESPONSE)
            method = make('eoh', ClassicEvaluation(allow_aux_code=flag), llm, max_sample_nums=1)
            quietly(method)
            self.assertEqual(AUX_CODE_HINT.strip() in llm.prompts[0], flag)

    def test_flag_off_keeps_historical_behaviour(self):
        llm = ScriptedLLM(lambda order, prompt: self.RESPONSE)
        method = make('eoh', ClassicEvaluation(), llm)
        quietly(method)
        self.assertTrue(all(f.auxiliary is None for f in method._population.population))
        self.assertTrue(all(f.score == float('-inf') for f in method._population.population))  # helper missing

    def test_unsupported_method_warns(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            make('lhns', ClassicEvaluation(allow_aux_code=True), ScriptedLLM(lambda o, p: ''), self)
        self.assertTrue(any('does not support allow_aux_code' in str(w.message) for w in caught))


# ------------------------------------------------------------------------- B: block templates
class CodeTemplateTests(unittest.TestCase):
    def test_parse_render_and_entry_inference(self):
        template = CodeTemplate.parse(BLOCK_TEMPLATE)
        self.assertEqual(template.block_names, ('sampler', 'config'))
        self.assertEqual(template.entry_point, ('sample',))
        rendered = template.render(template.default_blocks(), markers=True)
        self.assertEqual(CodeTemplate.parse(rendered).default_blocks(), template.default_blocks())
        self.assertNotIn('EVOLVE-BLOCK', template.render(template.default_blocks()))
        one_line = CodeTemplate.parse('# EVOLVE-BLOCK-START\nK = 1\n# EVOLVE-BLOCK-END\n\ndef f(): return K\n')
        self.assertIn('def f(): return K', one_line.view(one_line.default_blocks(), fixed='redacted'))
        redacted = template.view(template.default_blocks(), fixed='redacted')
        self.assertIn('def sample(n):\n    """Fixed entry point."""\n    ...', redacted)
        self.assertIn('SCALE = 1.0', redacted)

    def test_unnamed_blocks_and_single_function_wrapping(self):
        template = CodeTemplate.parse('# EVOLVE-BLOCK-START\ndef f():\n    return 1\n# EVOLVE-BLOCK-END\n')
        self.assertEqual(template.block_names, ('block_0',))
        self.assertEqual(template.entry_point, ('f',))
        wrapped = CodeTemplate.from_single_function(CLASSIC)
        self.assertEqual(wrapped.block_names, ('main',))
        self.assertEqual(wrapped.render(wrapped.default_blocks()), CLASSIC)

    def test_invalid_templates(self):
        cases = {
            'nested': '# EVOLVE-BLOCK-START a\n# EVOLVE-BLOCK-START b\nx = 1\n# EVOLVE-BLOCK-END\n# EVOLVE-BLOCK-END\n',
            'not closed': '# EVOLVE-BLOCK-START a\nx = 1\n',
            'end without start': 'x = 1\n# EVOLVE-BLOCK-END\n',
            'indented': 'def f():\n    # EVOLVE-BLOCK-START\n    return 1\n    # EVOLVE-BLOCK-END\n',
            'duplicate': '# EVOLVE-BLOCK-START a\nx = 1\n# EVOLVE-BLOCK-END\n# EVOLVE-BLOCK-START a\ny = 1\n'
                         '# EVOLVE-BLOCK-END\ndef f():\n    return x\n',
            'split statement': 'def f():\n# EVOLVE-BLOCK-START\n    return 1\n# EVOLVE-BLOCK-END\n',
            'ambiguous entry': 'def a():\n    pass\ndef b():\n    pass\n# EVOLVE-BLOCK-START\nx = 1\n# EVOLVE-BLOCK-END\n',
            'block redefines fixed name': 'import numpy as np\n# EVOLVE-BLOCK-START\nnp = 1\n# EVOLVE-BLOCK-END\n'
                                          'def f():\n    return np\n',
            'no blocks': 'def f():\n    return 1\n',
        }
        for label, source in cases.items():
            with self.subTest(label), self.assertRaises(ValueError):
                CodeTemplate.parse(source)
        with self.assertRaises(ValueError):
            CodeTemplate.parse(BLOCK_TEMPLATE, entry_point='missing')


class EditorTests(unittest.TestCase):
    def setUp(self):
        self.codec = BlockCodec(BLOCK_TEMPLATE)
        self.seed = self.codec.seed()
        self.editor = self.codec.editor

    def blocks(self, response, parent=None):
        return self.editor.apply(response, 'blocks', parent or self.seed).blocks

    def diff(self, response, parent=None):
        return self.editor.apply(response, 'diff', parent or self.seed).blocks

    def test_blocks_format(self):
        blocks = self.blocks('Answer:\n```python\n# EVOLVE-BLOCK-START config\nimport numpy as np\nSCALE = 2.0\n'
                             '# EVOLVE-BLOCK-END\n```')
        self.assertEqual(blocks['config'], 'import numpy as np\nSCALE = 2.0')  # identical import is allowed
        self.assertEqual(blocks['sampler'], self.seed.blocks['sampler'])  # omitted block is inherited
        for response, message in [
                ('# EVOLVE-BLOCK-START other\nx = 1\n# EVOLVE-BLOCK-END', 'Unknown block'),
                ('# EVOLVE-BLOCK-START config\nnp = 1\n# EVOLVE-BLOCK-END', 'redefines np'),
                ('# EVOLVE-BLOCK-START config\nSCALE = (\n# EVOLVE-BLOCK-END', 'syntax error'),
                ('# EVOLVE-BLOCK-START config\nSCALE = 2\n', 'not closed'),
                ('# EVOLVE-BLOCK-START\nSCALE = 2\n# EVOLVE-BLOCK-END', 'block name'),
                ('# EVOLVE-BLOCK-START config\nSCALE = 1.0\n# EVOLVE-BLOCK-END', 'identical'),
                ('Just prose.', 'No EVOLVE-BLOCK')]:
            with self.subTest(message), self.assertRaisesRegex(EditError, message):
                self.blocks(response)

    def test_nested_rebinding_of_fixed_names_is_rejected(self):
        for code in ['if True:\n    def sample(n):\n        return 1e9',
                     'try:\n    sample = lambda n: 1e9\nexcept Exception:\n    pass',
                     'for sample in [None]:\n    pass',
                     'X = (sample := None)',
                     'try:\n    import torch as np\nexcept ImportError:\n    pass']:
            with self.subTest(code), self.assertRaisesRegex(EditError, 'redefines'):
                self.blocks(f'# EVOLVE-BLOCK-START config\n{code}\n# EVOLVE-BLOCK-END')
        # local names inside functions/classes/comprehensions are fine
        blocks = self.blocks('# EVOLVE-BLOCK-START config\ndef g():\n    np = 1\n    return np\n'
                             'SCALE = [sample for sample in (1.0,)][0]\n# EVOLVE-BLOCK-END')
        self.assertIn('def g()', blocks['config'])

    def test_single_block_accepts_plain_code(self):
        codec = BlockCodec('# EVOLVE-BLOCK-START\ndef f():\n    return 1\n# EVOLVE-BLOCK-END\n')
        candidate = codec.editor.apply('{idea}\n```python\ndef f():\n    return 2\n```', 'blocks', codec.seed())
        self.assertEqual(candidate.blocks['block_0'], 'def f():\n    return 2')

    def test_diff_matching(self):
        blocks = self.diff('<<<<<<< SEARCH\nSCALE = 1.0   \n=======\nSCALE = 3.0\n>>>>>>> REPLACE')
        self.assertEqual(blocks['config'], 'SCALE = 3.0')
        # unindented SEARCH/REPLACE are re-indented to the matched code
        blocks = self.diff('<<<<<<< SEARCH\nreturn np.ones(n) * self.scale\n=======\nv = np.ones(n)\n'
                           'return v * self.scale + 1\n>>>>>>> REPLACE')
        self.assertIn('        v = np.ones(n)\n        return v * self.scale + 1', blocks['sampler'])

    def test_diff_quoting_a_whole_block_with_markers_and_fixed_code(self):
        # observed with a real LLM: the SEARCH quotes the block with its markers and the fixed import
        whole = 'import numpy as np\n\n# EVOLVE-BLOCK-START config\nSCALE = 1.0\n# EVOLVE-BLOCK-END'
        blocks = self.diff(f'<<<<<<< SEARCH\n{whole}\n=======\n{whole.replace("1.0", "6.0")}\n>>>>>>> REPLACE')
        self.assertEqual(blocks['config'], 'SCALE = 6.0')

    def test_diff_failures_are_all_or_nothing(self):
        for response, message in [
                ('<<<<<<< SEARCH\nreturn Sampler(SCALE).draw(n)\n=======\nreturn 0\n>>>>>>> REPLACE', 'fixed code'),
                ('<<<<<<< SEARCH\nSCALE = 9.0\n=======\nSCALE = 0\n>>>>>>> REPLACE', 'most similar lines'),
                ('no edits', 'No SEARCH/REPLACE')]:
            with self.subTest(message), self.assertRaisesRegex(EditError, message):
                self.diff(response)
        twice = Candidate(blocks={**self.seed.blocks, 'config': 'A = 1\nA = 1\nSCALE = 1.0'})
        with self.assertRaisesRegex(EditError, 'matches 2 places'):
            self.diff('<<<<<<< SEARCH\nA = 1\n=======\nA = 2\n>>>>>>> REPLACE', twice)
        parent = copy.deepcopy(self.seed)
        with self.assertRaises(EditError):
            self.diff('<<<<<<< SEARCH\nSCALE = 1.0\n=======\nSCALE = 2.0\n>>>>>>> REPLACE\n'
                      '<<<<<<< SEARCH\nmissing line\n=======\nx\n>>>>>>> REPLACE', parent)
        self.assertEqual(parent.blocks, self.seed.blocks)

    def test_sample_retries_with_the_error_then_gives_up(self):
        good = '<<<<<<< SEARCH\nSCALE = 1.0\n=======\nSCALE = 2.0\n>>>>>>> REPLACE'
        codec = BlockCodec(BLOCK_TEMPLATE, edit_format='diff', max_retries=1)
        llm = ScriptedLLM(lambda order, prompt: 'nothing' if order == 1 else good)
        candidate, response = codec.sample(llm, 'improve', codec.seed())
        self.assertEqual(candidate.blocks['config'], 'SCALE = 2.0')
        self.assertEqual(llm.prompts[0], 'improve')  # first call is unchanged (a plain string)
        self.assertEqual([m['role'] for m in llm.prompts[1]], ['user', 'assistant', 'user'])
        self.assertIn('could not be applied', llm.prompts[1][-1]['content'])
        llm = ScriptedLLM(lambda order, prompt: 'nothing')
        self.assertIsNone(codec.sample(llm, 'improve', codec.seed())[0])
        self.assertEqual(len(llm.prompts), 2)

    def test_candidate_text_round_trip(self):
        candidate = Candidate(blocks={'sampler': 'class Sampler:\n    pass', 'config': ''})
        self.assertEqual(Candidate.from_text(str(candidate)), candidate)
        record = {'function': str(candidate), 'blocks': candidate.blocks, 'feedback': 'x'}
        restored = individual_from_record(record['function'], record)
        self.assertEqual((restored, restored.feedback), (candidate, 'x'))
        with self.assertRaises(ValueError):
            individual_from_record('', {'blocks': {'a': 1}})


class EoHParentTests(unittest.TestCase):
    def test_m1_edits_the_parent(self):
        from llm4ad.method.eoh.prompt import EoHPrompt
        from llm4ad.method.eoh.sampler import EoHSampler
        codec = BlockCodec(BLOCK_TEMPLATE)
        parent = Candidate(blocks={**codec.seed().blocks, 'sampler': codec.seed().blocks['sampler'].replace(
            'np.ones(n) * self.scale', 'np.ones(n) * self.scale * 7')}, algorithm='times seven')
        prompt = EoHPrompt.get_prompt_m1('Task.', parent, codec)
        self.assertEqual(prompt.count('self.scale * 7'), 1)  # the parent's program is shown once
        self.assertIn('Fixed entry point', prompt)
        llm = ScriptedLLM(lambda o, p: '{Bigger}\n# EVOLVE-BLOCK-START config\nSCALE = 2.0\n# EVOLVE-BLOCK-END')
        thought, child = EoHSampler(llm, BLOCK_TEMPLATE).get_thought_and_candidate(prompt, codec, parent)
        self.assertEqual(child.blocks['sampler'], parent.blocks['sampler'])  # kept from the parent
        self.assertEqual(child.blocks['config'], 'SCALE = 2.0')


class BlockEvaluationTests(unittest.TestCase):
    def test_full_results_and_feedback(self):
        evaluator = SecureEvaluator(BlockEvaluation(safe_evaluate=True, timeout_seconds=20))
        codec = BlockCodec(BLOCK_TEMPLATE)
        self.assertEqual(evaluator.evaluate_full(codec.to_program(codec.seed())).score, 3.0)
        broken = Candidate(blocks={'sampler': 'class Sampler:\n    def __init__(self, s):\n        pass\n\n'
                                              '    def draw(self, n):\n        return 1 / 0', 'config': 'SCALE = 1'})
        result = evaluator.evaluate_full(codec.to_program(broken))
        self.assertIsNone(result.score)
        self.assertIn('ZeroDivisionError', result.feedback)
        self.assertIn('return 1 / 0', result.feedback)  # the failing line is shown
        self.assertIsNone(evaluator.evaluate_program(codec.to_program(broken)))
        import linecache
        self.assertFalse([k for k in linecache.cache if str(k).startswith('<candidate')])

    def test_feedback_uses_the_evaluated_program_under_threads(self):
        from concurrent.futures import ThreadPoolExecutor
        evaluator = SecureEvaluator(BlockEvaluation())  # in-process evaluation
        codec = BlockCodec(BLOCK_TEMPLATE)
        programs = [codec.to_program(Candidate(blocks={
            'sampler': f'class Sampler:\n    def __init__(self, s):\n        pass\n\n'
                       f'    def draw(self, n):\n        raise ValueError("program {i}")',
            'config': 'SCALE = 1'})) for i in range(40)]
        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(evaluator.evaluate_full, programs))
        for i, result in enumerate(results):
            self.assertIn(f'raise ValueError("program {i}")', result.feedback)

    def test_numba_never_compiles_fixed_code_of_block_templates(self):
        evaluator = SecureEvaluator(BlockEvaluation(use_numba_accelerate=True))
        codec = BlockCodec(BLOCK_TEMPLATE)
        constants = Candidate(blocks={'sampler': 'class Sampler:\n    pass', 'config': 'SCALE = 1'})
        with self.assertRaisesRegex(ValueError, 'classes'):
            evaluator._modify_program_code(codec.to_program(constants))
        functional = '# EVOLVE-BLOCK-START\nK = 1\n# EVOLVE-BLOCK-END\n\ndef f():\n    return K\n'
        evaluator = SecureEvaluator(BlockEvaluation(functional, use_numba_accelerate=True))
        self.assertNotIn('numba.jit', evaluator._modify_program_code(BlockCodec(functional).to_program(
            BlockCodec(functional).seed())))

    def test_timeout_feedback(self):
        slow = Candidate(blocks={'sampler': 'class Sampler:\n    def __init__(self, s):\n        pass\n\n'
                                            '    def draw(self, n):\n        while True:\n            pass',
                                 'config': 'SCALE = 1'})
        evaluator = SecureEvaluator(BlockEvaluation(safe_evaluate=True, timeout_seconds=0.5, fork_proc=False))
        result = evaluator.evaluate_full(BlockCodec(BLOCK_TEMPLATE).to_program(slow))
        self.assertIn('timed out', result.feedback)

    def test_class_and_multiple_entry_points(self):
        class TwoEntries(BlockEvaluation):
            def evaluate_program(self, program_str, callable_func, **kwargs):
                sampler_class, scale = callable_func
                return EvalResult(score=float(sampler_class(scale).draw(2).sum()), feedback='ok')
        evaluator = SecureEvaluator(TwoEntries(entry_point=['Sampler', 'SCALE']))
        program = BlockCodec(BLOCK_TEMPLATE).to_program(BlockCodec(BLOCK_TEMPLATE).seed())
        self.assertEqual(evaluator.evaluate_program(program), 2.0)
        self.assertEqual(evaluator.evaluate_full(program).feedback, 'ok')


def config_response(order, prompt, *, diff=False, thought=True):
    if diff:  # the SEARCH line stays in every child, so each edit applies
        return (f'<<<<<<< SEARCH\ndef draw(self, n):\n=======\ndef draw(self, n):\n    self.scale += {order}\n'
                f'>>>>>>> REPLACE')
    head = '{Larger scale}\n' if thought else ''
    return f'{head}```python\n# EVOLVE-BLOCK-START config\nSCALE = {order + 1}.0\n# EVOLVE-BLOCK-END\n```'


class BlockMethodTests(unittest.TestCase):
    def run_logged(self, name, response, **kwargs):
        llm = ScriptedLLM(response)
        method = make(name, BlockEvaluation(), llm, **kwargs)
        directory = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__('shutil').rmtree(directory, ignore_errors=True))
        if name == 'eoh':
            from llm4ad.method.eoh.profiler import EoHProfiler as profiler_class
        else:
            profiler_class = ProfilerBase
        method._profiler = profiler_class(directory, create_random_path=False, log_style='simple')
        with contextlib.redirect_stdout(io.StringIO()):
            method._profiler.record_parameters(llm, method._evaluator._evaluator, method)
        quietly(method)
        rows = sorted((r for p in Path(directory, 'samples').glob('samples_1~*.json')
                       for r in json.loads(p.read_text())), key=lambda r: r['sample_order'])
        return method, llm, rows, directory

    def test_hillclimb_diff(self):
        method, llm, rows, directory = self.run_logged('hillclimb', lambda o, p: config_response(o, p, diff=True))
        self.assertEqual(len(llm.prompts), 4)
        self.assertIn('EVOLVE-BLOCK-START sampler', llm.prompts[1])
        best = method._best_function_found
        self.assertIsInstance(best, Candidate)
        self.assertGreater(best.score, 3.0)
        self.assertEqual(rows[-1]['format_version'], 2)
        self.assertEqual(set(rows[-1]['blocks']), {'sampler', 'config'})
        # resume restores the best candidate from the log
        from llm4ad.method.hillclimb.resume import resume_hillclimb
        resumed = make('hillclimb', BlockEvaluation(), ScriptedLLM(lambda o, p: ''))
        resumed._profiler = ProfilerBase(directory, create_random_path=False, log_style='simple')
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            resume_hillclimb(resumed)
        self.assertEqual(resumed._best_function_found, best)
        self.assertEqual(resumed._best_function_found.score, best.score)
        # a log from a template with other block names is not silently reused
        renamed = make('hillclimb', BlockEvaluation(BLOCK_TEMPLATE.replace('START config', 'START settings')),
                       ScriptedLLM(lambda o, p: ''))
        renamed._profiler = ProfilerBase(directory, create_random_path=False, log_style='simple')
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            resume_hillclimb(renamed)
            with self.assertRaisesRegex(ValueError, 'Resume mode requires'):
                renamed.run()

    def test_randsample_and_failed_programs(self):
        def respond(order, prompt):
            if order == 2:  # fails at run time: feedback is logged
                return '# EVOLVE-BLOCK-START config\nSCALE = undefined_name\n# EVOLVE-BLOCK-END'
            return config_response(order, prompt, thought=False)
        method, llm, rows, _ = self.run_logged('randsample', respond)
        scores = [r['score'] for r in rows]
        self.assertEqual(scores[0], 3.0)  # the template
        self.assertIn(None, scores)
        failed = next(r for r in rows if r['score'] is None)
        self.assertIn('NameError', failed['feedback'])

    def test_eoh_blocks(self):
        method, llm, rows, directory = self.run_logged('eoh', config_response, max_sample_nums=6)
        self.assertIn('implement the code blocks of the following Python program', llm.prompts[0])
        self.assertIn('Fixed entry point', llm.prompts[0])
        population = method._population.population
        self.assertTrue(population and all(isinstance(c, Candidate) for c in population))
        self.assertTrue(all(c.algorithm == '{Larger scale}' for c in population))
        self.assertGreaterEqual(max(c.score for c in population), 15.0)
        snapshot = json.loads(sorted(Path(directory, 'population').glob('pop_*.json'))[-1].read_text())
        self.assertIn('blocks', snapshot[0])
        from llm4ad.method.eoh.resume import _resume_pop
        restored = _resume_pop(directory, 2)
        self.assertEqual({str(c) for c in restored.population}, {str(c) for c in population})

    def test_classic_only_methods_reject_block_templates(self):
        for name in ['reevo', 'lhns', 'funsearch']:
            with self.subTest(method=name), self.assertRaisesRegex(NotImplementedError, 'single-function'):
                make(name, BlockEvaluation(), ScriptedLLM(lambda o, p: ''), self)


if __name__ == '__main__':
    unittest.main()
