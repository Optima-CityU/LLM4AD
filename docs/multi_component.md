# Evolving more than one function

By default a task template contains one Python function and the LLM rewrites its
body. Two additions lift this limit.

## Helper code next to the function

Set `allow_aux_code=True` on the evaluation (`Evaluation.__init__` keyword, or
`task.allow_aux_code = True` after construction). The imports, helper functions,
classes and constants the LLM writes next to the function are then kept in
`Function.auxiliary` and placed between the template's own code and the function.

- Statements that would run on import (prints, `if __name__ == ...`, loops) are dropped.
- Imports and statements identical to the template's are removed. A sample that
  redefines a template name (for example `np` bound to another module) is rejected.
- EoH, MEoH, MCTS-AHD, MOEA/D, NSGA-II and ReEvo add one sentence to the task
  description telling the LLM that it may write such helper code.
- With `use_numba_accelerate=True`, helper functions are compiled too; helper classes
  make the sample invalid.
- Supported by EoH, MEoH, MCTS-AHD, MOEA/D, NSGA-II, ReEvo, HillClimb and RandSample.
  FunSearch, LHNS, HSEvo, MLES and PartEvo warn and keep the previous behaviour.

The option is off by default, so earlier results remain comparable.

## Templates with editable blocks

Mark the code the LLM may change with `# EVOLVE-BLOCK-START [name]` and
`# EVOLVE-BLOCK-END` (the same markers as OpenEvolve and ShinkaEvolve). Code outside
the blocks is fixed: it is never taken from LLM answers.

```python
template_program = '''
import numpy as np

# EVOLVE-BLOCK-START sampler
class Sampler:
    def __init__(self, uniform):
        self.uniform = uniform

    def draw(self, n):
        ...
# EVOLVE-BLOCK-END

# EVOLVE-BLOCK-START config
N_BINS = 32
# EVOLVE-BLOCK-END

def sample(n, uniform):          # fixed entry point
    return Sampler(uniform).draw(n)
'''
```

Rules:

- Markers start at column 0, so a block holds complete top-level statements
  (functions, classes, constants, imports). Blocks cannot be nested.
- The entry point is the only function in the fixed code (or the only function of the
  program). Otherwise pass `entry_point='name'`, or a list of names, to the evaluation.
  `evaluate_program` receives the named object (a function or a class) as
  `callable_func`, or a tuple for several names. Existing evaluators need no change.
- A block may not redefine a name of the fixed code (also not inside `if`/`try`), except by
  an identical import.
- For m1/m2, EoH shows and edits the parent program; for i1/e1/e2 it starts from the template.

HillClimb, RandSample and EoH evolve such templates; the other methods raise
`NotImplementedError` for them. Two keyword arguments control the answers:

| Argument | Meaning |
| --- | --- |
| `edit_format='blocks'` | The LLM writes the new content of the blocks it changes; others stay unchanged. Default for EoH and RandSample. |
| `edit_format='diff'` | The LLM writes SEARCH/REPLACE edits. Each SEARCH must match exactly one place in the blocks; if any edit fails, the whole answer is rejected. Default for HillClimb. |
| `max_edit_retries=2` | An answer that cannot be applied is sent back with the reason, at most this many times. All retries count as one sample attempt of `max_sample_nums`. |

`evaluate_program` may return an `EvalResult(score, feedback=..., metrics=...)`
instead of a number. For block templates, failures are recorded with their traceback in
the sample log (`feedback`), and logs store the `blocks` of every sample; resuming
restores them.

See `example/others/multi_component/run_block_template.py` for a TSP example.
