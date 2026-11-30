# SPDX-License-Identifier: BSD-2-Clause
"""Evolve several components at once with an EVOLVE-BLOCK template.

Only the code between `# EVOLVE-BLOCK-START <name>` and `# EVOLVE-BLOCK-END` may be
changed by the LLM; the fixed `select_next_node` stays the entry point the TSP
evaluator calls. HillClimb, RandSample and EoH support such templates.
"""
import sys

sys.path.append('../../../')  # This is for finding all the modules

from llm4ad.task.optimization.tsp_construct import TSPEvaluation
from llm4ad.tools.llm.llm_api_https import HttpsApi
from llm4ad.tools.profiler import ProfilerBase
from llm4ad.method.hillclimb import HillClimb

TEMPLATE = '''import numpy as np

# EVOLVE-BLOCK-START scoring
DISTANCE_WEIGHT = 1.0


def node_score(current_node, candidate, destination_node, unvisited_nodes, distance_matrix):
    """Score a candidate next node (unvisited_nodes includes it); the lowest score is visited next."""
    return DISTANCE_WEIGHT * distance_matrix[current_node, candidate]
# EVOLVE-BLOCK-END


def select_next_node(current_node, destination_node, unvisited_nodes, distance_matrix):
    """Fixed entry point called by the TSP evaluator."""
    scores = [node_score(current_node, c, destination_node, unvisited_nodes, distance_matrix) for c in unvisited_nodes]
    return unvisited_nodes[int(np.argmin(scores))]
'''


def main():
    llm = HttpsApi(host='xxx',  # your host endpoint, e.g., 'api.openai.com', 'api.deepseek.com'
                   key='sk-xxx',  # your key, e.g., 'sk-abcdefghijklmn'
                   model='xxx',  # your llm, e.g., 'gpt-3.5-turbo'
                   timeout=60)

    task = TSPEvaluation()
    task.template_program = TEMPLATE  # the entry point (select_next_node) is inferred

    method = HillClimb(llm=llm,
                       profiler=ProfilerBase(log_dir='logs/hillclimb_blocks', log_style='complex'),
                       evaluation=task,
                       max_sample_nums=20,
                       num_samplers=1,
                       num_evaluators=1,
                       edit_format='diff',  # SEARCH/REPLACE edits; use 'blocks' to rewrite whole blocks
                       max_edit_retries=2)  # answers that cannot be applied are sent back with the error

    method.run()


if __name__ == '__main__':
    main()
