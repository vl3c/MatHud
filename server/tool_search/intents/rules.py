"""The scoring rules that tell tools with similar words apart, in the order they run.

The order is behaviour: some rules read or drop scores that earlier ones gave, and the last
four compare their tools with the leading one.
"""

from __future__ import annotations

from typing import Callable, Tuple

from server.tool_search.query import SearchQuery
from server.tool_search.scores import Scores
from server.tool_search.intents.algebra import (
    boost_expand_and_factor,
    boost_linear_algebra,
    boost_partial_fractions,
    boost_simplify,
)
from server.tool_search.intents.areas import boost_areas
from server.tool_search.intents.calculus import (
    boost_closed_form_sums,
    boost_derivatives_and_integrals,
    boost_limits,
    boost_taylor_polynomials,
)
from server.tool_search.intents.canvas import (
    boost_canvas_tools,
    boost_coordinate_system,
    boost_labels,
    boost_undo_and_redo,
)
from server.tool_search.intents.conversions import boost_conversions
from server.tool_search.intents.curve_length import boost_curve_length
from server.tool_search.intents.data import boost_data_plots, boost_descriptive_statistics, boost_regression
from server.tool_search.intents.dataset_questions import boost_questions_about_data
from server.tool_search.intents.datasets import boost_dataset_tools
from server.tool_search.intents.deletion import boost_deletion
from server.tool_search.intents.distributions import boost_distribution_pictures
from server.tool_search.intents.equations import (
    boost_numeric_solving,
    boost_solving,
    boost_systems_of_equations,
    boost_word_problems,
)
from server.tool_search.intents.evaluation import (
    boost_evaluation,
    boost_exact_answers,
    boost_remainders,
    raise_simplify_beside_leader,
)
from server.tool_search.intents.explanation import lead_with_explanation
from server.tool_search.intents.function_features import (
    boost_function_features,
    boost_intersections,
    boost_tangents_and_normals,
)
from server.tool_search.intents.function_plots import (
    boost_function_graphs,
    boost_parametric_curves,
    boost_piecewise_functions,
)
from server.tool_search.intents.geometry import (
    boost_constructions,
    boost_locus,
    boost_points_on_curves,
    boost_polygons,
    boost_relation_inspection,
)
from server.tool_search.intents.graph_theory import boost_graph_theory
from server.tool_search.intents.implicit_curves import boost_implicit_tools
from server.tool_search.intents.inference import boost_inference_and_distributions
from server.tool_search.intents.parameters import boost_parameter_tools
from server.tool_search.intents.polar_curves import boost_polar_curves
from server.tool_search.intents.sequences import boost_sequence_tools
from server.tool_search.intents.step_checker import boost_step_checker
from server.tool_search.intents.transforms import boost_transforms
from server.tool_search.intents.workspaces import boost_workspaces

IntentRule = Callable[[SearchQuery, Scores], None]

INTENT_RULES: Tuple[IntentRule, ...] = (
    boost_transforms,
    boost_areas,
    boost_distribution_pictures,
    boost_inference_and_distributions,
    boost_sequence_tools,
    boost_data_plots,
    boost_regression,
    boost_descriptive_statistics,
    boost_linear_algebra,
    boost_undo_and_redo,
    boost_tangents_and_normals,
    boost_function_features,
    boost_intersections,
    boost_constructions,
    boost_solving,
    boost_systems_of_equations,
    boost_numeric_solving,
    boost_word_problems,
    boost_derivatives_and_integrals,
    boost_simplify,
    boost_curve_length,
    boost_exact_answers,
    boost_remainders,
    boost_expand_and_factor,
    boost_partial_fractions,
    boost_taylor_polynomials,
    boost_closed_form_sums,
    boost_limits,
    boost_evaluation,
    boost_step_checker,
    boost_conversions,
    boost_polar_curves,
    boost_parametric_curves,
    boost_piecewise_functions,
    boost_function_graphs,
    boost_graph_theory,
    boost_relation_inspection,
    boost_workspaces,
    boost_canvas_tools,
    boost_labels,
    boost_polygons,
    boost_coordinate_system,
    boost_parameter_tools,
    boost_implicit_tools,
    boost_points_on_curves,
    boost_locus,
    boost_dataset_tools,
    boost_questions_about_data,
    raise_simplify_beside_leader,
    boost_deletion,
    lead_with_explanation,
)
