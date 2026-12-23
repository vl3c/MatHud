"""
MatHud AI Function Definitions

Comprehensive set of 90+ AI function definitions for mathematical operations and canvas manipulation.
Provides OpenAI tool calling schema for geometric shapes, calculations, transformations, and workspace management.

Categories:
    - Canvas Operations: reset, clear, undo, redo, zoom, coordinate system, grid, canvas state
    - Geometric Shapes: points, segments, vectors, polygons, circles, ellipses, arcs, angles, labels
    - Constructions and Relations: midpoints, bisectors, tangents, circumcircles, relation inspection
    - Mathematical Functions: explicit, parametric and piecewise plots, colored areas, bounded regions
    - Calculations: expressions, algebra, calculus, equation systems, numeric solving and integration
    - Statistics and Graphs: distributions, bar charts, regression, graph generation and analysis
    - Transformations: translate, rotate, reflect, scale, shear geometric objects
    - Workspace Management: save, load, list, delete workspaces
    - Tool Discovery: search_tools

Dependencies:
    - OpenAI Function Calling: Structured function definitions with strict schema validation
    - JSON Schema: Parameter validation and type checking for all function arguments
"""

from __future__ import annotations

from typing import Any, Dict, List

from server.tool_definitions.algebra import ALGEBRA_TOOLS
from server.tool_definitions.angles import ANGLE_TOOLS
from server.tool_definitions.areas import AREA_MEASUREMENT_TOOLS, COLORED_AREA_TOOLS
from server.tool_definitions.calculus import CALCULUS_TOOLS
from server.tool_definitions.canvas import CANVAS_TOOLS
from server.tool_definitions.circles import CIRCLE_TOOLS
from server.tool_definitions.constructions import CONSTRUCTION_TOOLS
from server.tool_definitions.coordinates import COORDINATE_TOOLS
from server.tool_definitions.curves import CURVE_TOOLS
from server.tool_definitions.evaluation import EVALUATION_TOOLS
from server.tool_definitions.functions import FUNCTION_TOOLS
from server.tool_definitions.graphs import GRAPH_TOOLS
from server.tool_definitions.labels import LABEL_TOOLS
from server.tool_definitions.parameters import PARAMETER_TOOLS
from server.tool_definitions.plots import PLOT_TOOLS
from server.tool_definitions.points import POINT_TOOLS
from server.tool_definitions.polygons import POLYGON_TOOLS
from server.tool_definitions.relations import RELATION_TOOLS
from server.tool_definitions.statistics import STATISTICS_TOOLS
from server.tool_definitions.tool_search import TOOL_SEARCH_TOOLS
from server.tool_definitions.transforms import TRANSFORM_TOOLS
from server.tool_definitions.workspaces import WORKSPACE_TOOLS

FunctionDefinition = Dict[str, Any]

# Every tool, in the order providers receive them.
FUNCTIONS: List[FunctionDefinition] = [
    *CANVAS_TOOLS,
    *POINT_TOOLS,
    *POLYGON_TOOLS,
    *CIRCLE_TOOLS,
    *LABEL_TOOLS,
    *FUNCTION_TOOLS,
    *CURVE_TOOLS,
    *PARAMETER_TOOLS,
    *CONSTRUCTION_TOOLS,
    *EVALUATION_TOOLS,
    *CALCULUS_TOOLS,
    *ALGEBRA_TOOLS,
    *TRANSFORM_TOOLS,
    *WORKSPACE_TOOLS,
    *COLORED_AREA_TOOLS,
    *GRAPH_TOOLS,
    *RELATION_TOOLS,
    *PLOT_TOOLS,
    *STATISTICS_TOOLS,
    *ANGLE_TOOLS,
    *AREA_MEASUREMENT_TOOLS,
    *COORDINATE_TOOLS,
    *TOOL_SEARCH_TOOLS,
]
