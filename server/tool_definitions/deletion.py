"""The tool that deletes objects from the canvas."""

from __future__ import annotations

from typing import Any, Dict, List

# API tool search shows the model only the first 147 characters of the description: they name every kind.
DELETION_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "delete_object",
            "description": (
                "Delete (remove) an object by name: point, segment, vector, polygon, angle, circle, arc, ellipse, "
                "label, function, curve, area, graph, plot, slider. One undo step. Deleting a point also deletes the "
                "figures built on it, and deleting a segment the polygons and angles that use it; deleting a figure keeps its points, and the edges other objects still use. "
                "A graph takes the points and edges it created with it, a plot its curve, area and bars. A parameter "
                "(slider) that objects use is refused, and the error names them. To empty the canvas use clear_canvas."
            ),
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "The object's name as the canvas shows it, e.g. A, AB, ABC, f, A(5) or angle_ABC. Name an edge of a graph by its ends, P-Q, or P->Q when it is directed.",
                    },
                    "object_type": {
                        "type": ["string", "null"],
                        "enum": [
                            "point",
                            "segment",
                            "vector",
                            "polygon",
                            "triangle",
                            "quadrilateral",
                            "rectangle",
                            "angle",
                            "circle",
                            "circle_arc",
                            "ellipse",
                            "label",
                            "function",
                            "colored_area",
                            "graph",
                            "plot",
                            "parameter",
                            "dataset",
                            None,
                        ],
                        "description": "What kind of object it is; null only when you do not know. function is any plotted function or curve (piecewise, parametric, polar, implicit, the path of a point), colored_area any shaded area or region, plot any chart, polygon any polygon, dataset a table of data.",
                    },
                },
                "required": ["name", "object_type"],
                "additionalProperties": False,
            },
        },
    },
]
