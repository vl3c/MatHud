"""Tools for parametric, polar and implicit curves, and for shading inequalities."""

from __future__ import annotations

from typing import Any, Dict, List

CURVE_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "draw_parametric_function",
            "description": "Plots a parametric curve defined by x(t) and y(t) expressions. Use this for curves that cannot be expressed as y=f(x), such as circles, spirals, Lissajous figures, and other complex shapes. The parameter t ranges from t_min to t_max (default 0 to 2*pi for periodic curves).",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "x_expression": {
                        "type": "string",
                        "description": "Mathematical expression for x as a function of t. Example: 'cos(t)' for a circle, 't*cos(t)' for a spiral. It may read parameters made with set_parameter ('a*cos(t)'); t is always the curve variable.",
                    },
                    "y_expression": {
                        "type": "string",
                        "description": "Mathematical expression for y as a function of t. Example: 'sin(t)' for a circle, 't*sin(t)' for a spiral.",
                    },
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional name or label for the parametric curve. Useful for referencing later.",
                    },
                    "t_min": {"type": ["number", "null"], "description": "Minimum value of parameter t. Default is 0."},
                    "t_max": {
                        "type": ["number", "null"],
                        "description": "Maximum value of parameter t. Default is 2*pi (~6.283) for periodic curves.",
                    },
                    "color": {"type": ["string", "null"], "description": "Optional color for the plotted curve."},
                },
                "required": ["x_expression", "y_expression", "name", "t_min", "t_max", "color"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_parametric_function",
            "description": "Removes the plotted parametric function with the given name from the canvas.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "The name of the parametric function to delete."}
                },
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_parametric_function",
            "description": "Updates editable properties of an existing parametric function (color, t_min, t_max). Provide null for fields to leave them unchanged.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Existing name of the parametric function to edit."},
                    "new_color": {"type": ["string", "null"], "description": "Optional new color for the curve."},
                    "new_t_min": {
                        "type": ["number", "null"],
                        "description": "Optional new minimum value of parameter t.",
                    },
                    "new_t_max": {
                        "type": ["number", "null"],
                        "description": "Optional new maximum value of parameter t.",
                    },
                },
                "required": ["name", "new_color", "new_t_min", "new_t_max"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "draw_polar_function",
            "description": "Plots a polar curve r = f(θ): the points (r*cos(θ), r*sin(θ)) for θ from theta_min to theta_max, in radians, like a graphing calculator's polar mode. Use it for cardioids (1 + cos(θ)), roses (2*sin(3*θ)), limaçons (1 + 2*cos(θ)), spirals (θ or e^(0.1*θ)), lemniscates (sqrt(4*cos(2*θ))), circles (2*cos(θ)) and polar conics (1/(1 - 0.5*cos(θ))). A negative r is plotted on the opposite ray, as on calculators; where r is not real (a square root of a negative) the curve has a gap. The default range is 0 to 2π, which closes most curves; r = cos(p/q*θ) closes only after 2*q*π, so cos(θ/2) and sin(3*θ/2) need 0 to 4π and cos(2*θ/3) needs 0 to 6π, and a spiral needs as many turns as wanted (θ from 0 to 6π is three turns, at most 50π). This only draws the curve; set_coordinate_system with mode 'polar' shows a polar grid. The enclosed area is numeric_integrate of 0.5*r^2 over a θ interval that traces the region exactly once, which is not always the curve's full range: 0 to 2π for a cardioid (for a limaçon with an inner loop, such as 1 + 2*cos(θ), 0 to 2π adds the inner loop's area to the outer region's), 0 to π for the circle 2*cos(θ) and for the rose 2*sin(3*θ) (whose 0 to 2π traces it twice), -π/4 to π/4 for one lobe of the lemniscate sqrt(4*cos(2*θ)) (double it for both). For r^2 = f(θ) give r_expression sqrt(f(θ)); that is the whole curve when f(θ + π) = f(θ), as for cos(2*θ) or sin(2*θ), otherwise also draw -sqrt(f(θ)) for the other half. Polar curves cannot be moved with translate_object; draw a new one instead.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "r_expression": {
                        "type": "string",
                        "description": "Only the right-hand side of r = ..., in θ (or the word theta), with every function in parentheses and products written explicitly: '1 + cos(θ)', '2*sin(3*θ)', 'e^(0.1*θ)', 'sqrt(4*cos(2*θ))' (the lemniscate r^2 = 4cos(2θ)), '2/(1 - cos(θ))'. Write sin(θ)^2, not sin^2θ. No other variable may appear, apart from parameters made with set_parameter ('a*(1 + cos(θ))').",
                    },
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional name for the curve. Null generates one (f_polar, g_polar, ...).",
                    },
                    "theta_min": {
                        "type": ["number", "null"],
                        "description": "Start of the θ range in radians. Null means 0.",
                    },
                    "theta_max": {
                        "type": ["number", "null"],
                        "description": "End of the θ range in radians. Null means theta_min + 2π (2π ~ 6.283 when theta_min is null).",
                    },
                    "color": {"type": ["string", "null"], "description": "Optional color for the curve."},
                },
                "required": ["r_expression", "name", "theta_min", "theta_max", "color"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_polar_function",
            "description": "Removes the polar curve r(θ) with the given name from the canvas.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string", "description": "The name of the polar curve to delete."}},
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_polar_function",
            "description": "Updates editable properties of an existing polar curve r(θ): its color and its θ range (radians, at most 50π long). Provide null for fields to leave them unchanged. To change r(θ) itself, delete the curve and draw a new one.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Existing name of the polar curve to edit."},
                    "new_color": {"type": ["string", "null"], "description": "Optional new color for the curve."},
                    "new_theta_min": {
                        "type": ["number", "null"],
                        "description": "Optional new start of the θ range, in radians.",
                    },
                    "new_theta_max": {
                        "type": ["number", "null"],
                        "description": "Optional new end of the θ range, in radians.",
                    },
                },
                "required": ["name", "new_color", "new_theta_min", "new_theta_max"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "draw_implicit_curve",
            "description": "Draws the curve of an equation in x and y (an implicit curve, as a graphing calculator draws conics and implicit relations): every point (x, y) where the left side equals the right side. Use it for circles (x^2 + y^2 = 25, (x - 1)^2 + (y + 2)^2 = 9), ellipses (x^2/9 + y^2/4 = 1), hyperbolas (x^2 - y^2 = 1, x*y = 4), parabolas opening sideways (x = y^2), vertical lines (x = 3), lines in standard form (2*x + 3*y = 6), cubics such as the folium x^3 + y^3 = 6*x*y and the elliptic curve y^2 = x^3 - x, and any relation that is not a function of x. For y = f(x) prefer draw_function. Write every function with parentheses and every product with *: sin(x), 2*x, x*y, (x + 1)*(y - 1); x^2 means x squared. A fractional power of a negative number is not real (x^(2/3) for x < 0): write cbrt(x) for the real cube root, as in the astroid cbrt(x)^2 + cbrt(y)^2 = 1. Parameters made with set_parameter may appear (x^2 + y^2 = r^2, y^2 = x^3 + a*x + b; create them first), and the curve follows their sliders. The curve is plotted over the visible view and follows pans and zooms; the result says which x and y range of it the view shows. An equation with no real points (x^2 + y^2 = -1) or a single point (x^2 + y^2 = 0) draws nothing. Implicit curves cannot be moved or used by find_intersections, arc_length or tangent lines; for the points where two curves meet use solve_system_of_equations with the equations. To shade where an inequality holds, use shade_inequality.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "equation": {
                        "type": "string",
                        "description": "One equation in x and y with a single '=': 'x^2 + y^2 = 25', 'x^2/9 + y^2/4 = 1', 'y^2 = x^3 - x', 'x = 3', 'sin(x) = cos(y)'. Only x, y and parameters (set_parameter) may appear, with functions such as sin, cos, tan, exp, ln, log (base 10), sqrt, abs, cbrt. Write products with *: x*y, not xy.",
                    },
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional name for the curve. Null generates one (c1, c2, ...).",
                    },
                    "color": {"type": ["string", "null"], "description": "Optional color for the curve."},
                },
                "required": ["equation", "name", "color"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_implicit_curve",
            "description": "Removes the implicit curve (an equation in x and y drawn with draw_implicit_curve) with the given name from the canvas.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string", "description": "The name of the implicit curve to delete."}},
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_implicit_curve",
            "description": "Changes the color of an implicit curve drawn with draw_implicit_curve. To change its equation, delete the curve and draw a new one.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Existing name of the implicit curve to edit."},
                    "new_color": {"type": ["string", "null"], "description": "Optional new color for the curve."},
                },
                "required": ["name", "new_color"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "shade_inequality",
            "description": "Shades the region of the plane where inequalities in x and y hold, like a graphing calculator's inequality graphing: y > 2*x + 1, x^2 + y^2 <= 9, a system such as a linear programming feasible region (x + y <= 10, x >= 0, y >= 0), or regions combined with or (y < -1 or y > 1). The boundary is drawn solid where it belongs to the region (<=, >=) and dashed where it does not (<, >). Combine inequalities with ',' or 'and' (all must hold) and 'or' (one must hold), with parentheses for groups: 'y > x^2 - 2 and (x < 0 or y < 1)'. A chain such as '-1 < x <= 2' or '1 < x + y < 4' has at most two signs, pointing the same way. Write every function with parentheses and every product with *: sin(x), 2*x, x*y; use cbrt(x) for real cube roots of negative x. Where a side is undefined (sqrt(x) for x < 0) the inequality does not hold. Parameters made with set_parameter may appear (y > a*x + b; create them first), and the region follows their sliders. The region is plotted over the visible view and follows pans and zooms; the result gives the share of the view it covers. It is a colored area: delete it with delete_colored_area and change its color or opacity with update_colored_area. For a region bounded by named shapes or functions use create_colored_area or create_region_colored_area; to find the x values where a one-variable inequality holds use solve.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "inequality": {
                        "type": "string",
                        "description": "Inequalities in x and y with <, <=, >, >= (or ≤, ≥), joined by ',', 'and', 'or' and parentheses: 'y > 2*x + 1', 'x^2 + y^2 <= 9', 'x + y <= 10, x >= 0, y >= 0', 'y < -1 or y > 1'. No '=' alone and no '!='; for the curve of an equation use draw_implicit_curve.",
                    },
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional name for the region. Null generates one (R1, R2, ...).",
                    },
                    "color": {
                        "type": ["string", "null"],
                        "description": "Optional fill color (the boundary uses it too).",
                    },
                    "opacity": {
                        "type": ["number", "null"],
                        "description": "Optional fill opacity between 0 and 1. Null means 0.3.",
                    },
                },
                "required": ["inequality", "name", "color", "opacity"],
                "additionalProperties": False,
            },
        },
    },
]
