"""Tools that plot distributions, data and sequences, and delete plots."""

from __future__ import annotations

from typing import Any, Dict, List

from server.tool_definitions.distribution_schema import distribution_params_schema, distribution_type_schema

PLOT_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "plot_distribution",
            "description": "Plots a probability distribution on the canvas and reports the probability of the shaded range (shaded_probability, shaded_range). Continuous distributions (normal, uniform, exponential, t, chi_squared, f): representation 'continuous' draws the density curve and shades the area under it over shade_bounds; 'discrete' draws bar_count bars as tall as the density. Discrete distributions (binomial, poisson, geometric) always draw one bar per value k, as tall as P(X = k), and shading highlights the bars of the values in shade_bounds (the others are gray). The curve or bars cover plot_bounds clipped to the distribution's support. For a probability without a picture use compute_distribution. Creates a tracked plot composite for reliable deletion.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional plot name. If null, a name will be generated.",
                    },
                    "representation": {
                        "type": "string",
                        "enum": ["continuous", "discrete"],
                        "description": "Plot representation. 'continuous' draws a smooth curve. 'discrete' draws bars (rectangles). Discrete distributions are always drawn as bars.",
                    },
                    "distribution_type": distribution_type_schema("plot"),
                    "distribution_params": distribution_params_schema(),
                    "plot_bounds": {
                        "type": ["object", "null"],
                        "description": "Optional drawing range (x values). If null, or either side is null, that side defaults to the distribution's main range (normal: mean +/- 4*sigma; binomial: about mean +/- 5 sd within 0..n), widened to take in shade_bounds. Clipped to the support; for a discrete distribution, the whole values inside get a bar (at most 500).",
                        "properties": {
                            "left_bound": {
                                "type": ["number", "null"],
                                "description": "Optional left end of the drawing range. Null: the distribution's default.",
                            },
                            "right_bound": {
                                "type": ["number", "null"],
                                "description": "Optional right end of the drawing range. Null: the distribution's default.",
                            },
                        },
                        "required": ["left_bound", "right_bound"],
                        "additionalProperties": False,
                    },
                    "shade_bounds": {
                        "type": ["object", "null"],
                        "description": "Optional range to shade, giving shaded_probability = P(left_bound <= X <= right_bound). A null side is open (P(X >= a) has a null right_bound). If the whole object is null: a continuous curve is shaded over its drawing range and bars are not highlighted. For a discrete distribution the whole values inside count, both ends included: P(X < 5) is right_bound 4, P(X > 2) is left_bound 3.",
                        "properties": {
                            "left_bound": {
                                "type": ["number", "null"],
                                "description": "Left end of the shaded range; null for no lower end.",
                            },
                            "right_bound": {
                                "type": ["number", "null"],
                                "description": "Right end of the shaded range; null for no upper end.",
                            },
                        },
                        "required": ["left_bound", "right_bound"],
                        "additionalProperties": False,
                    },
                    "curve_color": {"type": ["string", "null"], "description": "Optional color for the plotted curve."},
                    "fill_color": {
                        "type": ["string", "null"],
                        "description": "Optional fill color for the area under the curve. Defaults to the standard area fill color.",
                    },
                    "fill_opacity": {
                        "type": ["number", "null"],
                        "description": "Optional fill opacity (0 to 1). Defaults to the standard area opacity.",
                    },
                    "bar_count": {
                        "type": ["number", "null"],
                        "description": "Continuous distributions drawn as bars only: number of bars across the drawing range, a whole number from 1 to 500. If null, 24 is used. Ignored for discrete distributions (one bar per value).",
                    },
                },
                "required": [
                    "name",
                    "representation",
                    "distribution_type",
                    "distribution_params",
                    "plot_bounds",
                    "shade_bounds",
                    "curve_color",
                    "fill_color",
                    "fill_opacity",
                    "bar_count",
                ],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plot_bars",
            "description": "Plots a bar chart from tabular data (values with labels). Creates a tracked plot composite for reliable deletion.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional plot name. If null, a name will be generated.",
                    },
                    "values": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "Bar heights (math-space units), finite numbers; a zero value draws a zero-height bar that keeps its labels. Must have at least one entry.",
                    },
                    "labels_below": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Label under each bar. Must have one label per value.",
                    },
                    "labels_above": {
                        "type": ["array", "null"],
                        "items": {"type": "string"},
                        "description": "Optional label above each bar (for example, formatted values). If provided, must have one label per value.",
                    },
                    "bar_spacing": {
                        "type": ["number", "null"],
                        "description": "Optional spacing between bars in math-space units. Defaults to 0.2.",
                    },
                    "bar_width": {
                        "type": ["number", "null"],
                        "description": "Optional bar width in math-space units. Defaults to 1.0.",
                    },
                    "stroke_color": {"type": ["string", "null"], "description": "Optional stroke color for each bar."},
                    "fill_color": {"type": ["string", "null"], "description": "Optional fill color for each bar."},
                    "fill_opacity": {"type": ["number", "null"], "description": "Optional fill opacity (0 to 1)."},
                    "x_start": {
                        "type": ["number", "null"],
                        "description": "Optional left x coordinate for the first bar. Defaults to 0.",
                    },
                    "y_base": {
                        "type": ["number", "null"],
                        "description": "Optional baseline y coordinate for bars. Defaults to 0.",
                    },
                },
                "required": [
                    "name",
                    "values",
                    "labels_below",
                    "labels_above",
                    "bar_spacing",
                    "bar_width",
                    "stroke_color",
                    "fill_color",
                    "fill_opacity",
                    "x_start",
                    "y_base",
                ],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plot_histogram",
            "description": "Draws a histogram of raw data values: the values are counted into equal-width bins and each bin is drawn as a bar standing on y = 0 (for counts already grouped into categories, use plot_bars). Bins are [a, b), as on a graphing calculator: a value on an edge belongs to the bin it starts (only the right end of the last of a fixed number of bins counts in that bin). Give any of bin_start, bin_width and bin_count; missing ones come from the data: Sturges' rule (ceil(log2 n) + 1 bins) with a round width (1, 2, 2.5 or 5 times a power of ten), the start a multiple of the width at or below the smallest value, and enough bins to hold the largest value. For calculator-style bins (Xmin, Xscl) give bin_start and bin_width. At most 1000 values and 200 bins. Bar heights are in y units on the canvas's single scale (count, or density = count / (n * bin_width) for overlaying plot_distribution). Returns plot_name, n, bin_start, bin_width, bin_count, edges (bin_count + 1 numbers), counts, heights (density only), and excluded_count with a note when fixed bins leave values out. Delete it with delete_plot.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional plot name. If null, 'histogram' (with a number when taken) is used.",
                    },
                    "data": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "The raw values, finite numbers, 1 to 1000 of them; each value counts once (not a frequency table).",
                    },
                    "bin_start": {
                        "type": ["number", "null"],
                        "description": "Left edge of the first bin. Null: a multiple of the bin width at or below the smallest value (the smallest value itself when only bin_count is given). Values below it are not counted.",
                    },
                    "bin_width": {
                        "type": ["number", "null"],
                        "description": "Width of every bin, > 0. Null: from bin_count, or a round width from Sturges' rule.",
                    },
                    "bin_count": {
                        "type": ["integer", "null"],
                        "description": "Number of bins, 1 to 200. Null: enough bins to reach the largest value. With bin_width also given the bins are fixed and values beyond them are not counted.",
                    },
                    "normalize": {
                        "type": ["string", "null"],
                        "enum": ["count", "density", None],
                        "description": "Bar height: 'count' (default when null) or 'density' (count / (n * bin_width), so the bars' area is 1 when every value falls in a bin and a normal curve from plot_distribution overlays them).",
                    },
                    "color": {
                        "type": ["string", "null"],
                        "description": "Optional bar fill color. Defaults to light blue; bars are always outlined.",
                    },
                    "fill_opacity": {
                        "type": ["number", "null"],
                        "description": "Optional bar fill opacity, 0 to 1. Defaults to 0.6.",
                    },
                },
                "required": [
                    "name",
                    "data",
                    "bin_start",
                    "bin_width",
                    "bin_count",
                    "normalize",
                    "color",
                    "fill_opacity",
                ],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plot_box",
            "description": "Draws a horizontal box-and-whisker plot of raw data values along the x axis. The quartiles are the same as compute_descriptive_statistics gives (median of each half, the half excluding the median when n is odd). With show_outliers (default), values more than 1.5 * IQR below Q1 or above Q3 are outliers drawn as dots and the whiskers reach the most extreme values inside those fences (a value on a fence is inside); otherwise the whiskers reach the minimum and maximum. At most 1000 values. By default the box is 0.2 times the whisker span tall and is placed below the x axis and below any existing box plot, so box plots of several data sets stack. Returns plot_name, n, min, q1, median, q3, max, iqr, whisker_low, whisker_high, y_position, box_height and, with outliers shown, lower_fence, upper_fence, outlier_count and outliers (the 20 smallest). Delete it with delete_plot.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional plot name. If null, 'box_plot' (with a number when taken) is used.",
                    },
                    "data": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "The raw values, finite numbers, 1 to 1000 of them.",
                    },
                    "y_position": {
                        "type": ["number", "null"],
                        "description": "y of the box's centre line. Null: just below the x axis and below every existing box plot.",
                    },
                    "box_height": {
                        "type": ["number", "null"],
                        "description": "Box height in y units, > 0. Null: 0.2 times the whisker span (1 when all values are equal).",
                    },
                    "show_outliers": {
                        "type": ["boolean", "null"],
                        "description": "Whether to mark values beyond the 1.5 * IQR fences as outliers. Null means true.",
                    },
                    "color": {
                        "type": ["string", "null"],
                        "description": "Optional color of the outline, median, whiskers and outliers. The box fill uses it too, at fill_opacity (light blue when null).",
                    },
                    "fill_opacity": {
                        "type": ["number", "null"],
                        "description": "Optional box fill opacity, 0 to 1. Defaults to 0.3.",
                    },
                },
                "required": ["name", "data", "y_position", "box_height", "show_outliers", "color", "fill_opacity"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plot_scatter",
            "description": "Draws a scatter plot: one dot per (x_data[i], y_data[i]) pair, as a single plot object rather than named points (use create_point for points to build on). At most 1000 pairs. x and y share the canvas's single scale. Returns plot_name, n, x_min, x_max, y_min, y_max and r (Pearson's correlation, null for one pair or a constant list). For a trend line, call fit_regression on the same data with show_points false. Delete it with delete_plot.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional plot name. If null, 'scatter_plot' (with a number when taken) is used.",
                    },
                    "x_data": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "The x values, finite numbers, 1 to 1000 of them.",
                    },
                    "y_data": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "The y values, as many as x_data.",
                    },
                    "color": {
                        "type": ["string", "null"],
                        "description": "Optional dot color. Defaults to the point color.",
                    },
                },
                "required": ["name", "x_data", "y_data", "color"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plot_sequence",
            "description": "Plots a sequence u(n): one dot at (n, u(n)) for each whole n from start to end (at most 1000 terms), as a single plot object, and returns the terms (floating-point numbers). The index is always n. Explicit terms are an expression in n, such as 1/n, (-1)^n/n, 2^n or factorial(n), with initial_terms null. Recursive terms name the previous terms as u(n-1) and u(n-2) (and may use n), such as u(n-1) + u(n-2) with initial_terms [1, 1], or 0.5*u(n-1) + 1 with initial_terms [0]; initial_terms is [u(start)] when only u(n-1) is used, [u(start), u(start+1)] in that order when u(n-2) is. Give u(n) = f(u(n-1)), not u(n+1) = f(u(n)). Use numbers, not parameters (3*u(n-1), not r*u(n-1)). The orbit of an iteration x -> g(x) against n is the recursion g(u(n-1)); its cobweb is plot_cobweb. Returns plot_name, kind, start, end, terms (first_terms and last_terms beyond 50 terms), min, max and trend (increasing, decreasing, constant or neither); undefined terms are left out (undefined_at), and a recursion stops at its first undefined term (stopped_at). For the limit as n goes to infinity call limit; for a sum of terms call evaluate_expression with summation. Delete it with delete_plot.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional plot name. If null, 'sequence' is used ('sequence_1' and so on when that name is in use).",
                    },
                    "expression": {
                        "type": "string",
                        "description": "u(n) in n, or in u(n-1), u(n-2) and n for a recursion, e.g. '1/n' or 'u(n-1) + u(n-2)'. A leading 'u(n) =' is allowed.",
                    },
                    "start": {"type": "integer", "description": "The first index n (a whole number)."},
                    "end": {"type": "integer", "description": "The last index n, at least start."},
                    "initial_terms": {
                        "type": ["array", "null"],
                        "items": {"type": "number"},
                        "description": "For a recursion: [u(start)], or [u(start), u(start+1)] in that order when u(n-2) is used. Null for an explicit u(n).",
                    },
                    "color": {
                        "type": ["string", "null"],
                        "description": "Optional dot color. Defaults to the point color.",
                    },
                },
                "required": ["name", "expression", "start", "end", "initial_terms", "color"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plot_cobweb",
            "description": "Iterates x(k+1) = g(x(k)) from x0 and draws its cobweb (web) diagram: the curve y = g(x), the line y = x, and the path from (x0, 0) up to the curve, across to the line, and so on, as a single plot object. g is an expression in x, such as cos(x) or 3.2*x*(1-x) (plain numbers, like 3.2, in place of parameters). steps: the iterations drawn, 1 to 500 (default 20). Returns plot_name, steps, orbit (x0, x1, ... as drawn; first and last values beyond 50) and behaviour, judged on up to 2000 iterations (iterations gives the count): fixed_point (fixed_point, slope g'(x) at it, stable: true when |slope| < 1), cycle (period, cycle, multiplier, stable), escapes (escaped_at), diverges (steady growth), undefined (g undefined at undefined_input, at iteration undefined_at) or none (pattern: monotone, shrinking or irregular), with a note to report. To plot the orbit against k, use plot_sequence with the recursion g(u(n-1)). Delete it with delete_plot.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional plot name. If null, 'cobweb' is used ('cobweb_1' and so on when that name is in use).",
                    },
                    "function": {
                        "type": "string",
                        "description": "g(x), an expression in x, e.g. 'cos(x)'. A leading 'g(x) =', 'f(x) =' or 'y =' is allowed.",
                    },
                    "x0": {"type": "number", "description": "The starting value x0."},
                    "steps": {
                        "type": ["integer", "null"],
                        "description": "Number of iterations, 1 to 500. Null for 20.",
                    },
                    "color": {
                        "type": ["string", "null"],
                        "description": "Optional color of the web. Defaults to red.",
                    },
                },
                "required": ["name", "function", "x0", "steps", "color"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_plot",
            "description": "Deletes a previously created plot by name (distribution, bar chart, histogram, box plot, scatter plot, sequence or cobweb diagram), including any underlying components (curve and filled area, or derived bars).",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    },
]
