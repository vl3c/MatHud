"""Tools that compute statistics: regression, distributions, tests, intervals and summaries."""

from __future__ import annotations

from typing import Any, Dict, List

from server.tool_definitions.data_schema import COLUMN, data_schema
from server.tool_definitions.distribution_schema import distribution_params_schema, distribution_type_schema

# Test and interval types of hypothesis_test and confidence_interval, and of chi_squared_test.
INFERENCE_TYPES: List[str] = [
    "z",
    "t",
    "two_sample_z",
    "two_sample_t",
    "paired_t",
    "one_proportion",
    "two_proportion",
]
CHI_SQUARED_TEST_TYPES: List[str] = ["goodness_of_fit", "independence"]


def _inference_sample_schema(which: str) -> Dict[str, Any]:
    """One sample for hypothesis_test and confidence_interval: raw data or summary statistics."""

    def field(kind: Any, description: str) -> Dict[str, Any]:
        return {"type": kind, "description": description}

    first = which == "sample1"
    return {
        "type": ["object", "null"] if not first else "object",
        "description": (
            "The first sample (for paired_t, the first measurement of each pair)."
            if first
            else "The second sample, for two_sample_z, two_sample_t, paired_t (the second measurement of each pair) "
            "and two_proportion. Null for one-sample types."
        )
        + " Give data (raw values), or the summary mean, sd, n; for z types also sigma; for proportions successes "
        "and n. Null every key that is not given.",
        "properties": {
            "data": data_schema(
                f"Raw values, or {COLUMN}. To compare two groups: heights.weight where sex = F here and "
                "heights.weight where sex = M in the other sample. Then mean, sd and n are computed, so send them as null.",
                nullable=True,
            ),
            "mean": field(["number", "null"], "Sample mean x-bar (summary input)."),
            "sd": field(
                ["number", "null"],
                "Sample standard deviation s (Sx, dividing by n - 1) for t types; not the standard error, not the "
                "variance.",
            ),
            "sigma": field(
                ["number", "null"],
                "Known population standard deviation for z types (needed for z, also with data). Null for t types.",
            ),
            "n": field(["number", "null"], "Sample size (summary input), or the number of trials for a proportion."),
            "successes": field(
                ["number", "null"],
                "Proportions only: the count of successes x (p-hat = x/n). Not a percentage: for 45% of 200 send 90; "
                "if p-hat * n is not a whole number, ask the user for the count.",
            ),
        },
        "required": ["data", "mean", "sd", "sigma", "n", "successes"],
        "additionalProperties": False,
    }


def _inference_type_description() -> str:
    return (
        "z: one mean, known population sigma. t: one mean, unknown sigma (also for a list of differences). "
        "two_sample_z: two independent means, known sigmas. two_sample_t: two independent means (pooled false = "
        "Welch). paired_t: two equal-length lists of paired values (before/after on the same subjects); the "
        "differences are sample1 - sample2 (mu_d). "
        "one_proportion, two_proportion: proportions from successes and n."
    )


STATISTICS_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "fit_regression",
            "description": "Fits a regression model to data points and plots the resulting curve. Supported model types: linear (y = mx + b), polynomial (y = a0 + a1*x + ... + an*x^n), exponential (y = a*e^(bx)), logarithmic (y = a + b*ln(x)), power (y = a*x^b), logistic (y = L/(1+e^(-k(x-x0)))), sinusoidal (y = a*sin(bx+c)+d), and custom: a model written in x with named constants (model), e.g. a*exp(-b*x)*cos(c*x) + d, for a shape the fixed types do not cover or when the user names the constants. A custom model makes each constant a parameter (slider) set to the fitted constant (an existing parameter of that name is updated) and plots the model itself, so the curve follows the sliders; one undo step removes it all. Returns the function_name, the fitted expression (for custom, the model with the numbers substituted, to 6 or more significant digits), coefficients (full precision), R-squared, rmse (root of SSE/n, the RMS of the residuals) and residuals (y minus fitted y, in data order; for long data only max_abs_residual), for the linear model r (Pearson correlation, with the slope's sign; null when all y values are equal, while R-squared is then 1), and point_names (every data point in data order). A custom model also returns model, parameters, created_parameters and notes (a constant the data cannot pin down, other constants that match equally well, a curve that swings between the points, a work limit reached, a poor result, x far from 0): pass the notes on to the user. The fixed exponential and power types work on ln(y) like the ExpReg and PwrReg of graphing calculators, while custom minimises the squared residuals of y itself, so results can differ slightly on the same data. To plot residuals, call plot_scatter with x_data and the residuals. A data point on an existing point reuses it; the result then adds reused_point_names (those points) and created_point_names (the points this call added). Use delete_object to remove the curve (and a custom model's created_parameters); to remove the data points, delete the point_names, or when reused_point_names is present only the created_point_names, never the reused ones (they belong to the user's existing drawing).",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional base name for the function and data points. If null, a name will be generated based on model type.",
                    },
                    "x_data": data_schema(
                        "Array of x values (independent variable). Must have at least 2 points (more for polynomial; "
                        "for custom at least as many as the model has constants, at most 1000). Or " + COLUMN + "."
                    ),
                    "y_data": data_schema(
                        "Array of y values (dependent variable). Must have same length as x_data; when x_data names a "
                        "column, a column of the same dataset with the same where."
                    ),
                    "model_type": {
                        "type": "string",
                        "enum": [
                            "linear",
                            "polynomial",
                            "exponential",
                            "logarithmic",
                            "power",
                            "logistic",
                            "sinusoidal",
                            "custom",
                        ],
                        "description": "Type of regression model to fit. Note: exponential and power require positive y values; logarithmic and power require positive x values. custom fits the expression given in model.",
                    },
                    "model": {
                        "type": ["string", "null"],
                        "description": "For model_type custom only, else null: the model as an expression in x with named constants, such as a*exp(-b*x)*cos(c*x) + d, L/(1 + exp(-k*(x - x0))) or Vmax*x/(Km + x). Write every function call with parentheses (exp(-b*x), sin(c*x), ln(x), sqrt(x - h)), every product with * (a*x, never ax; sin(x), never sinx) and powers with ^. A constant is a name of letters, digits and _ starting with a letter (a, k, x0, b_2, Vmax), at most 10 of them; not x, y, e, pi, i or a function name (gamma, sign, ln); lambda is reserved, use k. A leading 'y =' is dropped. A number written in the model stays fixed: a*exp(-0.5*x) fits only a. Rewrite another variable (t) as x. A constant named like an existing parameter fits and updates that parameter; one named like another canvas object (point A) is refused.",
                    },
                    "initial_values": {
                        "type": ["array", "null"],
                        "description": "For model_type custom only, else null: optional starting guesses for some constants, such as [{name: 'b', value: 3}], when the automatic search may miss the fit (several peaks, a rational function, a frequency the user knows roughly). They are only guesses: every constant is still fitted. Usually null.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string", "description": "A constant of the model."},
                                "value": {"type": "number", "description": "Its starting guess."},
                            },
                            "required": ["name", "value"],
                            "additionalProperties": False,
                        },
                    },
                    "update_parameters": {
                        "type": ["boolean", "null"],
                        "description": "For model_type custom only, else null: true lets the fit update existing parameters that other objects read; those objects move with them and are listed in moved_objects. Null refuses such a fit with a hint (name the constants differently, or ask the user before passing true).",
                    },
                    "degree": {
                        "type": ["integer", "null"],
                        "description": "Polynomial degree (required for polynomial model, ignored otherwise). Must be >= 1 and less than the number of data points.",
                    },
                    "plot_bounds": {
                        "type": ["object", "null"],
                        "description": "Optional bounds for plotting the fitted curve. Defaults to data range with 10% padding.",
                        "properties": {
                            "left_bound": {
                                "type": ["number", "null"],
                                "description": "Left bound for plotting. Defaults to min(x_data) - 10% range.",
                            },
                            "right_bound": {
                                "type": ["number", "null"],
                                "description": "Right bound for plotting. Defaults to max(x_data) + 10% range.",
                            },
                        },
                        "required": ["left_bound", "right_bound"],
                        "additionalProperties": False,
                    },
                    "curve_color": {"type": ["string", "null"], "description": "Optional color for the fitted curve."},
                    "show_points": {
                        "type": ["boolean", "null"],
                        "description": "Whether to plot the data points. Defaults to true. Data from a dataset are drawn as one scatter plot (scatter_plot_name).",
                    },
                    "point_color": {
                        "type": ["string", "null"],
                        "description": "Optional color for data points (if show_points is true).",
                    },
                },
                "required": [
                    "name",
                    "x_data",
                    "y_data",
                    "model_type",
                    "degree",
                    "plot_bounds",
                    "curve_color",
                    "show_points",
                    "point_color",
                    "model",
                    "initial_values",
                    "update_parameters",
                ],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compute_distribution",
            "description": "Probabilities, quantiles and moments of a probability distribution, like a calculator's normalcdf, invNorm, tcdf, binompdf or poissoncdf. Always returns mean, variance, standard_deviation and support. With x: for a continuous distribution pdf, P(X <= x) and P(X > x); for a discrete one P(X = x), P(X <= x), P(X < x), P(X >= x) and P(X > x). With left_bound and/or right_bound: P(a <= X <= b), a null side open, and for a discrete distribution also P(a < X < b). With probability: the quantile (inverse cdf, left tail): the x with P(X <= x) = probability, or for a discrete distribution the smallest k with P(X <= k) >= probability. Critical values: right tail alpha is the quantile of 1 - alpha, two-sided is 1 - alpha/2. p-value of a test statistic already computed (z, t or chi-squared with df): left-tailed P(X <= stat) and right-tailed P(X > stat) with x = stat; two-sided for z and t is 2 * P(X > |stat|). For a test from data or summary statistics use hypothesis_test or chi_squared_test. Geometric counts the trials up to and including the first success (1, 2, 3, ...). Numbers are rounded to 12 significant digits. Draws nothing; use plot_distribution to show and shade a distribution.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "distribution_type": distribution_type_schema("use"),
                    "distribution_params": distribution_params_schema(),
                    "x": {
                        "type": ["number", "null"],
                        "description": "A value of X: gives the density (or P(X = x)) and the tails at x. Null if not needed.",
                    },
                    "left_bound": {
                        "type": ["number", "null"],
                        "description": "Left end a of an interval for P(a <= X <= b); null for no lower end.",
                    },
                    "right_bound": {
                        "type": ["number", "null"],
                        "description": "Right end b of an interval for P(a <= X <= b); null for no upper end. Both bounds null: no interval.",
                    },
                    "probability": {
                        "type": ["number", "null"],
                        "description": "A probability strictly between 0 and 1 to invert (left-tail quantile). Null if not needed.",
                    },
                },
                "required": [
                    "distribution_type",
                    "distribution_params",
                    "x",
                    "left_bound",
                    "right_bound",
                    "probability",
                ],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "hypothesis_test",
            "description": "Hypothesis tests of means and proportions, like a calculator's Z-Test, T-Test, 2-SampZTest, 2-SampTTest, 1-PropZTest and 2-PropZTest, plus a paired t test. Returns the hypotheses, the statistic (z or t), df, p_value for the alternative, critical_values at alpha, reject_null (p <= alpha), a one-line conclusion, the estimate, its standard_error and the sample figures; notes warn when the normal approximation may be poor. Give each sample as data (raw values) or as mean, sd and n; z types need the known population sigma; proportions take successes and n (counts). Example: {test_type: 't', sample1: {data: [5.1, 4.9, 5.6], mean: null, sd: null, sigma: null, n: null, successes: null}, sample2: null, hypothesized_value: 5, alternative: 'two_sided', alpha: null, pooled: null}. Not for a regression slope or a correlation (LinRegTTest is not covered; use fit_regression). For chi-squared tests use chi_squared_test; for a p-value of a statistic already known (z = 2.1, t = 1.8 with 15 df) use compute_distribution. Draws nothing; to show the rejection region, plot_distribution with the statistic's distribution (normal with mean 0 and sigma 1, or t with df) and shade beyond the critical value (two-sided: plot once per tail, or shade the middle).",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "test_type": {
                        "type": "string",
                        "enum": list(INFERENCE_TYPES),
                        "description": "The test. " + _inference_type_description(),
                    },
                    "sample1": _inference_sample_schema("sample1"),
                    "sample2": _inference_sample_schema("sample2"),
                    "hypothesized_value": {
                        "type": ["number", "null"],
                        "description": "The value in H0: mu0 for z and t (needed), p0 for one_proportion (needed, between 0 and 1), the difference mu1 - mu2 or mu_d for two_sample and paired types (null = 0). two_proportion tests p1 = p2: null.",
                    },
                    "alternative": {
                        "type": ["string", "null"],
                        "enum": ["two_sided", "less", "greater", None],
                        "description": "H1: two_sided (parameter != value, default), less (<, left-tailed) or greater (>, right-tailed). Two-sample and paired parameters are sample1 minus sample2 (mu1 - mu2, mu_d), so greater means sample1 is larger: for after > before send after as sample1 with greater, or before as sample1 with less.",
                    },
                    "alpha": {
                        "type": ["number", "null"],
                        "description": "Significance level, between 0 and 0.5; null = 0.05. Write 0.01 for 1%.",
                    },
                    "pooled": {
                        "type": ["boolean", "null"],
                        "description": "two_sample_t only: true pools the variances (assumes equal variances); null or false is Welch's test. Null for other types.",
                    },
                },
                "required": [
                    "test_type",
                    "sample1",
                    "sample2",
                    "hypothesized_value",
                    "alternative",
                    "alpha",
                    "pooled",
                ],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "confidence_interval",
            "description": "Confidence intervals of means and proportions, like a calculator's ZInterval, TInterval, 2-SampZInt, 2-SampTInt, 1-PropZInt and 2-PropZInt, plus a paired t interval. Returns the parameter, estimate, standard_error, df, critical_value (z* or t*), margin_of_error and the interval lower to upper; proportion intervals are Wald intervals (as on the TI-84), not clipped to [0, 1], and notes warn when there are fewer than 10 successes or failures. Samples as in hypothesis_test: data (raw values) or mean, sd and n; z types need the known sigma; proportions take successes and n. Draws nothing.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "interval_type": {
                        "type": "string",
                        "enum": list(INFERENCE_TYPES),
                        "description": "The interval. " + _inference_type_description(),
                    },
                    "sample1": _inference_sample_schema("sample1"),
                    "sample2": _inference_sample_schema("sample2"),
                    "confidence_level": {
                        "type": ["number", "null"],
                        "description": "Confidence level between 0 and 1, e.g. 0.95 or 0.99; null = 0.95.",
                    },
                    "pooled": {
                        "type": ["boolean", "null"],
                        "description": "two_sample_t only: true pools the variances; null or false is Welch's interval. Null for other types.",
                    },
                },
                "required": ["interval_type", "sample1", "sample2", "confidence_level", "pooled"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "chi_squared_test",
            "description": "Chi-squared tests, like a calculator's χ²GOF-Test and χ²-Test. goodness_of_fit: observed counts per category against expected counts or probabilities (null = all categories equally likely); df = categories - 1 unless df is given. independence: a contingency table of counts (rows x columns, at least 2 x 2), testing independence or homogeneity, no continuity correction. Returns the statistic, df, p_value (upper tail), critical_value at alpha, reject_null (p <= alpha), a conclusion, the expected counts and each cell's contribution (O - E)^2/E; notes warn when an expected count is below 5. Draws nothing.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "test_type": {
                        "type": "string",
                        "enum": list(CHI_SQUARED_TEST_TYPES),
                        "description": "goodness_of_fit (one list of counts) or independence (a table).",
                    },
                    "observed": data_schema(
                        "goodness_of_fit: observed counts, one per category, e.g. [20, 30, 50]. Null for independence. "
                        "Or a column of a dataset, with a where if needed: count(rolls.face) or a column of text such "
                        "as survey.color counts how often each value comes; dice.frequency takes a column that holds "
                        "the counts already.",
                        nullable=True,
                    ),
                    "expected": {
                        "anyOf": [
                            {"type": "array", "items": {"type": "number"}},
                            {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "category": {
                                            "type": ["string", "number"],
                                            "description": "A value of the column",
                                        },
                                        "value": {"type": "number", "description": "Its count or probability"},
                                    },
                                    "required": ["category", "value"],
                                    "additionalProperties": False,
                                },
                            },
                            {"type": ["string", "null"]},
                        ],
                        "description": "goodness_of_fit: expected counts (summing to the observed total) or probabilities (summing to 1), one per category, e.g. [0.25, 0.25, 0.5]; not percentages. When observed counts a column: [{category: red, value: 0.5}, ...], naming every category, also one that never came. When observed is a column of counts: a list in its order, or a column beside it. Null = equal. Null for independence.",
                    },
                    "table": {
                        "anyOf": [
                            {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                            {"type": ["string", "null"]},
                        ],
                        "description": "independence: the contingency table as rows of counts, e.g. [[10, 20], [30, 40]], or two columns of a dataset whose pairs are counted, one for each row: survey.sex by survey.vote, or survey.sex by survey.vote where age >= 18; a dataset that holds counts already is given as rows of counts. Null for goodness_of_fit.",
                    },
                    "df": {
                        "type": ["number", "null"],
                        "description": "goodness_of_fit: degrees of freedom when parameters were estimated from the data (categories - 1 - estimated parameters); null = categories - 1. independence: null ((rows - 1)(columns - 1)).",
                    },
                    "alpha": {
                        "type": ["number", "null"],
                        "description": "Significance level, between 0 and 0.5; null = 0.05.",
                    },
                },
                "required": ["test_type", "observed", "expected", "table", "df", "alpha"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compute_descriptive_statistics",
            "description": "Statistics of one list or of paired x and y lists: mean, median, sample and population standard deviation, quartiles; correlation r and covariance. For one list (data), returns count, mean, median, mode, sample_standard_deviation and sample_variance (s, Sx, dividing by n - 1: the usual standard deviation of a data sample; null for a single value), population_standard_deviation and population_variance (sigma, dividing by n: the list is the whole population), min, max, q1 and q3 (first and third quartiles), iqr (interquartile range) and range. When the user does not say which standard deviation, report both and name them. Mode is returned as a list of every value with the highest frequency, sorted ascending; it is empty when there are two or more distinct values and all appear equally often (e.g. [1, 2, 3] or [1, 1, 2, 2]), and a single distinct value is the mode however often it appears ([5] and [7, 7, 7] give [5] and [7]). Quartiles use the median-of-halves (exclusive) method. For paired data, pass the x values as data and the y values as y_data; the result then holds count, x and y (the one-list statistics of each), r (Pearson correlation) and r_squared, both null when all x values or all y values are equal, sample_covariance (dividing by n - 1) and population_covariance (dividing by n). When defined, r_squared equals fit_regression's linear R-squared; for constant y the fit reports R-squared 1 where this tool reports null. Use fit_regression for the line itself. Use this for summarizing datasets, finding central tendency and spread, or answering questions about data distributions.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "data": data_schema(
                        "Array of numbers to analyze (the x values when y_data is given). Must contain at least one "
                        f"number. All values must be finite (no Infinity or NaN). Or {COLUMN}; a column of numbers also "
                        "gives the sum, a column of text how often each value comes.",
                        min_items=1,
                    ),
                    "y_data": data_schema(
                        "Optional y values paired with data, as many as data (or a column of the same dataset), for "
                        "two-variable statistics: correlation r and covariance. null for one list.",
                        nullable=True,
                    ),
                    "group_by": {
                        "type": ["string", "null"],
                        "description": "Only when data is a column of a dataset: the name of another column, such as sex, for the statistics of each of its values. null for all rows together.",
                    },
                },
                "required": ["data", "y_data", "group_by"],
                "additionalProperties": False,
            },
        },
    },
]
