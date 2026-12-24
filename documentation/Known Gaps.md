# Known gaps

Small limits of finished features, found in reviews and left on purpose. Most are refusals, slow cases or unusual wording; the few that can give a wrong answer say so. Planned work is in [`Roadmap.md`](Roadmap.md); fix a gap from this list when it gets in someone's way, and delete its line then. Notes on tool search are about which tool the local search ranks first for a phrase.

## Names of drawings in math tools

- The plot tools do not read other functions (`draw_function` of `f(x) + 1`), `f'(x)` is not computed in place, a piecewise function is only read by `evaluate_expression`, and the plotted range (`left_bound`, `right_bound`) does not limit `f(x)`.
- `solve` ignores a declared hole, `summation('p(n)', ...)` cannot sum a piecewise p, f₁ is not read as f1, a composition in another letter (`g(3u+1)` for u) is refused as a possible product, `f + x^2` without f's argument still reads f as a constant. `solve_system_of_equations` takes sliders typed in a call that names no drawing as unknowns, so `y = x^2-3`, `y = m*x+b` answers "No real solution", and an integral typed with a slider letter (`1/(x^2+a)` from 0 to 1) can come back as 0, SymPy's own error, unchecked because of the letter (both as before). `check_steps` compares sliders as letters, so numbers read off the plotted curve are "not equivalent" to `f(x)`.
- Calls of plotted sequences and polar curves (`u(5)`, `r(θ)`) are not read.
- A system solved with some sliders at their values says so only when it finds no solution.
- `factor f^2 - g^2` with both plotted is refused.

## Checking steps (`check_steps`)

- A removed hole is not noted: `(x^2-1)/(x-1)` to `x+1` is equivalent with no note about x = 1; differences only at integers are not seen (`floor(x)+1` and `ceil(x)` count as equivalent).
- Constants that differ only slightly (`pi/4` against `0.785398`) are undecided without SymPy.
- Equations and inequalities are compared in real numbers only: complex roots and general solutions (`x = pi/6 + 2*pi*n`) are not checked, and lists (`x = 2, 3`), `x = 2 or 3`, `x ∈ [0, 2]`, side computations (`D = 25 - 24`) and `x_1 = 2` are refused with the form to write.
- A formula with several letters is checked for the letter its last step solves for, at up to three sets of sample values of the others. Steps that agree for positive letters and not for negative ones are undecided with the condition to pass, also `(x+k)^2 = 9` to `x + k = 3`; what must not be 0 is named in the notes when it is a letter or the difference of two letters or a number of the steps. A step that is not real for some values of the letters has no note (`y = ln(x^2)` to `y = 2*ln(x)`), nor is one found that fails only far from the sample values. A wrong step that leaves out a letter is undecided unless the letter cancels, since a value may have been put in (`y = x/(x+a)` to `y = 1/(1+a)`), and so is a solved step that is no real number for the samples. Values for which step 1 has no solution are left out, so `sqrt(x+a) = b` to `x = b^2 - a` is equivalent though b < 0 has no solution. Systems of equations and functions written `f(2)` or `f(-x)` are not checked. Formulas with a root, a logarithm or a power take 4 to 7 s in the browser. `A = P*1.05^t` to `t = ln(A/P)/0.05` passes as rounded (ln(1.05) = 0.0488).
- A trig equation without an interval in `given` is compared on one turn each way; a step that keeps one solution of it is then undecided, with the interval to pass.
- Equations with no real solution in either step are "equivalent" with a note, whatever the algebra between them; so are two identities.
- A solution that rounds to the written number counts as rounded, also when the number came from a mistake that small. What only `≈` can settle is undecided: a whole number of two digits for a decimal (`x = 36` for 35.7), zeros at the end that may be rounded places (`6200` for 6170), and several new decimals that are no constant part of the steps before. A number rounded to digits the step before already has (`6.2/2.5 + 1.1` as `2.5 + 1.1`) is called wrong. When one of several rounded numbers matches no part of the steps before, a slip of one unit in its last digit passes. A one-digit whole number for a decimal is wrong without `≈`. After `≈` zeros at the end are rounded places too, so `A ≈ 50°` is accepted for 51°.
- An equation true wherever it is defined can be read wrongly where the numbers over- or underflow or a logarithm meets 0: `e^(ln(x)) = x` to `x > 0` "loses" x = 0, and `ln(e^x) = x` to "all real numbers" is called wrong. A high power times something else (`(x-1)^20*(x-2) = 0`) can take seconds and find no solution.
- Two numbers closer than 1e-7 (relative) are one solution: `ln(x+5) = 20` to `x = e^20` is equivalent, and `|x - 10^7| = 5` to one of its solutions is undecided. A power whose expanded coefficients pass 2^53 (`(x-2000)^5 = -1`) loses its small right side. A double root inside a logarithm is no gap in `ln(x^2-2x+1) < 0`.
- `log` is the logarithm to base 10; a derivation that is right for the natural one is undecided (with a hint to write `ln`), and the solutions of step 1 are still shown for base 10.
- `xy` against `x` and `y` is undecided (with a hint to write `x*y`) rather than read as a product.
- Real cube roots of negatives follow math.js's principal root: `x^(1/3)` has no value for negative x (a step to `cbrt(x)` gets a domain note), and `(-8)^(1/3)` is not `-2`.
- Not read yet: `x|x|`, `∛`, `½` and `log_2(8)` (in equations refused with the form to write).
- A glued-looking name that holds no other variable stays a variable: `solve` answers `profit = revenue - cost` for revenue as main does, and check_steps calls `revenue - cost` and `-(cost - revenue)` equivalent with a note. A name that starts with a function name is a misspelling in check_steps when the steps differ, so `seconds*60` against `61*seconds` is undecided rather than not_equivalent; `costheta` gets the general hint, not `cos(theta)`.
- `misspellings` (`utils/cas/cas_text.py`) takes quadratic time on 3000 bare calls.
- `sign(x) = 1` gives [0] and `floor(x) = 2` gives [2], the same as main.
- The tool search ranks check_steps first for "test whether the data is normally distributed".
- A space between two names inside or after a call (`θ ln(θ)`, `x sin(x)`, `sin(pi x)`) is read by math.js but not by SymPy, so only the numeric check decides; `pi r^2` likewise; `d/dx x^2` is read as the variables d and dx.
- `x/2y` is x/(2y) to math.js and (x/2)*y to SymPy.
- `E` is read as e; check_steps refuses it in an equation.
- `derive` reads `xe^x` as the variable xe to the power x without saying so; only `solve` and `check_steps` refuse it.
- The sampling range is not widened when too few points are defined: without SymPy, `sqrt(x-300)^2` to `x - 300` is undecided.
- A step that overflows at the sample points is reported as "never both defined".
- The worst-case wait is about 12 + 6 s (the budget, then one last SymPy request).
- `pi/4` against `0.78539816` counts as equivalent (relative tolerance 1e-8).
- Values in reasons are printed to 6 significant digits (more only where needed to tell them apart).
- Tool search: "compare two expressions" and "check if x = 2 is a root of x^2 - 4" rank `check_steps` first, "did I simplify A to B correctly?" ranks `simplify` first, and `check_steps` takes rank 2 or 3 on some other math queries. (Units and fractions, "the equivalent of 5 miles in km" and "equivalent fractions of 1/2", keep their own tools.)

## Inequalities (`solve`)

- The end of a domain where the expression is undefined but has a limit can be included, here and in check_steps: 3 in `(x-3)/sqrt(x-3) >= 0`, 0 in `1/ln(x) <= 0`, and a decimal end as 0.5 in `(2x-1)/sqrt(2x-1) < 3`. Powers below 0.1 are read as undefined there: `(x-1)^0.05 >= 0` gives x > 1.
- Isolated points of step functions are missed: `ceil(x) > floor(x)` on [0.5, 3.5] keeps 1, 2 and 3.
- Some ends near 0 come out as tiny numbers: `(exp(x)-1)/x > 1` gives an end of 9.99e-16 instead of 0.
- Two touching roots inside one grid gap give only one root: `abs(x-50)*abs(x-50.3) <= 0` gives {50}.
- Ends at touching roots show more digits than are accurate.
- "No real x" is stated beyond the checked reach of ±10^6.
- `cas_numeric.polynomial_roots` merges close roots and drops a tiny leading coefficient.
- Nested absolute bars `||x|-1|` are misread.
- math.js's domain makes `x^(2/3)` undefined for x < 0.
- The test harness re-implements `InequalitySolver._seeds` instead of calling it.
- An implicit product after a space is refused, in equations too: `x sin(x) > 0`, `sin(pi x) > 0`.
- `5 = 5` says the variable does not appear, where an earlier version said identity.
- The decimal endpoints of `x^2 - 1e6 x + 1 > 0` lose precision through cancellation; the exact form is right.
- A periodic inequality on a long interval is answered on one period: `sin(x) > 0` on [0, 1000].
- High-degree polynomials and `exp(x) - x^100 > 0` take 5 to 8 s, and the call blocks the UI.
- Tool search still misses `solve` for "for what values of x is x^2 - 4 >= 0", and ranks it first for "find out if 2^10 > 10^3".
- `!=` and `and`/`or` between inequalities are refused with a hint.

## Taylor polynomials and partial fractions

- The numeric check cannot see a tiny relative error in a high coefficient (order 10 of e^x with 1/3628801), and leaves flat functions unchecked; SymPy's result is trusted there. For quotients whose math.js values lose precision near the point (`(1-cos(x))/x^2`, `(2^x-1)/x`, `(tan(x)-x)/x^3`) it reads only the steps before that rounding and never refutes after it, so a wrong polynomial there is often left unchecked rather than refuted. A coefficient off by a few percent or less whose error passes through 0 near the point (`sqrt(1+x)` to order 3 with 0.063125 for 1/16) can be passed, since the error just past that zero looks like rounding.
- The error note covers TAYLOR_LOOKAHEAD (3) orders beyond the polynomial: `cos(x^10)` to order 5 says there are no further terms up to x^8.
- Order 10 of a product such as `exp(sin(x))*ln(1+x)` at 0 or `x^x` at 2 takes about 2 s, and of `e^(x*sin(x))` or `e^(x*ln(1+x))` at 0 about 3 s (the derivatives are given up after 2 s for the series); heavier inputs can run out of the 6 s worker time and ask for a lower order.
- A fractional power smooth to the order is refused when it breaks within the lookahead (`x^(7/3)` at 0 to order 2), and `max(x, 0)` away from its corner gets SymPy's generic error (Max has no series); a point outside the domain (`ln(x)` at -1) is called "not smooth", and the refusal names "logarithm" for `ln` too.
- Spelling hints for names such as `arctan`, `arcsin` and glued products (`x e^x`) are the app-wide input pipeline's, not specific to these tools. The ambiguous-division refusal does not see a divisor in abs bars (`1/|x|(x+1)` gets SymPy's reading), `1/sin^(2)(x)` gets the "needs parentheses" hint, and square brackets as grouping (`1/[(x+1)(x+2)]`) get SymPy's error rather than a hint. `sinθ` is refused as one variable (as by `solve`), though `sin θ` is read as sin(θ). `(1+x)^1/3` is read by standard precedence as (1+x)/3 ("Exact") rather than refused with a hint to write `^(1/3)`; the division slash `∕` and a signed divisor (`1/-2x`) skip the ambiguous-division check.
- `x^(1/3)` at a negative point is refused as not smooth (the principal root is complex there); the refusal could suggest `cbrt(x)`. `(1+x)^(1/x)` at 0 past order 6 and at 1 past order 3, `e^(x*cos(x))` at 0 past order 7, `x^sin(x)` at 1, `atan((1+x)/(1-x))` at 0 past order 7, `e^(sqrt(1+x))` at 0 past order 6 and `ln(x+sqrt(1+x^2))` at 1 at order 10 run out of time. At points without a simple closed form the coefficients can be long unsimplified expressions (radicals of the point), and a polynomial longer than the 1000-character CAS input limit cannot be passed on to other CAS tools.
- `expand` with a variable on a ratio with a parameter (`1/(x^2-a^2)`) expands as usual without saying that partial fractions need one variable; "apart 1/(x^2-1)" finds no tool; `(x^2-1)/(x+1)` with a variable is expanded as usual rather than reduced to `x - 1`.
- A function with a parameter (`(1+x)^k`, `e^(a*x)`) is refused for naming another variable; the order must be a number, so the string "3" is refused rather than read as 3.
- `e^2x` is read as `e^2*x` (as by the solve tool), not refused with a hint to write `e^(2x)`.
- Fractions are ordered by their denominators (x, x - 1, x + 1, x - 2), so `1/(t^2-t)` reads `-1/t + 1/(t-1)`; coefficients such as pi in `1/((x-pi)(x+1))` are kept, not refused.
- Without SymPy, `expand` with a variable decides "ratio of polynomials" by math.js's `rationalize`.

## Closed-form sums

- A sum inside a larger expression (`2*summation(...)`) and nested sums are refused rather than evaluated; products have no closed form (`product` is numeric only), and `binomial`/`nCr` terms are not read.
- SymPy gives nan for `1/(16k^2-1)` to Infinity, so there is no closed form, though the sum is 1/2 - pi/8; an unevaluated convergent sum such as `1/(2^k+1)` gets no decimal.
- Infinite sums whose partial sums do not settle geometrically (`sin(k)/k^2`, `1/k^1.1`) are given unchecked; with trig, abs, sign, floor or mod applied to the index SymPy's convergence verdict is not used (it calls `sin(k)/k` divergent), so such a sum without a closed form only says none was found.
- `(k^3+2k)/3^k` to n takes about 4 s of the 6 s worker time; an infinite sum's check adds about 0.3 s per sample set in the browser.
- `1/sqrt(k)` and `1/(k*log(k))` to Infinity say the partial sums do not approach a finite value rather than that they tend to Infinity.
- Local tool search finds no tool for "add up 1 to 100".
- A symbolic lower bound above the upper one (`summation(k, k, 2n, n)`) gives SymPy's Karr value unchecked rather than 0.
- A stated condition can include points where the form is 0/0 (`a*r^(k-1)` from 1 to n at r = 0, `x^k/(k+1)` at x = 0).
- A condition in two symbols (`(x*y)^k`) gives no closed form.
- `1/ln(k)` from 1 (undefined first term) and `1/(k*(k+a))` (undefined only for some a) are worded as divergent or undefined.
- `k^2*x^k` to 1000 takes 5 s, and `x^k` to 100000 and `1/(k^4+1)` to Infinity run out of time.
- `1/k^2` to 10^6 says SymPy found no closed form.
- `binomial`/`nCr` give the validator's raw error.
- `sinx^k` is read as a variable sinx.
- `-1^k/k` is read by precedence as -(1^k)/k with no hint.
- Some forms are not the nicest (`(r-1)^2*(r^4-...)` for `(r-1)^6`).
- A term undefined at an index that depends on n (`1/((k-n)*(k-n-1))` from 1 to 2n) is given unchecked.
- The check samples only the first interval of a union condition.
- `1/((k+a)(k+a+1))` to Infinity gives `1/a` with no condition on a.
- `summation(k^2, j, 1, n)` (an index typo) gives `k^2*n`.
- Maple's `sum(k^2, k=1..n)` gets a bare "Unknown function sum()" error.
- `evaluate_expression`'s `summation` with an Infinity or symbolic bound gives a raw error rather than pointing to `simplify`, and `sin k` in its term is not read.
- `k^10/2^k` to Infinity runs out of time and `1/(9k^2-1)` takes 5 s to find no closed form.
- `summation(ln(k), k, 1, 10)` is given in decimals rather than as `ln(3628800)`.
- Tool search ranks `simplify` first for "interior angles ... formula" and "resistors in series formula" prompts.
- `summation(k^2/k, k, 0, n)` is given unchecked though the k = 0 term is 0/0.
- `evaluate_expression`'s `summation` now refuses some terms main computed (`arcsin`/`arccos`/`arctan`, `k^(1/3)` at negative k, `k%`) and reads `1/2k` as (1/2)*k as main does.
- Simplify refuses rare names `sum_x`, `sum^2`, `prod_1` and `Σ`, and `\prod_{...}` gets the summation hint.
- `tan(k*pi/2)` from 0 to 3 says no closed form rather than undefined.
- `(1+i)^k` sums are not simplified.

## Equations, systems and calculus without a closed form

- With real symbols SymPy integrates `1/(x^2+a)` to 0; the check refuses it, so there is no answer rather than a wrong one. A retry with complex symbols would answer it.
- `sin(x) = a` for x has no answer: SymPy gives no list of roots and the numeric root finder needs numbers.
- `x y = 6` (a space for a product) is refused as invalid syntax in systems; `x*y` works.
- `solve_system_of_equations` answers a single equation in x as the crossing of its two sides, so `sqrt(x+2) = x` gives `x = 2, y = 2`; `solve` gives x alone.
- The numeric root finder takes 1 to 3 s (`cos(x) = x`, `sin(x) = x/10`; `tan(x) = x` about 9 s) where nerdamer's took 0.05 s, and without SymPy even a polynomial goes through it, though its coefficients are known.
- Without SymPy, the root test gives `(1/2)^n` L = 0 (the limit underflows) and the ratio test cannot read `1/n!` (factorials overflow); definite integrals over an infinite range have no quadrature, and the error says they may diverge even when they converge (`e^(-x^2)` over ℝ). The same wording appears when SymPy refuses an integrand.
- Drawing analysis of functions with many poles costs more than with nerdamer (`1/sin(x)` without bounds: 500 asymptotes, about 0.6 s).
- A formula root is kept when it holds at one of a few sample parameter values; one real only in a narrow range (the loan term `M = P*r/(1-(1+r)^(-n))` for n, which needs M > P*r) is not found.
- Some numeric solves are 15 to 50 times slower than nerdamer's (`tan(x) > x` 7.7 s, `sin(x) = x/100` 6.5 s).
- An equation with x only inside a trig call of a non-linear argument (`sin(sqrt(x)) = 0.5`, `sin(ln(x)) = 0`) is solved on [-2π, 2π] without a note that there are more roots; `cos(e^x) = 0.3` gives an error.
- `sin(1/x) = 0` lists 0 (twice), which is not a root; `x*sin(x) = 20` gives `[]` on [-2π, 2π] with the note that there are more beyond.
- In a system without x alone, `y = ax^2` reads `ax` as one name (`ax1 = -2, ...`), as `xA` and `vx` must be read.
- Drawn without bounds, `1/sin(100x)` lists no asymptotes in [-5, 5] but 0 (the fine rescan covers ±25 at a step of 0.0125).
- The roots of a polynomial system of degree 3 or more are decimals, and a system with exact roots of a cubic factor shows the other unknown exact and x in decimals (`x^2 + y^2 = 25`, `x^2 + y = 7`).
- The first `derive`, `expand` or `factor` call after the app starts waits for SymPy to load in the worker.

## Constructions that follow their points

- Points placed where a parametric, polar or implicit curve meets something do not follow (the result says so), and neither do the points of `find_function_features` (roots, extrema) or an intersection placed on a point that was there already.
- The intersections of a graph, an ellipse or a polygon are matched with their last places, all together. After a large jump of one of the two objects (a wave moved by most of the distance between two of them, or `set_parameter` far away) a point can end up on a neighbouring one, as nothing tells which was meant.
- A function without bounds is searched for a followed intersection within three widths of the view it was placed in; farther out the point is hidden. Right beside a pole or the edge of a logarithm (`a/x` with `x+3` at a = -0.1) this wide search can miss an intersection that `find_intersections` reports, and the point is hidden there.
- Where three intersections meet in one point (`x^3 - 3x` with `m*x` at m = -3, the tangent of `x^3` at 0), one of the points on them is shown there and the others are hidden until they part again. After a jump to where a corner lies exactly on the other figure, two points can both be at that corner until the next change.
- Where a piecewise function jumps past another curve the search can report a false place in the gap, and a followed point can be shown there.
- A point that already was at one of two intersections keeps it, and the new point marks the other. If the old point is moved off both objects and back in two steps, or the new point was hidden when the drawing was saved, the two can have changed places.
- What a slider or a move did is remembered only while the drawing is open: after loading a workspace, going back can bring points back in another order, or leave some hidden until `find_intersections` marks them again.
- A line crosses a circle first or second along its direction, and a point stays the one it was: when a segment that crossed only once is moved to where the other crossing is on it, the point is hidden.
- While a slider moves, two intersections closer together than the sampling can appear or vanish late; they are right when it rests. With dozens of followed intersections on one graph the frames of a slider take 0.1 s and more.
- Of two closed figures (circle, ellipse, polygon) a point whose intersection vanishes goes over to one without a point, if there is one, so after several moves two points can have changed places. On a graph with more intersections than points it stays hidden until its own intersection returns, also when a new one comes up elsewhere.
- Reflecting two circles one after the other, or moving one past the other along the line of their centres, swaps the names of the two points where they meet; of an arc and a line or circle the point can be hidden then, as the other one is on the arc.
- Constructions in a workspace saved before they followed stay where they are; construct them again to make them follow.
- A constructed object is an ordinary object: moved by itself it stops following (the tool's result says so), and only undo or constructing it again brings that back.
- The bisector of an angle keeps its side: when the points move so that the angle passes 180 degrees, it jumps to the smaller angle's side.
- An arc's end that was not on its circle does not move with it.
- A point on a curve whose place a slider gives (`create_point_on_curve` with `a`) stops following when it is moved off the curve by itself; one with a number slides. There are no points on implicit curves or on the whole outline of a polygon (only on one of its sides). A point on a segment or side that is deleted keeps following the two end points, as a midpoint does.
- The path of a point (`trace_locus`) runs over the slider's whole range or the whole curve, and only points are traced (not the family of lines or circles that move). A path is a picture: it cannot be intersected, measured or carry a point, and it does not bend with a transformation of the plane.
- The path of an intersection point that vanishes and comes back may go on along another branch than the one a hand on the slider would find, or miss a piece at the value where it vanishes: with x^2+1 and m*x, up to a tenth of the path. Paths that wiggle more than a few hundred times in the range are drawn coarsely, and a path is drawn finely enough for the view it was traced in: zooming in far shows its corners. A jump of less than about a hundredth of the path's size is drawn as a line.
- The end of a path that lies between two sampled values is reported up to about 0.01 short: the lowest point of (t, sqrt(5 - t^2)) as 0.008 instead of 0. A path with more than about 700 waves (sin(300x) from -10 to 10) is drawn coarsely, with false gaps.
- Tracing takes a second, or up to about ten, when the point is an intersection with a graph or runs off to infinity, and the path is brought up to date after every change it depends on. While a slider is dragged such a path waits until the slider rests, but each tool call during an animation that changes it brings it up to date.
- `find_intersections` reuses a point within 1e-9 of an intersection. Coordinates are rounded to 10 digits, so farther than about 10 from the origin an intersection on another computed point can get a second point beside it.
- `inspect_relation` with `in_general` is evidence, not a proof. Radii, lengths, formulas of graphs and tangents' places given as numbers stay as they are, and an arc's ends stay on their circle. A rectangle or an isosceles triangle does not keep its type while its corners are moved, so a relation of all rectangles is reported as failing, with that remark. A point typed at the coordinates of a midpoint or a crossing is free, so the relation fails: construct it. Beside a slider or a point on a curve, typed points are also tried staying fixed (`"only while fixed"`). With intersections of graphs the check can take ten seconds or more in the browser, like tracing a path. Tool search does not find it for "is this always a parallelogram?" or "is DE half of BC in any triangle?".
- When a triangle or a segment with a corner on a curve is moved by itself, it keeps its shape and the corner leaves the curve; move the curve with it, or the point alone.
- A point whose place a slider gives, reflected together with its circle or ellipse, goes on in the old direction when the slider moves.
- A point on a function keeps its x when the function moves; moved together with the function it keeps its place on the graph.
- Moved by itself, a point on a parametric or polar curve goes to the nearest place, which can be on another branch of a curve that crosses itself.
- A segment drawn, in the same reply that moves A, to the place its midpoint M had before gets a new point there, even when its name (CM) spells M.
- Where a midpoint and a height's foot are one spot, an angle drawn there without a name that spells the foot stands on the older of the two.
- A constructed point moved by an offset rounded to a few decimals stops following (coordinates given with `update_point` may be rounded).
- Shading made from an expression (`create_region_colored_area` with `circumcircle_ABC - ABC`) stays where it was when its shapes move, constructed or not, until the workspace is loaded again; shading with `circle_name` or `triangle_name` follows.
- When a batch of tool calls also moves a constructed object itself, constructed objects follow after its last move, so a call before that one reads them where they were before the batch, and a constructed segment scaled in it stops following when its points move too.
- Many constructions in one turn are slow to place (about 0.6 s each with 20 on the canvas).

## Datasets

- Dates are texts: they compare only when written 2024-05-31, and `compute_column` cannot use them.
- Conditions on rows are joined with "and" only; computed columns are numbers and do not follow later edits. Plots and fits do not follow them either: the answer to the edit, the Data tab and the canvas text say which are out of date.
- From a dataset, a logistic fit takes at most 400 rows, a sinusoidal one 200 and a custom one 1000 (their search takes up to ten seconds in the browser); bar charts take 100 bars and `group_by` 40 groups.
- A column of numbers given to `chi_squared_test` as `observed` is taken as counts; how often each number comes needs `count(rolls.face)` (the answer says so).
- `n/a` in a column of text is a category of its own (in `chi_squared_test`, `group_by` and counts); only empty cells are missing there. In a column of numbers it is a missing value.
- A word in a column of numbers (`absent`) keeps `>` and `<` from being used on it, also when another condition leaves that row out; empty the cell first. A wrong item in a long list given as `data` is refused without its place.
- Local tool search misses some questions about a table that name neither a tool nor its words ("list the students who failed", "count how many people chose each color", "did the treatment lower blood pressure compared to placebo").
- A custom fit is still named as fitted to its data after a slider moved one of its constants.
- When a column is deleted, plots made from it count as out of date.
- A headerless table whose first row is all text under columns of text (Ann, F / Bob, M), and any headerless table with a word in its first row given to `create_dataset`, loses that row to the column names; the answer says that the first line gave the names.
- A comma table under a heading such as `Height, m` with decimal commas below it (`1,71`) becomes two columns, since `x, y` over `1,2` looks the same; columns set apart by spaces only stay one column.
- When one column writes 1,5 and another 1.5, one decimal mark is chosen for the whole table (the answer names a cell of the other column).
- Amounts in accounting style (`($200.00)`, `$ -`), tables drawn with bars but without the rule line under the names, and a title line with two filled cells are not read.
- `.xlsx` files are not read (save as CSV, or copy the cells). A table pasted into the message box becomes a dataset only when it is clearly one: three rows, a column of at least three numbers, lines of equal length and no sentence around it; otherwise paste it in the Data tab. Files and tables cannot be added while the AI answers.
- The Data tab has no sorting, no column resizing, no selection of several cells, and the buttons that delete a row or column need the pointer; with the chat below the canvas (windows up to 1024 px wide) the table has little room until "Enlarge" is used. A table of 100,000 cells takes a few seconds to read.
- When the canvas text is cut to its token budget, left-out datasets are counted but not named.
- Tool search puts `evaluate_expression` before `read_dataset` for short requests such as "print the table".

## Parameters and sliders

- Parameters are not read in bounds and ranges (`left_bound`, `t_min`, θ ranges, shading), ellipses, segments or polygons given by coordinates, vectors, distributions, data plots, sequences or regression.
- A circle whose radius expression has nested parentheses (`abs(a)+1`) is lost when the workspace is loaded.
- No renaming of a parameter, and no tool edits a radius definition (recreate the circle).
- Symbolic tools (solve, derive, integrate) treat parameter names as symbols.
- A circle's centre follows parameters only through a defined point.
- A slider drag during an open chat turn is folded into that turn's undo step.
- Between two live analyses a moving pole may be joined for one frame.
- The slider panel is HTML over the canvas, so it is not in the vision snapshot.
- Tool search ranks `animate_parameter` first for animation requests it cannot do ("animate drawing the graph", "sweep the line across the circle").
- A workspace segment or circle is rebuilt at its points' coordinates, so a point following parameters that sits exactly on a plain point when saved can hand its segment or circle to the plain point on load (the same happens to `create_segment` at such coordinates).
- Clicking a slider without moving it leaves an undo step that changes nothing.
- Loading a workspace redraws once per parameter.
- Quoted expressions are unquoted only in coordinates and radii, not in function strings.
- Tool search ranks `set_parameter` or `animate_parameter` first in some compound or descriptive requests ("set n to 5 and draw a regular polygon", "graph y = a*x^2 where a goes from -3 to 3", "change f to 2" for a function f) and misses "set a equal to 3" and "let a be 2" (API search finds them in hybrid mode).
- Dragging a defined point on the canvas, or an arc endpoint moved with its circle's centre, moves it without a refusal until the next parameter change.
- `set_parameter` calls outside a chat turn (replays, scenarios) are one undo step each, and a set that changes nothing still adds one.
- A parameter may be named with a capital letter (A), which then reads like a point.
- While a loop or bounce animation runs, the browser backup waits for the page to be hidden.
- An undo state captured mid-animation keeps the view-limited live analysis of a function until the next change.
- A failed call's partial change during an animation gets no undo step of its own.
- `update_function` accepts an expression reading an undefined name (it draws nothing).
- "the variable t runs from 0 to 5" and "animate the rotation of the triangle" rank `animate_parameter` first.
- Descriptive requests without "from" ("how does the graph of a*x^2 change as a varies", "explore how b affects y = x^2 + b") find no parameter tool.
- "θ goes from 0 to 2π" alone and "set the max of f to 10" rank parameter tools first.
- A glued name inside a product ("xsinx") gets the generic product hint.
- A bare "a = 3" or "increase a by 1" finds no local tool (API search answers in hybrid mode).
- "move a from 1 to 3" and "make a go back and forth between -2 and 2" rank `translate_object` or `undo` above `animate_parameter`.
- A workspace load puts plain points before defined ones in the Points list.
- `scale_object` refuses a circle whose centre is a defined point, though scaling about it would not move it.
- Names such as E, PI, tau and phi are accepted as parameters although math.js reads them as constants.
- An angle at a point that has become undefined is still drawn at its last place.
- `translate_object` or `rotate_object` naming a parameter reports success and changes nothing.
- "the vector v goes from (0,0) to (2,3)" ranks `animate_parameter` first.
- The hint for `A_x` suggests `A_*x`.
- A radius-defined circle's formula text changes from 2.0**2 to 2**2 across a reload.

## Plotting functions

- Oscillation with a period under about 2 px (sin(200x) at 20 units wide) still shows beat waves, as any one-sample-per-pixel plotter does.
- tan(x) on [-1000, 1000], with poles every 1.3 px, draws as a dense block of branches.
- A jump on a steep stretch next to a pole (tan(x) + floor(x) near x = ±8) keeps a short connector.
- Where poles are denser than a few pixels apart (tan(1/x) near 0, tan(x^2) far out, cot(x) on [-50, 50]) branches are not refined out to the edges.
- Functions with many tall steps (floor(10sin(x)), mod(x^2, 1)) cost about 3× main's evaluations, since each step is bisected and refined beside.
- cbrt(x) zoomed to ±1e-4 draws a short riser at 0.
- x^(1/3) stays undefined for x < 0 (real odd roots of a fractional power would change evaluation everywhere, in math.js, SymPy and the numeric tools, for V to decide).
- ln(sin(x)) on [-100, 100] draws its walls about 38 px shorter than the true curve, the peak of sin(x)/(x^2 + 0.01) at that width is 6 px short, a pole step drawn against both neighbours is bisected even in fast oscillation (sin(200x) costs more evaluations than on main), and the `draw_function` note about odd roots also fires on bases that are never negative (exp(x)^(1/3), (x^2 + 1)^(1/3)).
- With more than 200 unlisted poles in view (sec(20x) at 20 units wide, sec(x) on [-200, 200]) the untested ones keep connectors, though fewer than on main, and views with many unlisted poles cost 3 to 4 times main's evaluations (sec(x) on [-100, 100]: 4700 against 1600).
- Jumps under 8 px are drawn as risers.
- sign(x) zoomed in until ±1 leaves the view, with 0 a sample, keeps a full-height riser at 0 (sign(0) = 0 is in the view, so neither pair beside it is tested).
- tan(x) - x beyond x = 1000, where tan's poles are not listed, misses the strokes beside them.
- sign(x) + abs(x) no longer lists 0 as a point discontinuity in the canvas text (main listed every abs zero; the jump is still drawn as a break and 0 stays a search breakpoint as a corner), and corners are listed up to the zero scan's limit of 500 (abs(sin(2x)) only for |x| < 391; the sampler handles the rest).
- tan(20x) at 20 units wide lists more poles within the sampled margins (256) than the split budget takes (200), so they are not used as split points and branch ends go missing (4200 px, against 42500 on main), though the 128 in view would fit.
- The zero scan aliases on abs(sin(25x)), listing 85 of its corners, so most tips are cut (1800 px, main 5600).
- A slider drag finds corners beyond ±1000 in the view that the settle's [-1000, 1000] scan drops.

## Polar curves

- Polar curves cannot be translated or rotated (rotation about the pole, r(θ − α), is exact and could come later).
- No polar area or arc length tool yet (area is `numeric_integrate` of 0.5·r² over a θ interval tracing the region once, as the tool description explains; arc length is done, item 5).
- No degree mode or θ step.
- Uppercase Θ and the word Theta are refused (only θ and theta are read).
- Updating only theta_min past theta_max swaps the range instead of refusing.
- The domain-edge bisection costs 30 evaluations per edge, so a curve with very many domain gaps (r = sqrt(sin(20θ)) over 50π, 36k evaluations) redraws slowly.
- A hit snapped onto the pole keeps the other object's unsnapped parameter (0.4999999937 for 0.5), and a pole at a polygon vertex is reported with its edges but not as that vertex.
- The `r^2 = f(θ)` hint gives half the curve for f without period π (r² = 4 sin θ, r² = θ), and says to draw −sqrt(f(θ)) too.
- `2sin3theta` gets the generic hint, not one naming the glued spelling.
- `e` is always Euler's number, so a polar conic written with eccentricity e must use a number.
- No saved-workspace fixture pins the `PolarFunctions` format (the round-trip tests cover it).
- Tool search: area questions about polar curves ("the area of one petal of r = 2sin(3θ)") do not find `numeric_integrate`, `update_polar_function` appears low in some polar-grid queries, "the polar equation of the circle x² + y² = 4" ranks `draw_polar_function` first (no tool converts equations), and the long `draw_polar_function` description puts it low in some unrelated top-5 lists.
- Edits naming only "the rose" or "the spiral" ("make the rose red", "extend the spiral to 6π") do not find `update_polar_function`, r(θ) written with t ("r = 2sin(3t)") gets no polar boost, plurals without an article or count ("make cardioids") go to `update_polar_function`, "create two cardioids" and "make 3 roses" find no polar tool, a compound request ("make the cardioid red and draw a circle") offers no update tool, "show the polar plot grid" ranks `draw_polar_function` above `set_grid_visible`, and "use theta from 0 to 4π on the cardioid" offers no update tool.
- The pole search bisects every domain edge, so a curve with many gaps (2 + sqrt(sin(20θ)) over 50π) takes 65k evaluations per intersection query.
- A tangent at the pole where a lemniscate's domain ends (θ = π/4 for sqrt(cos(2θ))) is refused, because the derivative steps outside the domain.
- Two curves where one is unbounded (r = 3sec θ and r = 5) can give extra points from the long chords next to the asymptote, as parametric curves do on main.
- A long curve against a long segment (the butterfly curve over 24π against (−1000, 0)–(1000, 0)) can report the pole twice, 3e-7 apart.

## Arc length

- A point where the curve behaves like |x|^p with p at or below about 0.1 (x^0.1 from 0 is off by about 4e-7 with a far smaller estimate, since its chords converge almost like a smooth curve's).
- Ranges that are a whole multiple of both start grids' periods (sin(x) over 3968 periods) or far longer than a period (sin(x) on [0, 1e20]) can alias, every node landing on the same phase, and give a confident wrong length.
- Functions with catastrophic cancellation near a removable point ((1 - cos(x))/x^2 at 0) read the noise as a break.
- A small jump on a steep stretch may pass as part of the curve.
- Steep oscillation over a long range (sin(50x) on [0, 10]) exceeds the budget and is refused with "Narrow the range".
- A lemniscate over a range where it is undefined in places is refused without listing the subranges where it is defined.
- At a piecewise cut each piece is measured to the value at the cut, which may differ from that piece's one-sided limit by up to 1e-6 of the curve's size.
- No exact closed form (the tool description points to `integrate` of the speed).
- Tool search misses curve lengths phrased without a curve noun or equation ("how long is f between 0 and 2") and may still offer `create_circle_arc` beside `arc_length` for "arc length" queries.
- "the arc length of a sector" or "s = r*theta" goes to `arc_length` rather than `evaluate_expression`, a path that runs back over itself within a period (x = sin(t)^2, y = cos(t)^2 along a segment and back) reports one period's length, with a note that the curve itself is shorter, rather than detecting it.
- With no bounds a polar curve whose period is not 2π (sin(θ/2)) is measured over [0, 2π] with no note that it does not close.
- A plotted x^(2/3) by name is refused without the cbrt hint the expression form gets.
- "a particle moves along a curve with velocity v(t) = ..." offers draw tools rather than `integrate`.
- "the distance travelled along the parabola y = x^2" and angle-bracket positions r(t) = <cos t, sin t> rank `arc_length` low or not at all.
- "create an arc with arc length 3" ranks `arc_length` above `create_circle_arc`.
- An ellipse by name between two bounds is measured in its eccentric anomaly from its own major axis, not the polar angle.
- "e^2x" reads as e^2*x, as in `draw_function`.
- A bound such as sqrt(8) where x^2 - 8 itself rounds (sqrt(x^2 - 8) from sqrt(8)) can be off by up to twice the estimate, at about 1e-8 of the length.
- A plotted function with a log may be refused at a zero of the log's argument (x*ln(abs(x)) at 0), since the plot lists those zeros as asymptotes.
- Curves whose values overflow (e^(x^2) on [0, 30]) are refused as having no real point, and implicit products (x(x-1)) get the parser's raw "Disallowed function" error, as in `draw_function`.
- Phrasings such as "the path traced by (cos t, sin t)", "the semicircle y = sqrt(1-x^2)" or "how long is one period of the sine curve" do not find it.

## Implicit curves and shaded inequalities

- Region areas: of each pair of pieces that meet in an `&`, `|` or difference, one must still be convex; two concave polygons are refused.
- A pan into a new view bucket replots in full (about 170 ms or more in Brython for a dense curve), with no node reuse across buckets and no budget shared between drawables in one frame.
- Jump discontinuities (floor(x) = y) draw their risers.
- A curve stops up to a cell short of a domain edge (sqrt(x) = y near x = 0).
- Degenerate regions such as `y >= x and y <= x` show nothing, as does `x^2 + y^2 = 0`.
- Only the combined boundary of a region is stroked, not each inequality's curve.
- No cap on vertices.
- The SVG renderer plots without the view margin.
- Implicit curves are not counted in the view note's drawing extents.
- Redrawing a dense curve on every frame of a slider animation can be slow (up to the 1 s plot budget per frame).
- "is the point (3,4) on x^2+y^2=25" ranks draw_implicit_curve first, "shade above y = 2x+1" still goes to create_colored_area, and some unrelated queries list draw_implicit_curve second or third (first for "Draw a sequence of circles with radii 1, 2 and 3" and "draw a Lissajous figure with x=sin(3t) y=sin(2t)").
- A relation is drawn or shaded only when the query asks for a picture (draw, plot, graph, shade, region, curve...), so a bare system such as "2x + 3y = 7 and x - y = 4" goes to solve_system_of_equations.
- Very dense curves (sin(x*y) = 0.5 zoomed out) are only partly drawn even 8 times coarser, and the result says so.
- On a coarser grid a cell holding both a zero and a pole drops its segment, so `y = tan(x)` at 40 px/unit loses the steep ends of its branches (beyond |y| of about 4) while reporting complete.
- Small loops of a periodic curve (sin(x)*sin(y) = 0.9 at 10 px/unit) are skipped without a note when the budget runs out in blocks that only might hold a zero.
- The fractional-power note skips only abs(...) and sums of even powers as never-negative bases.
- Drawing plus measuring ("plot x^2 + y^2 = 4 and find its perimeter") ranks draw_implicit_curve first only when no measuring tool leads, and "shade ... and find the corner points" ranks solve_system_of_equations first, shade_inequality second.
- Smooth curves may be plotted one step coarser than the budget needs (6 px cells for a hyperbola), since the cost estimate prices regions and poles.
- "shade the region inside x^2 + y^2 = 9 and find the area" is read as a curve to draw.
- "draw y = sin(x) in red" can rank draw_implicit_curve first by word matching.
- The fractional-power note still fires on (x*x + y*y)^(1/2).
- "help me graph x = 3 so I can see it" and "graph yx = 2" miss the new tools.
- "draw x = a" is not read as a vertical line by tool search.
- `a*(x^2 + y^2 - 1) = 0` at a = 0 still draws the circle (a factor is drawn wherever the product is defined).
- "draw the line y = 2x + 1" ranks draw_normal_line first.
- An equation reading parameters is not checked for holding everywhere, so `x + a = x + a`, or `a*x + b*y = c` at a = b = c = 0, draws nothing and the result suggests the curve lies outside the view.
- Indexed names (x1, y2, Y1, x_0) are refused with every reading at once (a constant for set_parameter, a relation to write in x and y, a pasted power, a function for draw_function), since the text cannot say which is meant, and this hides the glued-product hint for other names in the same text (`y2 = 4ax`; `x2 + xy + y2 = 3` lists xy as a constant) (tool search does send a linear program in x1, x2 to shade_inequality first).
- A list such as "plot y1 = x^2 and y2 = 2x + 1" ranks draw_implicit_curve first.
- "plot the implicit curve y = x^2" ranks draw_function first (the same picture).
- x4 to y9 are read as x and y by tool search but as names by the parser.
- "draw a line y = 2x + A.y" ranks draw_implicit_curve first (as with B.y on main).
- "shade a < y" reads "a" as an article. Contour lines and level sets are not a separate tool.

## Distributions, tests and confidence intervals

- Quantiles bisect instead of using Brent (and stop after 400 halvings, so a χ² quantile at tiny df and probability, such as df 0.13 and 1e-12, is far off).
- The t density loses its last two or three of the 12 reported digits for df near 1e6 (ln Γ cancels; Stirling corrections would fix it).
- A binomial or Poisson plot draws at most 500 values (wider plots are trimmed around the mode, with a note).
- `perf_benchmark.py` still times only a normal plot.
- Tool search ranks a TI-style `invNorm` query at top 3, not top 1.
- The new tools still fill places 2 to 5 of some unrelated statistics and normal-line searches (top 1 unchanged).
- "do these rolls fit a fair die?" or "is gender independent of party?" without the word test do not find chi_squared_test.
- A model that sends 0 instead of null for sigma, df, alpha or the level gets a refusal without "or send null". "t value for a 95% confidence level with 20 df" (no word critical) and "critical value for a two-tailed t test" rank confidence_interval or hypothesis_test above compute_distribution.
- "test for independence" of two events and "test the claim" outside statistics reach chi_squared_test or hypothesis_test. Conceptual questions ("if the p-value is 0.03 and alpha is 0.05, do we reject the null") rank the inference tools first (they refuse without a sample).
- "does the mean differ significantly from 4" or "is there a significant decrease" without the word test rank hypothesis_test 2nd to absent.
- "what z-score corresponds to the 90th percentile" ranks chi_squared_test first in local mode.
- "alpha = 0.x" or "at N%" in a function, geometry or finance question, "test whether p = 7 is prime", "test whether mu = 2 is an eigenvalue", "test whether p > 1 for the p-series" and "the angle alpha = 0.5 rad", rank hypothesis_test first.
- "the true proportion" and "the true mean" are not read as the parameter.
- p written as a fraction other than 1/n ("test whether p = 2/3") is not read as a proportion, and a count named y with no other statistics word ("y = 60 heads in 100 tosses; is the coin fair at the 5% level") loses the test.
- "t interval" in motion questions ("on what t interval is the particle moving left") and "CI for the repo" rank confidence_interval first.
- "... have the same mean" ranks hypothesis_test 2nd, and R's `t.test(x, y)` is not read as a t test.

## Sequences and cobweb diagrams

- Not built: sequences of objects or points (GeoGebra's `Sequence` of points), and the orbit against n beside its cobweb in one call (today it is a second `plot_sequence` call with the recursion g(u(n-1))).
- An unknown function such as `binomial(5,n)` gets the product hint instead of naming the function (`combinations(n, k)` exists), `pi(n-1)` says no term is defined instead of giving a parse hint, odd roots of negatives such as `(-8)^(1/n)` are undefined (Python's float power), and tool search still ranks `plot_sequence` first for "plot the sequence of points A, B, C".
- A slow approach to the 4-cycle at the onset c = -1.25 of x^2 + c reads as irregular.
- r = 3 started next to its neutral fixed point (x0 = 0.6667) is reported as a neutral 2-cycle.
- A compound request that also clears, deletes or saves ("clear the canvas, then draw the cobweb of cos(x)") drops the new tools from tool search.
- "find the limit of the recursive sequence u(n) = ..." goes to `limit`, which cannot evaluate a recursion.
- `cos(t)` in `plot_cobweb` gets "write a number" rather than "write the variable as x".
- "find f(n+1) - f(n) for f(n) = n^2" ranks `plot_cobweb` first (f(n+1) reads as an iteration), the slope of a discontinuous g such as `floor(x/2)` at its fixed point spans the jump (reported unstable), and r = 3.566, which settles on a 16-cycle, reads as settling into an 8-cycle after 2000 iterations.
- r between about 3.4493 and the doubling at 1 + √6 reads as settling into a 4-cycle (it settles on the 2-cycle).
- Summary numbers saved as text print all 12 digits in the canvas text.
- Tool search gives `plot_cobweb` second for "plot the web traffic data as a bar chart", only `plot_sequence` for "the general term of the arithmetic sequence 2, 5, 8", `plot_sequence` first for "the recursion tree for fib(5)", and no `plot_cobweb` for "graph x(n+1) = 2.5 x(n) (1 - x(n))".
- "plot the sequence of bar heights 3, 5, 2" ranks `plot_sequence` above `plot_bars`.
- One term at one n ("compute u(n) = n^2 + 1 when n = 4", "what is the 100th Fibonacci number?") ranks `plot_sequence` above `evaluate_expression`.
- "plot the web traffic over time" ranks `plot_cobweb` first.
- "plot the triangular numbers n(n+1)/2" goes to `draw_function` (the index n is not read as a sequence name, so `n(n-1)` stays with solve and evaluate). Computed summary numbers from 1e15 up are saved as text, because Brython's `json.loads` cannot read an exponent with a plus sign (`1e+21`).
- Other drawables still save such numbers as floats (A2.18), which saved state now reads back (A2.19, `json_safe.loads_json`).

## Histograms, box plots and scatter plots

- MatHud has one scale for both axes, so data whose values and counts differ by orders of magnitude draws flat or thin (independent axis scales, like a calculator's ZoomStat window, would fix it).
- No frequency lists (TI-84 `Freq`), vertical box plots or xyLine.
- Data longer than 24 values given as a list cannot be read back from the canvas text after a reload; a dataset holds them.
- Bin edges can misbin by one when |x| / bin width exceeds about 10^6.
- Default bins start at a multiple of the width, so uniform data looks tailed (1..10 counts 1/2/2/2/2/1, scores 0..100 get a lone [100, 120) bin for perfect scores; centering the bins on the data range would fix it).
- Fixed bins that leave out every value draw nothing instead of refusing with a hint.
- The default box height uses only the whisker span (1 when every non-outlier value is equal).
- A saved `fill_opacity` is not range-checked on restore.
- The cached `render_signature` assumes plots never change after they are built, so a future update tool must rebuild the plot.
- A few tool-search catches remain ("best", "a scatter plot and a regression line", "a bar graph of the histogram counts" ranks plot_histogram above plot_bars, "box" and "bins" now count as non-function words, "plot y = x^2 inside the box" ranks plot_box above draw_function, "correlation of the scatter plot data" leaves fit_regression out of the top 10, "a bar chart of the box office earnings" ranks plot_box first, and the statistics boost does not take variance, mode, range, minimum, maximum or spread).

## Custom-model regression

- Without starting values, several overlapping peaks over a baseline (NIST Gauss2 and Gauss3), the 9-constant ENSO model, the 7-constant rational Thurber model and sums of three or more sines of unknown frequency are not found, and a small seasonal sine on strong exponential growth (`a*exp(k*(x-2000))+c*sin(b*(x-2000)+d)` with growth 50 times over the data) can miss its frequency with no note, a sine plus its second harmonic in phase form (`a*sin(b*x+c)+d*sin(2*b*x+g)+f`) or two sines of unrelated frequency miss in about 1 of 7 random cases, a few of them at an R² near 0.95 with no note (with `initial_values` they are found).
- A fit blocks the page while it runs.
- No standard errors or confidence intervals of the constants, weights or bounds on constants.
- A slider value off its step grid snaps on the first drag, and a range of v ± |v| cannot change sign.
- The fixed logistic and sinusoidal types keep their own grid searches instead of this engine.
- A local minimum whose amplitude has shrunk to nearly 0 is not flagged.
- A huge constant (1.1e46 for `a*exp(b*x)` at x near 2000) is written out digit by digit in `expression`.
- t in a model is a constant, not the variable.
- Models only in x, one predictor, no implicit models.
- Constants named `j` or `inf` get a domain-error refusal instead of a naming hint, and the schema does not list θ among the refused names.
- A constant fitted to nearly 0 is written as a long decimal.
- A widened parameter range's note prints raw floats.
- `a*cos(b*x)^2 + c` and `a*sin(b*x)^2` can miss without starting values.
- A sine sampled off its grid by a quarter step can still alias (with a note).
- `range_around` fails for values beyond about 1e308 or below 1e-321.
- Tool search also lists `fit_regression` (not first) for "find the mean of the data and plot f(x) = x^2" and "draw the circle that fits the points A, B and C".
- A monthly fit can carry a true but noisy alias note.
- A damped cosine with 6 to 8 points per cycle can come back aliased (with the swing note), and a sine near 4 points per cycle without a phase constant can miss.
- The sparse-data alias note appears only when the search meets the alias.
- An equally good alternative that does not swing is listed as found, not in plain form (an alias that swings is no longer listed).
- Two well-separated peaks over a baseline can miss with 1000 noisy points.
- A trailing comment (`# decay`) stays in the model text.
- The space hint for `a*exp(-k t)` suggests `k*t`.
- Tool search misses `fit_regression` for half-life or growth-rate questions phrased without fitting words.
- `L/(1+exp(-k*(x-m)))+c` over years with the midpoint early in the range can land on a degenerate exponential (about 1 to 7% of such data; the x-shift note then gives the right fit, and `initial_values` for m fix it).
- A narrow Gaussian (under 0.5% of a long scan) in 10% noise can miss.
- `a*E^(b*x)` reads E as a constant.
- `·` stays in the reported expression.
- Tool search lists `fit_regression` for "use the fitted parameters to predict y at x = 10" and a few queries mentioning data points beside another task.
- Tool search misses `fit_regression` for "the curve that passes closest to the data" and "estimate P0 and r from the data".
- The x-shift note for `a*x^b` or `V*x/(K+x)` over years offers the shifted model, which is a different model.
- A Gompertz curve `a*exp(-b*exp(-c*x))` over raw years can stick at extreme values (the note gives the shifted fit, and `initial_values` fix it).
- A quartic or quintic in raw years can carry a false note that a constant cannot be determined.
- A sine in hourly data with noise half its amplitude still misses in about 1 of 100 random cases.
- With two trigonometric terms the reported phases are within 2π, not always ±π.
- The period form with a harmonic (`a*sin(2*pi*x/T+c)+d*sin(4*pi*x/T+g)+f`) can report a negative period (making it positive needs three constants negated at once).
- A 7-constant fit of 1000 points can use a little over the documented 450,000 evaluations.
- The check that the model in x minus a shift moves with every constant compares against the whole curve, so `a*exp(r*x)+c*sin(w*x+d)+k` over 25 years or more, or a fast decay over day numbers, skips the shift path (no answer was lost in sweeps).
- At Julian dates (x near 2.46e6) a damped sine in period form can return a near 1.6e308 at a poor R² (with a correct x-shift note), while the same data in the `w*x` form is refused with a hint.
- When the shift path is skipped and a good direct fit has extreme values, the x-shift note can offer an equally good fit in x minus the shift.
- A seasonal cycle with its harmonic on a trend (`m*x+k+c*sin(w*x+p)+b*sin(2*w*x+q)`, 20 to 40 years) still misses in about 1 of 10 cases (1 of 3 before), as models with two sines or harmonics get no spectral seed.
- A damped cosine near the sampling limit (65 half cycles on 100 points, 10% noise) can miss.
- When a fit in x minus a shift does not converge, the fit in x after it gets what that fit left (at least half the limit), so very noisy data over years can take about 750,000 evaluations.
- A sine plus a Gaussian or a logistic (`a*sin(w*x+p)+h*exp(-((x-m)/s)^2)+d`) still misses in about 1 of 3 random cases (1 of 2 before).
- `a*cos(w*x)+d` or `a*sin(b*x)+c` with no phase constant over years misses about 1 of 5 random cases, often with no note.
- Data spanning about one cycle (a year of daily data in Unix seconds or decimal years, `a*exp(r*x)*sin(w*x+p)+d`) can show a false spectral peak near 6 half cycles that seeds a poor fit, about 1 in 3 such cases, with the low-R² or work-limit note.
- A harmonic or windowed sine on a grid with a large block missing or a far point can fit worse than without the grid (rare).
- `_on_grid` treats stray half-step points as a finer grid.

## Explanation mode

- An implicit curve or a shaded inequality in focus does not move the view of an explanation: its extent is not known, so when none of it is in sight, the step shows an empty place.
- When a slider was already running as the explanation opened, moving an object while it runs does not close the explanation; new, deleted and recoloured objects do.
- Of a graph out of sight that is more than 20 times as large as the view, an explanation shows the place nearest to the middle, not the whole. A segment or a circle is always shown as a whole, however far out that is.
- When the drawing has changed, Replay and the button that switches an explanation back on only say so; the user has to ask again.
- With many marks close together, such as all angles of a small figure and of its diagonals, a text of an explanation can cover part of another mark.
- `O` in the focus of an explanation lights the centre of a circle `O(4)`, not the circle, which has to be named as on the canvas.
- A label of an explanation stands beside points, lines, circles and graphs of functions, but may cover a parametric, polar or implicit curve, an ellipse or a path at its place.

## Expressions and drawing

- `evaluate_expression` shows float noise, and `tan(pi/2)` gives 1.6e16 instead of saying that it is undefined.
- `log(x)` is base 10 since December 2026. A drawing saved before is converted when it is loaded (`log(x)` becomes `ln(x)`), but not the text of its labels, nor the chat saved with it, where an old `log` still means `ln`. Loading and `/import` say that they converted; a page reload does not.
- The note that tells the AI the base goes with a result whose call or answer has `log(...)` written in it, not with one that only reads a plotted function by name (`f(5)` with f = log(x)).
- SymPy's simplified form of a base 10 logarithm can come back in natural ones: `1/log(x)` as `ln(10)/ln(x)`, `sqrt(log(x))` as `sqrt(ln(x))/sqrt(ln(10))`. A `log(100)` in a limit or an integral is not worked out to 2.
- `solve` gives a root beyond about 1e308 as `inf` (`log(x) = 400`).
- `simplify(...)` written inside `evaluate_expression` reaches math.js's own `simplify`, whose `log` is natural: `simplify('log(e)')` gives 1.
- `ln (x, 2)` with a space or a power before the base, in a drawing saved before December 2026, is not converted, and that object does not come back.
- Only `draw_function` and the update tools refuse a color name CSS does not know; the other create tools take any text.
- An angle's degree label stands far outside its arc for small angles.
- An implicit curve is drawn over the visible view, so one that lies beyond the starting view (about -10 to 10) shows nothing until the user zooms out.
- Function graphs and curves that run far off the view get no view note, and neither do circle arcs.
- A free-standing label that is too small to draw when the canvas first shows it (loaded or reloaded far zoomed out) stays hidden after zooming in, because its empty drawing is cached.
- An angle's arc and label are misplaced after zooming far out (or in) and back.
- A page opened without any width (a minimized window) starts at one pixel per unit until the view is reset.
- Two points on the same spot need their names to be told apart: a figure drawn there without a name that spells its points (`CH`) goes on the older one. `create_graph` always takes the older one.
- `convert` does not know `knot`, `rpm`, `light-year` or a spelled-out `degrees Celsius`.

## Drawings built on other drawings

- A tangent up to 2e-7·max(1, |x|) from a corner can be refused as if it were at the corner, so that π or 1/3 written with eight digits works: `abs(x - 1000)` at 999.9999 (`utils/calculus/local_shape.py`).
- **Wrong answer:** where x is so large that the curve bends or repeats within 2e-5·|x|, a tangent can miss a corner or a jump (`floor(x)` at 1000000) or be vertical at a smooth peak (`cos(2*pi*440*x)` at 1000).
- A corner whose sides look like one line still gets a tangent (`abs(x - 100) + x^3` at 100, `0.000001*abs(x)` at 0).
- A parametric or polar tangent within 1e-4·max(1, |t|) of a jump can be refused as a corner (`(t, floor(t))` at t = 1.9999) or point the wrong way (t = 99.995).
- A smooth point can be refused as a corner beside a sign change of a strong bend: `30*x*abs(x)` at 1e-7.
- `draw_tangent_line` and `draw_normal_line` do not find piecewise functions ("Curve 'g' not found").
- Renaming a circle's centre leaves its arcs with the circle's old name, so deleting the circle leaves the arc behind and saving and reloading drops it.
- Renaming an endpoint of a vector leaves the vector's own name unchanged.
- A point that other drawables use cannot be recoloured, although nothing about them would change (`managers/edit_policy.py`).
- `update_colored_area` fails on a region area ("Edit policy for ClosedShapeColoredArea is not configured").
- A continuous `plot_distribution` refused for its fill colour leaves the density curve on the canvas.
- A segment and a vector can both be called `AB`; `translate_object` takes the first match in layering order.

## Deleting

- Tool search ranks the tool that draws the thing first for "drop the normal line" and "drop the perpendicular bisector" ("remove" and "delete" work). "remove the roots" ranks `solve` first, "clear a" `clear_canvas`.
- In a few requests for two things the drawing tool falls out of the top 5: "erase the old curve then draw x^2 + y^2 = 4", "erase the function f and draw a bar chart of 1, 2, 3", "First remove all objects. Then draw f(x) = x^2".
- Drawing and loading give curves and plots names of their own. Should two curves or two plots still share one, `delete_object` deletes one of them without asking which.
- Two edges of a graph whose names are spelled the same (1-12 and 11-2 are both `112`) are shown in the canvas text as the same edge twice, because it looks an edge up by its name.

## Chat, history and login

- Each `search_tools` call runs twice: the server intercepts it, then the client sends it to `/search_tools` as well. The second one is answered from a 5-minute cache, so it costs a round trip but no model request.

- `new_label_text` of `update_segment` and `new_text` of `update_label` read `""` as clearing the label, so a model that sends `""` as a filler clears it by accident.
- Switching from one provider to another and back hands the first one the shortened plain-text history instead of its own full one.
- Only the images attached last stay in the conversation: after a second photo the model no longer sees the first one. A chat loaded with a workspace has none. They are also gone after Claude refuses the message they came with, and after a provider rejects a request that carries them along (too large, another format).
- A provider that refuses an image in an unusual way still gets it with every message, until others are attached or a new conversation starts: Anthropic inside an open stream, or OpenRouter as a whole reply with an error body. A refused canvas snapshot, with no image attached, stays until a message is answered.
- An image attached again after a message that got no answer is sent twice until the next reply. A text-only model that rejects a request makes the chat forget the attached images, though it was not sent them.
- With `MATHUD_CANVAS_FORMAT=json`, a message sent with images has no canvas state, also the first one after a switch of provider that carries earlier images again.
- With search-first tools, a model often works out a path or a general relation itself and draws it as a fixed circle or curve (once with a wrong centre), instead of searching for `trace_locus` and `inspect_relation`. Asking for the tool helps.
- The correct access code is accepted even while its address is paused after wrong tries, and the limit over all addresses can lock the owner out for its window.
- A deployed app runs on Flask's development server, and its page allows inline scripts and `eval` because Brython needs them.
- MathJax stays at 3.2.2, the last 3.x release. Version 4 has other internals and separate font files, so moving to it means rewriting the chat's TeX limits and filters (`templates/index.html`, `static/math_output_sanitizer.js`) and testing them again.
- `x % y` with x of 2^53 or more gives a whole number, without the fraction it should have (math.js 15).
- `integrate` of `1/(x-2)^2` from 0.5 to pi reports a singularity near x = 2 instead of saying that the integral diverges.
- numpy stays at 2.4 while CI runs Python 3.11: 2.5 needs Python 3.12.
- Sums in a chat such as `2**3 and **then**` can put bold in the wrong place.
