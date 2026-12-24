// Gives math.js MatHud's two logarithms: log(x) is base 10, as on calculators, ln(x) is
// natural, and log(x, b) keeps base b. Loaded right after math.js, so everything that hands
// it text agrees with the Python evaluator (expressions/expression_functions.py) and with
// SymPy (server/sympy_cas.py).
//
// math.js's own derivative() and simplify() write log for the natural logarithm, so their
// results would be read wrongly: use the server's SymPy instead.
//
// It also keeps a matrix's row A[1,:] and column A[:,1] matrices, as in linear algebra:
// since version 15 math.js makes both flat vectors, so A[:,1]*A[1,:] would be a number.
(function () {
    'use strict';

    math.config({ legacySubset: true });

    const naturalLog = math.log;
    const baseTenLog = math.log10;

    // math.js builds its functions on first use, and these two are built on its own log.
    void math.log1p;
    void math.kldivergence;

    math.import(
        {
            ln: math.typed('ln', { any: (x) => naturalLog(x) }),
            log: math.typed('log', {
                any: (x) => baseTenLog(x),
                'any, any': (x, base) => naturalLog(x, base),
            }),
        },
        { override: true }
    );
})();
