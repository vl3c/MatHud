// Lets math.js read numbers, names, operators and calls, and none of the syntax that reaches
// into JavaScript objects. Loaded after mathjs_notation.js, so every math.evaluate, math.compile,
// math.parse and math.rationalize of the app goes through it, whichever tool the text came from.
//
// The text is untrusted: the model writes it, and what the model writes can come from a pasted
// problem, a photo or someone else's workspace. The known ways from a math.js expression to
// JavaScript (GHSA-29qv-4j9f-fjw5, GHSA-jvff-x2qm-6286 and the ones before them) go through
// property access, assignments, objects or text, which no expression here needs. This is a layer
// in front of math.js's own property checks and does not replace them: text built from the results
// of functions can still name a property in [ ], and there math.js alone refuses the unsafe ones.
//
// The page still calls math.createUnit, math.format and so on directly; only text is limited.
(function () {
    'use strict';

    // Functions that read text as code, change math.js or reach into objects
    const REFUSED_NAMES = new Set([
        'import', 'config', 'createUnit', 'typed', 'reviver', 'replacer', 'help',
        'evaluate', 'compile', 'parse', 'parser', 'simplify', 'simplifyConstant', 'simplifyCore',
        'derivative', 'rationalize', 'resolve', 'symbolicEqual', 'leafCount',
        'subset', 'print', 'matrixFromFunction', 'solveODE', 'numeric',
    ]);
    // Refused as a call only: index is a likely name for a variable
    const REFUSED_CALLS = new Set(['index']);
    // Functions that give text, which inside [ ] would name a property
    const TEXT_FUNCTIONS = new Set(['typeOf', 'string', 'format', 'concat', 'bin', 'oct', 'hex']);
    // The only texts a function takes: norms, the normalizations of std and variance, sort orders
    const ALLOWED_TEXTS = new Set(['fro', 'inf', '-inf', 'unbiased', 'uncorrected', 'biased', 'asc', 'desc']);
    const PLAIN_NODES = new Set([
        'OperatorNode', 'ParenthesisNode', 'ConditionalNode', 'RelationalNode', 'RangeNode', 'ArrayNode',
    ]);

    const REFUSED_NODES = {
        AssignmentNode: 'An assignment (=)',
        FunctionAssignmentNode: 'Defining a function (=)',
        BlockNode: 'More than one expression (";" or a new line)',
        ObjectNode: 'An object ({...})',
    };

    const rawParse = math.parse;
    const rawRationalize = math.rationalize;

    function refuse(what) {
        throw new Error(what + ' is not allowed in an expression');
    }

    // names: the names the caller gives values for, which hide math.js's own (a matrix called index)
    function check(node, names) {
        switch (node.type) {
            case 'ConstantNode':
                if (typeof node.value === 'string' && !ALLOWED_TEXTS.has(node.value)) {
                    refuse('Text in quotes');
                }
                break;
            case 'SymbolNode':
                if (REFUSED_NAMES.has(node.name) && !names.has(node.name)) {
                    refuse(node.name);
                }
                break;
            case 'FunctionNode':
                // The parser gives A.map(x) and f(x)(y) a function that is no plain name
                if (!node.fn || node.fn.type !== 'SymbolNode') {
                    refuse('Calling a method');
                }
                if (REFUSED_NAMES.has(node.fn.name) || REFUSED_CALLS.has(node.fn.name)) {
                    refuse(node.fn.name + '(...)');
                }
                break;
            case 'AccessorNode':
                // A[1, 2] reads an entry of a matrix; A.name and A["name"] read a property
                if (node.index.isObjectProperty()) {
                    refuse('Reading a property with "."');
                }
                break;
            case 'IndexNode':
                for (const call of node.filter((inner) => inner.type === 'FunctionNode')) {
                    if (TEXT_FUNCTIONS.has(call.fn.name)) {
                        refuse(call.fn.name + '(...) inside [ ]');
                    }
                }
                break;
            default:
                if (!PLAIN_NODES.has(node.type)) {
                    refuse(REFUSED_NODES[node.type] || node.type);
                }
        }
        node.forEach((child) => check(child, names));
    }

    function namesOf(scope) {
        return new Set(scope ? Object.keys(scope) : []);
    }

    function checkedParse(text, names) {
        if (typeof text !== 'string') {
            refuse('Anything but text');
        }
        const tree = rawParse(text);
        check(tree, names);
        return tree;
    }

    math.parse = (text) => checkedParse(text, new Set());
    math.compile = (text) => checkedParse(text, new Set()).compile();
    math.rationalize = (text, ...options) => rawRationalize(checkedParse(text, new Set()), ...options);
    math.evaluate = (text, scope) => checkedParse(text, namesOf(scope)).compile().evaluate(scope || {});
})();
