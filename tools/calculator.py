import ast
import math
import operator

MAX_EXPRESSION_LENGTH = 200
MAX_EXPONENT = 100
MAX_RESULT_ABS = 1e15

_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPERATORS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_node(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise ValueError(f"Exponent magnitude exceeds limit ({MAX_EXPONENT}).")
        return _OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_eval_node(node.operand))
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def calculate(expression: str) -> dict:
    """Safely evaluate a mathematical expression using Python's ast module."""
    if len(expression) > MAX_EXPRESSION_LENGTH:
        return {
            "status": "error",
            "message": f"Expression exceeds maximum length of {MAX_EXPRESSION_LENGTH} characters.",
        }
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _eval_node(tree)
        if isinstance(result, float) and not math.isfinite(result):
            return {"status": "error", "message": "Result is not a finite number."}
        if abs(result) > MAX_RESULT_ABS:
            return {"status": "error", "message": "Result exceeds maximum allowed magnitude."}
        return {"status": "success", "expression": expression, "result": result}
    except ZeroDivisionError:
        return {"status": "error", "message": "Division by zero is not allowed."}
    except OverflowError:
        return {"status": "error", "message": "Numerical overflow during calculation."}
    except (SyntaxError, ValueError, TypeError) as exc:
        return {"status": "error", "message": f"Invalid mathematical expression: {exc}"}
