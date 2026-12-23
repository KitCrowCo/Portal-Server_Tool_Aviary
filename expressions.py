"""expressions.py - the short Python expressions written in pipelines and roles ("n < 10", "[x['name'] for x in items]"): one expression, the plain builtins its caller gives, and no way from a value to the program around it."""
import ast, functools

_INNER = ("_", "gi_", "cr_", "ag_", "f_", "tb_", "co_")   # attributes that lead from a value to classes, frames, globals and code
_FORMAT = ("format", "format_map", "mro")   # str.format reads attributes named inside its text, where they would not be seen here

@functools.lru_cache(maxsize=2000)
def compiled(text: str):
    tree = ast.parse(text.strip(), mode="eval")
    if bad := next((n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and (n.attr.startswith(_INNER) or n.attr in _FORMAT)), None): raise ValueError(f"""an expression may not use .{bad.attr}: {text[:200]}""")
    return compile(tree, "<expression>", "eval")

def value_of(text: str, names: dict, builtins: dict): return eval(compiled(text), {"__builtins__": builtins, **names})   # the names as globals: a comprehension cannot see eval's locals before Python 3.12
