# Implement `raiser`

Implement the function `raiser` in `/workspace/task_module.py` so that it is behaviorally equivalent to `reference_raiser` (which is already provided in `task_module.py`).

You are given the function's **signature and docstring only** — the reference implementation lives in `task_module.py` alongside a stub of `raiser` that currently raises `NotImplementedError`.

**Contract (from `funcy/flow.py` lines 19-30):**

```python
def raiser(exception_or_class=Exception, *args, **kwargs):
    """Constructs function that raises the given exception
with given arguments on any invocation."""
    ...
```

**Docstring**

> Constructs function that raises the given exception
with given arguments on any invocation.


## How the grading works

The test file `test_r2e_*.py` imports both `raiser` and `reference_raiser` from `task_module` and asserts equality across ≥5 inputs. Your implementation passes when every assertion holds. You may inspect `reference_raiser` in `task_module.py` to understand the behaviour to match — that's the intended solve-path — but do NOT change the `reference_` implementation.