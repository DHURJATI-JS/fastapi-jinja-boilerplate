"""Helpers for writing FastAPI-friendly decorators (not auto-exported: name starts with _)."""

from __future__ import annotations

import functools
import inspect
import typing
from collections.abc import Callable
from typing import Any


def resolved_signature(fn: Callable[..., Any]) -> inspect.Signature:
    """``inspect.signature(fn)`` with string annotations evaluated in ``fn``'s module.

    With ``from __future__ import annotations`` every annotation is a string; a wrapper's
    ``__signature__`` must carry the real types for FastAPI to resolve the parameters.
    """
    sig = inspect.signature(fn)
    try:
        # include_extras keeps Annotated[..., Depends(...)] metadata, which FastAPI relies on.
        hints = typing.get_type_hints(fn, include_extras=True)
    except Exception:  # noqa: BLE001 - names only importable under TYPE_CHECKING, etc.
        return sig
    params = [p.replace(annotation=hints.get(p.name, p.annotation)) for p in sig.parameters.values()]
    return sig.replace(parameters=params, return_annotation=hints.get("return", sig.return_annotation))


def with_extra_dependency(fn: Callable[..., Any], name: str, dependency: Any,
                          annotation: Any = Any) -> Callable[..., Any]:
    """Wrap ``fn`` so FastAPI resolves ``dependency`` (a ``Depends(...)``) before calling it.

    The extra parameter is keyword-only and is removed again before ``fn`` is called, so
    the endpoint's own signature is untouched.
    """
    sig = resolved_signature(fn)
    params = list(sig.parameters.values())
    extra = inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=dependency, annotation=annotation)
    # A keyword-only parameter must come before **kwargs, otherwise Signature() raises ValueError.
    var_kw = [i for i, p in enumerate(params) if p.kind is inspect.Parameter.VAR_KEYWORD]
    insert_at = var_kw[0] if var_kw else len(params)
    params.insert(insert_at, extra)

    # Same kind of wrapper as fn: FastAPI still runs a sync endpoint in its threadpool. FastAPI
    # passes the resolved dependency as a keyword argument; the wrapper drops it again.
    if inspect.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            kwargs.pop(name, None)
            return await fn(*args, **kwargs)

        wrapper: Callable[..., Any] = async_wrapper
    else:
        @functools.wraps(fn)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            kwargs.pop(name, None)
            return fn(*args, **kwargs)

        wrapper = sync_wrapper

    # FastAPI reads the parameters to resolve from __signature__ (inspect.signature prefers it).
    wrapper.__signature__ = sig.replace(parameters=params)  # type: ignore[attr-defined]
    return wrapper
