"""Pytree adapters for FlowJAX bijections and distributions."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from math import prod
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jax import Array
from jaxtyping import ArrayLike, PyTree, PRNGKeyArray
from paramax import unwrap

from flowjax.bijections.bijection import AbstractBijection
from flowjax.distributions import AbstractDistribution


def _is_shape_leaf(value: Any) -> bool:
    if isinstance(value, (tuple, list)):
        return all(isinstance(item, int) for item in value)
    return False


def _flatten_leaf(leaf: ArrayLike, shape: Iterable[int]) -> Array:
    shape_tuple = tuple(int(dim) for dim in shape)
    leaf = jnp.asarray(leaf)
    if shape_tuple:
        if tuple(leaf.shape[-len(shape_tuple) :]) != shape_tuple:
            raise ValueError(
                f"Expected leaf trailing shape {shape_tuple}; got {tuple(leaf.shape)}."
            )
        batch_shape = leaf.shape[: -len(shape_tuple)]
    else:
        batch_shape = leaf.shape
    size = prod(shape_tuple) if shape_tuple else 1
    return jnp.reshape(leaf, batch_shape + (size,))


def _concat_flattened(leaves: Sequence[Array]) -> Array:
    if not leaves:
        return jnp.zeros((0,))
    batch_shapes = [leaf.shape[:-1] for leaf in leaves]
    if any(batch_shape != batch_shapes[0] for batch_shape in batch_shapes):
        raise ValueError("Batch shapes do not match across pytree leaves.")
    return jnp.concatenate(leaves, axis=-1)


def _split_and_reshape(value: ArrayLike, shapes: Iterable[Iterable[int]]) -> list[Array]:
    arr = jnp.asarray(value)
    sizes = [prod(tuple(int(dim) for dim in shape)) for shape in shapes]
    total = sum(sizes)
    if arr.shape[-1] != total:
        raise ValueError(f"Expected last axis size {total}; got {arr.shape[-1]}.")
    batch_shape = arr.shape[:-1]
    leaves: list[Array] = []
    offset = 0
    for size, shape in zip(sizes, shapes):
        slice_ = arr[..., offset : offset + size]
        shape_tuple = tuple(int(dim) for dim in shape)
        if shape_tuple:
            leaves.append(jnp.reshape(slice_, batch_shape + shape_tuple))
        else:
            leaves.append(jnp.reshape(slice_, batch_shape))
        offset += size
    return leaves


def _pytree_names_from_dict(
    value: dict[str, Any],
    pytree_names: Sequence[str] | None,
) -> tuple[str, ...]:
    if pytree_names is not None:
        return tuple(pytree_names)
    return tuple(value.keys())


def _shape_pytree_from_names(
    shape_pytree: dict[str, Iterable[int]] | None,
    names: Iterable[str],
) -> dict[str, tuple[int, ...]]:
    if shape_pytree is None:
        raise TypeError("shape_pytree must be set for dict pytree conversion.")
    if not isinstance(shape_pytree, dict):
        raise TypeError("shape_pytree must be a dict to use name-based conversion.")
    return {name: tuple(shape_pytree[name]) for name in names}


def _total_size(
    shape_pytree: PyTree,
    pytree_names: Sequence[str] | None = None,
) -> int:
    if isinstance(shape_pytree, dict):
        names = _pytree_names_from_dict(shape_pytree, pytree_names)
        shape_spec = _shape_pytree_from_names(shape_pytree, names)
        shapes = [shape_spec[name] for name in names]
    else:
        shapes, _ = jax.tree_util.tree_flatten(
            shape_pytree, is_leaf=_is_shape_leaf
        )
    return int(sum(prod(tuple(shape)) or 1 for shape in shapes))


def pytree_to_array(
    value: Any,
    *,
    shape_pytree: PyTree,
    pytree_names: Sequence[str] | None = None,
) -> Array:
    """Flatten a pytree into a single trailing axis array.

    Args:
        value: Pytree of arrays to flatten.
        shape_pytree: Pytree of tuples describing leaf shapes.
        pytree_names: Optional deterministic ordering for dict pytrees.

    Returns:
        Array: Flattened array with a trailing axis for event dimensions.
    """
    if shape_pytree is None:
        raise TypeError("shape_pytree must be provided for pytree conversion.")
    if isinstance(shape_pytree, dict):
        if not isinstance(value, dict):
            raise TypeError("Expected dict pytree to match shape_pytree.")
        names = _pytree_names_from_dict(value, pytree_names)
        shape_spec = _shape_pytree_from_names(shape_pytree, names)
        leaves = [jnp.asarray(value[name]) for name in names]
        leaf_shapes = [shape_spec[name] for name in names]
        flat = [_flatten_leaf(leaf, shape) for leaf, shape in zip(leaves, leaf_shapes)]
        return _concat_flattened(flat)
    value_leaves, value_def = jax.tree_util.tree_flatten(value)
    shape_leaves, shape_def = jax.tree_util.tree_flatten(
        shape_pytree, is_leaf=_is_shape_leaf
    )
    if value_def != shape_def:
        raise ValueError("Pytree structure does not match shape_pytree.")
    flat = [
        _flatten_leaf(jnp.asarray(leaf), shape)
        for leaf, shape in zip(value_leaves, shape_leaves)
    ]
    return _concat_flattened(flat)


def array_to_pytree(
    value: ArrayLike,
    *,
    shape_pytree: PyTree,
    pytree_names: Sequence[str] | None = None,
) -> Any:
    """Unflatten a trailing-axis array into a pytree of arrays.

    Args:
        value: Array with trailing axis matching the flattened event.
        shape_pytree: Pytree of tuples describing leaf shapes.
        pytree_names: Optional deterministic ordering for dict pytrees.

    Returns:
        Any: Pytree with leaves reshaped to their event shapes.
    """
    if shape_pytree is None:
        raise TypeError("shape_pytree must be provided for pytree conversion.")
    if isinstance(shape_pytree, dict):
        names = _pytree_names_from_dict(shape_pytree, pytree_names)
        shape_spec = _shape_pytree_from_names(shape_pytree, names)
        leaves = _split_and_reshape(value, [shape_spec[name] for name in names])
        return {name: leaf for name, leaf in zip(names, leaves)}
    shape_leaves, shape_def = jax.tree_util.tree_flatten(
        shape_pytree, is_leaf=_is_shape_leaf
    )
    leaves = _split_and_reshape(value, shape_leaves)
    return jax.tree_util.tree_unflatten(shape_def, leaves)


def shape_pytree_from_value(value: Any) -> Any:
    """Return a shape pytree matching the structure of value."""
    if isinstance(value, dict):
        return {name: tuple(jnp.asarray(leaf).shape) for name, leaf in value.items()}
    return jax.tree_util.tree_map(lambda leaf: tuple(jnp.asarray(leaf).shape), value)


class _PytreeBijectionMixin(AbstractBijection):
    """Add pytree support to FlowJAX bijections via a shape spec."""

    shape_pytree: Any | None = None
    pytree_names: tuple[str, ...] | None = None
    _use_flat_params: bool = False
    _pytree_param_ready: bool = False
    _param_store: dict[str, Array] = eqx.field(default_factory=dict)

    def __init_subclass__(cls) -> None:
        return None

    def transform(self, x, condition=None):
        if self._should_use_pytree(x):
            x_array = self._pytree_to_array(x)
            y_array = super().transform(x_array, condition)
            return self._array_to_pytree(y_array)
        return super().transform(x, condition)

    def inverse(self, y, condition=None):
        if self._should_use_pytree(y):
            y_array = self._pytree_to_array(y)
            x_array = super().inverse(y_array, condition)
            return self._array_to_pytree(x_array)
        return super().inverse(y, condition)

    def transform_and_log_det(self, x, condition=None):
        object.__setattr__(self, "_use_flat_params", True)
        try:
            if self._should_use_pytree(x):
                x_array = self._pytree_to_array(x)
                y_array, log_det = super().transform_and_log_det(x_array, condition)
                return self._array_to_pytree(y_array), log_det
            return super().transform_and_log_det(x, condition)
        finally:
            object.__setattr__(self, "_use_flat_params", False)

    def inverse_and_log_det(self, y, condition=None):
        object.__setattr__(self, "_use_flat_params", True)
        try:
            if self._should_use_pytree(y):
                y_array = self._pytree_to_array(y)
                x_array, log_det = super().inverse_and_log_det(y_array, condition)
                return self._array_to_pytree(x_array), log_det
            return super().inverse_and_log_det(y, condition)
        finally:
            object.__setattr__(self, "_use_flat_params", False)

    def _should_use_pytree(self, value: Any) -> bool:
        return self.shape_pytree is not None and not hasattr(value, "shape")

    def _param_to_pytree(self, name: str, flat_value: Array) -> Any:
        if self.shape_pytree is None:
            return flat_value
        return self._array_to_pytree(jnp.asarray(flat_value))

    def _param_value(self, name: str) -> Array:
        unwrapped = unwrap(self)
        store = object.__getattribute__(unwrapped, "_param_store")
        if name in store:
            return unwrap(store[name])
        param_name = f"_{name}"
        try:
            return unwrap(object.__getattribute__(unwrapped, param_name))
        except AttributeError:
            pass
        return unwrap(getattr(unwrapped, name))

    def _param_names(self) -> tuple[str, ...]:
        try:
            return object.__getattribute__(self, "_pytree_param_names")
        except AttributeError:
            return ()

    def __getattribute__(self, name: str) -> Any:
        if name.startswith("_"):
            if name[1:] in object.__getattribute__(self, "_param_names")():
                store = object.__getattribute__(self, "_param_store")
                if name[1:] in store:
                    return store[name[1:]]
            return object.__getattribute__(self, name)
        ready = object.__getattribute__(self, "_pytree_param_ready")
        if not isinstance(ready, bool):
            return object.__getattribute__(self, name)
        if not ready:
            return object.__getattribute__(self, name)
        param_names = object.__getattribute__(self, "_param_names")()
        if name in param_names:
            store = object.__getattribute__(self, "_param_store")
            if name not in store and not hasattr(self, f"_{name}"):
                raise AttributeError(f"{name} is not defined on this bijection.")
            if object.__getattribute__(self, "_use_flat_params"):
                return object.__getattribute__(self, "_param_value")(name)
            return object.__getattribute__(self, "_param_to_pytree")(
                name, object.__getattribute__(self, "_param_value")(name)
            )
        return object.__getattribute__(self, name)

    def _pytree_to_array(self, value: Any) -> Array:
        return pytree_to_array(
            value, shape_pytree=self.shape_pytree, pytree_names=self.pytree_names
        )

    def _array_to_pytree(self, value: ArrayLike) -> Any:
        return array_to_pytree(
            value, shape_pytree=self.shape_pytree, pytree_names=self.pytree_names
        )


def make_pytree_bijection(
    bijection_cls: type[AbstractBijection],
    param_names: Sequence[str] | None = None,
) -> type[AbstractBijection]:
    """Create a pytree-compatible variant of a FlowJAX bijection class.

    Args:
        bijection_cls: The base bijection class to wrap.
        param_names: Names of parameters that accept pytree values. If None, defaults
            to ``("loc", "scale")``.

    Returns:
        type[AbstractBijection]: A subclass that accepts pytree inputs and parameters.
    """
    if param_names is None:
        param_names = ("loc", "scale")
    param_names = tuple(param_names)

    class PytreeCompatibleBijection(_PytreeBijectionMixin, bijection_cls):  # type: ignore[misc]
        shape_pytree: Any | None = None
        pytree_names: tuple[str, ...] | None = None
        _pytree_param_names: tuple[str, ...] = param_names
        _pytree_param_info: tuple[tuple[str, str], ...] = tuple(
            (name, f"_{name}") for name in param_names
        )

        def __init__(self, *args, shape_pytree=None, pytree_names=None, **kwargs):
            object.__setattr__(self, "_param_store", {})
            object.__setattr__(self, "_pytree_param_ready", False)
            self.shape_pytree = shape_pytree
            self.pytree_names = tuple(pytree_names) if pytree_names is not None else None
            if self.shape_pytree is not None:
                for public_name, _ in self._pytree_param_info:
                    if public_name in kwargs:
                        value = kwargs[public_name]
                        if hasattr(value, "shape"):
                            raise TypeError(
                                f"{public_name} must be a pytree when shape_pytree is provided."
                            )
                        flat_value = self._pytree_to_array(value)
                        kwargs[public_name] = flat_value
                        object.__getattribute__(self, "_param_store")[public_name] = (
                            flat_value
                        )
            bijection_cls.__init__(self, *args, **kwargs)
            if self.shape_pytree is not None:
                for public_name, storage_name in self._pytree_param_info:
                    try:
                        value = object.__getattribute__(self, public_name)
                    except AttributeError:
                        continue
                    object.__getattribute__(self, "_param_store")[public_name] = value
                    object.__setattr__(self, storage_name, value)
                    object.__setattr__(self, public_name, None)
                object.__setattr__(self, "_pytree_param_ready", True)
                total = _total_size(self.shape_pytree, self.pytree_names)
                if self.shape != (total,):
                    raise ValueError(
                        "Pytree event size does not match bijection shape."
                    )
            if self.shape_pytree is None and self.pytree_names is not None:
                if self.shape == (len(self.pytree_names),):
                    self.shape_pytree = {name: () for name in self.pytree_names}
                else:
                    raise ValueError(
                        "shape_pytree must be provided unless shape matches pytree_names length."
                    )

    PytreeCompatibleBijection.__name__ = bijection_cls.__name__
    PytreeCompatibleBijection.__qualname__ = bijection_cls.__qualname__
    for method_name in ("transform_and_log_det", "inverse_and_log_det"):
        method = getattr(PytreeCompatibleBijection, method_name)
        if hasattr(method, "__wrapped__"):
            setattr(PytreeCompatibleBijection, method_name, method.__wrapped__)
    return PytreeCompatibleBijection


def _is_tuple_of_ints(value: Any) -> bool:
    return isinstance(value, tuple) and all(isinstance(item, int) for item in value)


class PytreeDistribution(AbstractDistribution):
    """Wrapper to allow pytree event/sample structures for distributions."""

    dist: AbstractDistribution
    shape_pytree: Any | None
    pytree_names: tuple[str, ...] | None
    shape: tuple[int, ...]
    cond_shape: tuple[int, ...] | None

    def __init__(
        self,
        dist: AbstractDistribution,
        *,
        shape_pytree: Any | None = None,
        pytree_names: Sequence[str] | None = None,
    ):
        self.dist = dist
        self.shape = dist.shape
        self.cond_shape = dist.cond_shape
        self.shape_pytree = shape_pytree
        self.pytree_names = tuple(pytree_names) if pytree_names is not None else None

    def _event_to_array(self, value: Any) -> Array:
        if self.shape_pytree is None:
            return jnp.asarray(value)
        return pytree_to_array(
            value, shape_pytree=self.shape_pytree, pytree_names=self.pytree_names
        )

    def _event_from_array(self, value: ArrayLike) -> Any:
        if self.shape_pytree is None:
            return value
        return array_to_pytree(
            value, shape_pytree=self.shape_pytree, pytree_names=self.pytree_names
        )

    def _log_prob(self, x: Array, condition: Array | None = None) -> Array:
        return self.dist._log_prob(x, condition)

    def _sample(self, key: PRNGKeyArray, condition: Array | None = None) -> Array:
        return self.dist._sample(key, condition)

    def _sample_and_log_prob(
        self, key: PRNGKeyArray, condition: Array | None = None
    ) -> tuple[Array, Array]:
        return self.dist._sample_and_log_prob(key, condition)

    def log_prob(self, x: Any, condition: ArrayLike | None = None) -> Any:
        if self.shape_pytree is not None and not hasattr(x, "shape"):
            try:
                flat = self._event_to_array(x)
            except (TypeError, ValueError, KeyError):
                return jax.tree_util.tree_map(
                    lambda leaf: self.log_prob(leaf, condition),
                    x,
                    is_leaf=self._is_event_pytree,
                )
            else:
                return self.dist.log_prob(flat, condition)
        if not hasattr(x, "shape"):
            return jax.tree_util.tree_map(
                lambda leaf: self.dist.log_prob(leaf, condition), x
            )
        return self.dist.log_prob(x, condition)

    def cdf(self, x: Any) -> Any:
        """Evaluate the cumulative distribution function."""
        if self.shape_pytree is not None and not hasattr(x, "shape"):
            try:
                flat = self._event_to_array(x)
            except (TypeError, ValueError, KeyError):
                return jax.tree_util.tree_map(
                    lambda leaf: self.cdf(leaf),
                    x,
                    is_leaf=self._is_event_pytree,
                )
            else:
                return self.dist.cdf(flat)
        if not hasattr(x, "shape"):
            return jax.tree_util.tree_map(lambda leaf: self.dist.cdf(leaf), x)
        return self.dist.cdf(x)

    def icdf(self, q: Any) -> Any:
        """Evaluate the inverse cumulative distribution function."""
        if self.shape_pytree is not None and not hasattr(q, "shape"):
            try:
                flat = self._event_to_array(q)
            except (TypeError, ValueError, KeyError):
                return jax.tree_util.tree_map(
                    lambda leaf: self.icdf(leaf),
                    q,
                    is_leaf=self._is_event_pytree,
                )
            else:
                return self.dist.icdf(flat)
        if not hasattr(q, "shape"):
            return jax.tree_util.tree_map(lambda leaf: self.dist.icdf(leaf), q)
        return self.dist.icdf(q)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.dist, name)

    def _is_event_pytree(self, value: Any) -> bool:
        if self.shape_pytree is None or hasattr(value, "shape"):
            return False
        try:
            self._event_to_array(value)
        except (TypeError, ValueError, KeyError):
            return False
        return True

    def _swap_outer_event_pytree(
        self,
        samples: Any,
        outer_treedef: jax.tree_util.PyTreeDef,
    ) -> Any:
        outer_leaves = jax.tree_util.tree_leaves(
            samples, is_leaf=self._is_event_pytree
        )
        if not outer_leaves:
            return samples
        event_treedef = jax.tree_util.tree_structure(outer_leaves[0])
        event_leaves = [jax.tree_util.tree_leaves(leaf) for leaf in outer_leaves]
        swapped = [
            jax.tree_util.tree_unflatten(
                outer_treedef, [leaf_set[idx] for leaf_set in event_leaves]
            )
            for idx in range(len(event_leaves[0]))
        ]
        return jax.tree_util.tree_unflatten(event_treedef, swapped)

    def sample(
        self,
        key: PRNGKeyArray,
        sample_shape: Any = (),
        condition: ArrayLike | None = None,
        *,
        sample_as_outer_pytree: bool = True,
    ) -> Any:
        if _is_tuple_of_ints(sample_shape):
            samples = self.dist.sample(key, sample_shape, condition)
            return self._event_from_array(samples)
        leaves, treedef = jax.tree_util.tree_flatten(
            sample_shape, is_leaf=_is_tuple_of_ints
        )
        if not all(_is_tuple_of_ints(leaf) for leaf in leaves):
            raise TypeError("sample_shape pytree leaves must be tuples of ints.")
        keys = jr.split(key, len(leaves))
        samples = [
            self._event_from_array(self.dist.sample(k, leaf, condition))
            for k, leaf in zip(keys, leaves)
        ]
        outer = jax.tree_util.tree_unflatten(treedef, samples)
        if self.shape_pytree is None or sample_as_outer_pytree:
            return outer
        return self._swap_outer_event_pytree(outer, treedef)

    def sample_and_log_prob(
        self,
        key: PRNGKeyArray,
        sample_shape: Any = (),
        condition: ArrayLike | None = None,
    ) -> tuple[Any, Any]:
        if _is_tuple_of_ints(sample_shape):
            samples, log_prob = self.dist.sample_and_log_prob(
                key, sample_shape, condition
            )
            return self._event_from_array(samples), log_prob
        leaves, treedef = jax.tree_util.tree_flatten(
            sample_shape, is_leaf=_is_tuple_of_ints
        )
        if not all(_is_tuple_of_ints(leaf) for leaf in leaves):
            raise TypeError("sample_shape pytree leaves must be tuples of ints.")
        keys = jr.split(key, len(leaves))
        results = [
            self.sample_and_log_prob(k, leaf, condition) for k, leaf in zip(keys, leaves)
        ]
        samples = [item[0] for item in results]
        log_probs = [item[1] for item in results]
        return (
            jax.tree_util.tree_unflatten(treedef, samples),
            jax.tree_util.tree_unflatten(treedef, log_probs),
        )


def make_pytree_distribution(
    dist_cls: type[AbstractDistribution],
    param_names: Sequence[str],
) -> type[PytreeDistribution]:
    """Return a wrapper class that accepts pytree parameters.

    Args:
        dist_cls: The base distribution class to wrap.
        param_names: Parameter names that accept pytree values.

    Returns:
        type[PytreeDistribution]: A distribution wrapper with pytree parameters.
    """

    class PytreeWrappedDistribution(PytreeDistribution):
        def __init__(self, *args, shape_pytree=None, pytree_names=None, **kwargs):
            def _is_scalar_param(value: Any) -> bool:
                if isinstance(value, (list, tuple, dict)):
                    return False
                if hasattr(value, "shape"):
                    return jnp.shape(value) == ()
                return True

            params = dict(kwargs)
            inferred_shape_pytree = shape_pytree
            for name in param_names:
                if name not in params:
                    continue
                value = params[name]
                if inferred_shape_pytree is None and _is_scalar_param(value):
                    continue
                if not hasattr(value, "shape"):
                    inferred = shape_pytree_from_value(value)
                    if inferred_shape_pytree is None:
                        inferred_shape_pytree = inferred
                    elif inferred_shape_pytree != inferred:
                        raise ValueError(
                            "Pytree parameter structures do not match for "
                            f"{dist_cls.__name__}."
                        )
                    params[name] = pytree_to_array(
                        value,
                        shape_pytree=inferred_shape_pytree,
                        pytree_names=pytree_names,
                    )
            dist = dist_cls(*args, **params)
            if inferred_shape_pytree is not None:
                total = _total_size(inferred_shape_pytree, pytree_names)
                if dist.shape != (total,):
                    raise ValueError(
                        "Inferred pytree event size does not match distribution shape."
                    )
            super().__init__(
                dist,
                shape_pytree=inferred_shape_pytree,
                pytree_names=pytree_names,
            )

    PytreeWrappedDistribution.__name__ = dist_cls.__name__
    PytreeWrappedDistribution.__qualname__ = dist_cls.__qualname__
    return PytreeWrappedDistribution


from flowjax import bijections as _pytree_bijections
from flowjax import distributions as _pytree_distributions

_pytree_bijections._enable_pytree_bijections(make_pytree_bijection)
_pytree_distributions._enable_pytree_distributions(make_pytree_distribution)
