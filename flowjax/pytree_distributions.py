"""PyTree wrappers for independent distributions.

Design Doc
Summary:
    Provide a wrapper for pytrees of independent distributions. The wrapper
    treats the pytree structure as a "meta-batch" and supports optional batch
    pytrees that come from distribution parameters. This enables sampling and
    evaluation across heterogeneous distribution families with consistent
    pytree-shaped inputs and outputs.

Concepts:
    - Meta-batch structure: The pytree shape of ``distributions``. Each leaf is
      an independent distribution (or ``None``).
    - Batch pytree: If distributions define ``shape_pytree``, then those shapes
      define an optional batch pytree structure shared across leaves.
    - Sample shape: Either a tuple of ints (standard sample shape) or a pytree
      of ints/tuples that acts as a meta-batch over samples.
    - Axis ordering flags:
        - ``batch_as_outer_pytree``: Whether batch pytree is returned outside
          the meta-batch pytree.
        - ``sample_as_outer_pytree``: Whether sample-shape pytree is returned
          outside the meta-batch pytree.
        - ``sample_as_outer_array_dim``: Whether sample dimensions appear before
          or after batch dimensions in array outputs.

Data model:
    - ``distributions`` stores the meta-batch pytree.
    - ``_meta_def`` caches the meta-batch PyTreeDef.
    - ``_batch_def`` is derived from ``shape_pytree`` when present and shared.
    - ``_has_empty_leaves`` tracks ``None`` leaves so evaluation can be guarded.

Behavior:
    - Sampling:
        - Tuple sample shapes call into each leaf distribution, then optionally
          reorder array axes via ``sample_as_outer_array_dim``.
        - Pytree sample shapes are handled by recursively sampling each leaf and
          then transposing the sample pytree relative to the meta-batch pytree
          based on ``sample_as_outer_pytree``.
    - log_prob/cdf/icdf:
        - Inputs are first coerced into the meta-batch structure. If a batch
          pytree input is provided, it is transposed into meta-batch order.
        - Each leaf is evaluated independently. Batch pytree leaves are handled
          by mapping across the batch structure and reassembling the result.
    - combine:
        - ``combine_pytrees_of_independent_distributions`` merges multiple
          wrappers by filling ``None`` leaves, requiring matching meta-batch
          structures and ``batch_as_outer_pytree`` flags.

Validation and errors:
    - Empty pytrees are rejected at construction.
    - Leaves must be ``AbstractDistribution`` or ``None``.
    - Mixed ``shape_pytree`` presence across leaves is rejected.
    - Mismatched batch pytree structures are rejected.
    - Evaluation methods raise when ``None`` leaves are present.

Limitations and assumptions:
    - No dependence is introduced between leaves. Each leaf distribution is
      treated independently.
    - ``shape_pytree`` is assumed to be consistent across non-``None`` leaves.
    - Conditional behavior is delegated to each leaf distribution.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
import inspect

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import ArrayLike, PRNGKeyArray, PyTree

from flowjax.distributions import AbstractDistribution
from flowjax.pytree import array_to_pytree


def _is_tuple_of_ints(value: Any) -> bool:
    return isinstance(value, tuple) and all(isinstance(item, int) for item in value)


def _is_sample_shape_leaf(value: Any) -> bool:
    return isinstance(value, int) or _is_tuple_of_ints(value)


def _normalize_sample_shape_leaf(value: Any) -> tuple[int, ...]:
    if isinstance(value, int):
        return (value,)
    return value


def _is_shape_leaf(value: Any) -> bool:
    if isinstance(value, (tuple, list)):
        return all(isinstance(item, int) for item in value)
    return False


def _is_distribution_leaf(value: Any) -> bool:
    return value is None or isinstance(value, AbstractDistribution)


def _shape_pytree_def(shape_pytree: Any) -> jax.tree_util.PyTreeDef:
    return jax.tree_util.tree_structure(shape_pytree, is_leaf=_is_shape_leaf)


class PyTreeOfIndependentDistributions(eqx.Module):
    """Wrap a pytree of independent distributions.

    This is a convenience wrapper for working with pytrees of independent
    distributions; no dependence is introduced between distributions.
    """

    distributions: PyTree
    batch_as_outer_pytree: bool = eqx.field(static=True)
    _meta_def: jax.tree_util.PyTreeDef = eqx.field(static=True)
    _batch_def: jax.tree_util.PyTreeDef | None = eqx.field(static=True)
    _has_empty_leaves: bool = eqx.field(static=True)

    def __init__(
        self,
        distributions: PyTree,
        *,
        batch_as_outer_pytree: bool = True,
    ) -> None:
        leaves, meta_def = jax.tree_util.tree_flatten(
            distributions, is_leaf=_is_distribution_leaf
        )
        if not leaves:
            raise ValueError("distributions pytree must contain at least one leaf.")
        if not all(
            leaf is None or isinstance(leaf, AbstractDistribution) for leaf in leaves
        ):
            raise TypeError(
                "All leaves in distributions must be AbstractDistribution or None."
            )

        shape_pytrees = [
            getattr(leaf, "shape_pytree", None)
            for leaf in leaves
            if leaf is not None
        ]
        if any(shape is not None for shape in shape_pytrees):
            if any(shape is None for shape in shape_pytrees):
                raise ValueError(
                    "All distributions must define shape_pytree when any do."
                )
            first_shape = shape_pytrees[0]
            base_def = _shape_pytree_def(first_shape)
            for shape in shape_pytrees[1:]:
                if _shape_pytree_def(shape) != base_def:
                    raise ValueError(
                        "Pytree distribution structures do not match across leaves."
                    )
            shape_leaves, _ = jax.tree_util.tree_flatten(
                first_shape, is_leaf=_is_shape_leaf
            )
            batch_def = None if len(shape_leaves) <= 1 else base_def
        else:
            batch_def = None

        self.distributions = distributions
        self.batch_as_outer_pytree = batch_as_outer_pytree
        self._meta_def = meta_def
        self._batch_def = batch_def
        self._has_empty_leaves = any(leaf is None for leaf in leaves)

    def _assert_no_empty_leaves(self) -> None:
        if self._has_empty_leaves:
            raise ValueError("Distributions contain None leaves; cannot evaluate.")

    def _is_meta_leaf(self, value: Any) -> bool:
        if self._meta_def.num_leaves == 1:
            return True
        if self._batch_def is None:
            return False
        try:
            return jax.tree_util.tree_structure(value) == self._batch_def
        except Exception:
            return False

    def _flatten_meta(self, value: Any) -> list[Any]:
        leaves, treedef = jax.tree_util.tree_flatten(
            value, is_leaf=self._is_meta_leaf
        )
        if treedef != self._meta_def:
            raise ValueError("Input pytree does not match meta-batch structure.")
        return list(leaves)

    def _coerce_leaf(self, dist: AbstractDistribution, leaf: Any) -> Any:
        if isinstance(leaf, (dict, tuple, list)) and not hasattr(leaf, "shape"):
            return leaf
        if dist.shape != (1,):
            return leaf
        arr = jnp.asarray(leaf)
        if arr.ndim == 0:
            return arr.reshape((1,))
        if arr.ndim == 1 and arr.shape != (1,):
            return arr.reshape(arr.shape + (1,))
        return leaf

    def _squeeze_leaf(self, dist: AbstractDistribution, leaf: Any) -> Any:
        if isinstance(leaf, (dict, tuple, list)) and not hasattr(leaf, "shape"):
            return leaf
        if dist.shape != (1,):
            return leaf
        arr = jnp.asarray(leaf)
        if arr.shape != () and arr.shape[-1] == 1:
            return jnp.squeeze(arr, axis=-1)
        return leaf

    def _condition_leaves(self, condition: Any) -> list[Any]:
        if condition is None:
            return [None] * self._meta_def.num_leaves
        try:
            leaves, treedef = jax.tree_util.tree_flatten(
                condition, is_leaf=self._is_meta_leaf
            )
        except Exception:
            return [condition] * self._meta_def.num_leaves
        if treedef == self._meta_def:
            return list(leaves)
        if len(leaves) == 1:
            return [condition] * self._meta_def.num_leaves
        raise ValueError("Condition pytree does not match meta-batch structure.")

    def _swap_meta_to_batch(self, value: Any) -> Any:
        if self._batch_def is None:
            return value
        return jax.tree_util.tree_transpose(self._meta_def, self._batch_def, value)

    def _swap_batch_to_meta(self, value: Any) -> Any:
        if self._batch_def is None:
            return value
        return jax.tree_util.tree_transpose(self._batch_def, self._meta_def, value)

    def _maybe_swap_input_to_meta(self, value: Any) -> tuple[Any, bool]:
        if self._batch_def is None:
            return value, False
        try:
            return self._swap_batch_to_meta(value), True
        except Exception:
            return value, False

    def _is_batch_pytree(self, value: Any) -> bool:
        if self._batch_def is None:
            return False
        try:
            return jax.tree_util.tree_structure(value) == self._batch_def
        except Exception:
            return False

    def _map_batch(self, fn, value: Any) -> Any:
        if not self._is_batch_pytree(value):
            return fn(value)
        return jax.tree_util.tree_map(fn, value)

    def _batch_ndim(self, dist: AbstractDistribution, condition: Any) -> int:
        if dist.cond_shape is None:
            return 0
        if condition is None or not hasattr(condition, "shape"):
            raise TypeError("Condition array required for conditional distribution.")
        cond_ndim = len(dist.cond_shape)
        if cond_ndim == 0:
            return condition.ndim
        return condition.ndim - cond_ndim

    def _move_sample_axes(
        self, value: Any, sample_ndim: int, batch_ndim: int, dist_ndim: int
    ) -> Any:
        if sample_ndim == 0:
            return value

        def _move(arr: Any) -> Any:
            if not hasattr(arr, "shape"):
                return arr
            total_ndim = arr.ndim
            if total_ndim < sample_ndim + batch_ndim + dist_ndim:
                return arr
            batch_start = sample_ndim
            dist_start = sample_ndim + batch_ndim
            dist_end = dist_start + dist_ndim
            perm = (
                list(range(batch_start, dist_start))
                + list(range(dist_start, dist_end))
                + list(range(0, sample_ndim))
                + list(range(dist_end, total_ndim))
            )
            return jnp.transpose(arr, perm)

        if hasattr(value, "shape"):
            return _move(value)
        return jax.tree_util.tree_map(_move, value)

    def _leaf_distributions(self, dist: AbstractDistribution) -> Any | None:
        shape_pytree = getattr(dist, "shape_pytree", None)
        if shape_pytree is None:
            return None
        base_dist = getattr(dist, "dist", None)
        if base_dist is None:
            return None
        dist_cls = base_dist.__class__
        params = [
            name
            for name in inspect.signature(dist_cls.__init__).parameters
            if name != "self"
        ]
        param_values: list[Any] = []
        for name in params:
            if hasattr(base_dist, name):
                value = getattr(base_dist, name)
            elif hasattr(base_dist, "base_dist") and hasattr(base_dist.base_dist, name):
                value = getattr(base_dist.base_dist, name)
            else:
                return None
            if hasattr(value, "shape"):
                try:
                    value = array_to_pytree(
                        value,
                        shape_pytree=shape_pytree,
                        pytree_names=getattr(dist, "pytree_names", None),
                    )
                except Exception:
                    return None
            param_values.append(value)

        def _build_leaf(*leaf_params):
            kwargs = {name: val for name, val in zip(params, leaf_params, strict=True)}
            return dist_cls(**kwargs)

        return jax.tree_util.tree_map(_build_leaf, *param_values)

    def _sample_with_tuple(
        self,
        key: PRNGKeyArray,
        sample_shape: tuple[int, ...],
        condition: ArrayLike | PyTree | None,
        sample_as_outer_array_dim: bool,
    ) -> Any:
        dist_leaves, _ = jax.tree_util.tree_flatten(
            self.distributions, is_leaf=_is_distribution_leaf
        )
        cond_leaves = self._condition_leaves(condition)
        keys = jr.split(key, len(dist_leaves))
        samples = []
        for dist, k, cond in zip(dist_leaves, keys, cond_leaves, strict=True):
            sample = dist.sample(k, sample_shape, cond)
            if sample_as_outer_array_dim:
                sample = self._move_sample_axes(
                    sample,
                    len(sample_shape),
                    self._batch_ndim(dist, cond),
                    len(dist.shape),
                )
            samples.append(sample)
        result = jax.tree_util.tree_unflatten(self._meta_def, samples)
        if self.batch_as_outer_pytree:
            return self._swap_meta_to_batch(result)
        return result

    def sample(
        self,
        key: PRNGKeyArray,
        sample_shape: Any = (),
        condition: ArrayLike | PyTree | None = None,
        *,
        sample_as_outer_pytree: bool = True,
        sample_as_outer_array_dim: bool = True,
    ) -> Any:
        """Sample from the pytree of independent distributions."""
        self._assert_no_empty_leaves()
        if isinstance(sample_shape, int):
            sample_shape = (sample_shape,)
        if _is_tuple_of_ints(sample_shape):
            return self._sample_with_tuple(
                key, sample_shape, condition, sample_as_outer_array_dim
            )

        leaves, treedef = jax.tree_util.tree_flatten(
            sample_shape, is_leaf=_is_sample_shape_leaf
        )
        if not leaves:
            raise ValueError("sample_shape pytree must contain at least one leaf.")
        if not all(_is_sample_shape_leaf(leaf) for leaf in leaves):
            raise TypeError("sample_shape pytree leaves must be int or tuple of ints.")
        keys = jr.split(key, len(leaves))
        samples = [
            self._sample_with_tuple(
                k,
                _normalize_sample_shape_leaf(leaf),
                condition,
                sample_as_outer_array_dim,
            )
            for k, leaf in zip(keys, leaves, strict=True)
        ]
        outer = jax.tree_util.tree_unflatten(treedef, samples)
        if sample_as_outer_pytree:
            return outer
        inner_def = jax.tree_util.tree_structure(samples[0])
        return jax.tree_util.tree_transpose(treedef, inner_def, outer)

    def log_prob(self, x: Any, condition: ArrayLike | PyTree | None = None) -> Any:
        """Evaluate log_prob for each distribution independently."""
        self._assert_no_empty_leaves()
        x_meta, swapped = self._maybe_swap_input_to_meta(x)
        x_leaves = self._flatten_meta(x_meta)
        dist_leaves, _ = jax.tree_util.tree_flatten(
            self.distributions, is_leaf=_is_distribution_leaf
        )
        cond_leaves = self._condition_leaves(condition)
        log_probs = []
        for dist, x_leaf, cond in zip(dist_leaves, x_leaves, cond_leaves, strict=True):
            if self._is_batch_pytree(x_leaf):
                leaf_dists = self._leaf_distributions(dist)
                if leaf_dists is not None:
                    log_probs.append(
                        jax.tree_util.tree_map(
                            lambda leaf_dist, leaf_value: leaf_dist.log_prob(
                                self._coerce_leaf(leaf_dist, leaf_value), cond
                            ),
                            leaf_dists,
                            x_leaf,
                            is_leaf=_is_distribution_leaf,
                        )
                    )
                    continue
            log_probs.append(
                self._map_batch(
                    lambda leaf: dist.log_prob(self._coerce_leaf(dist, leaf), cond),
                    x_leaf,
                )
            )
        result = jax.tree_util.tree_unflatten(self._meta_def, log_probs)
        if swapped:
            return self._swap_meta_to_batch(result)
        return result

    def cdf(self, x: Any) -> Any:
        """Evaluate cdf for each distribution independently."""
        self._assert_no_empty_leaves()
        x_meta, swapped = self._maybe_swap_input_to_meta(x)
        x_leaves = self._flatten_meta(x_meta)
        dist_leaves, _ = jax.tree_util.tree_flatten(
            self.distributions, is_leaf=_is_distribution_leaf
        )
        cdfs = []
        for dist, x_leaf in zip(dist_leaves, x_leaves, strict=True):
            if self._is_batch_pytree(x_leaf):
                leaf_dists = self._leaf_distributions(dist)
                if leaf_dists is not None:
                    cdfs.append(
                        jax.tree_util.tree_map(
                            lambda leaf_dist, leaf_value: self._squeeze_leaf(
                                leaf_dist,
                                leaf_dist.cdf(
                                    self._coerce_leaf(leaf_dist, leaf_value)
                                ),
                            ),
                            leaf_dists,
                            x_leaf,
                            is_leaf=_is_distribution_leaf,
                        )
                    )
                    continue
            cdfs.append(
                self._map_batch(
                    lambda leaf: self._squeeze_leaf(
                        dist, dist.cdf(self._coerce_leaf(dist, leaf))
                    ),
                    x_leaf,
                )
            )
        result = jax.tree_util.tree_unflatten(self._meta_def, cdfs)
        if swapped:
            return self._swap_meta_to_batch(result)
        return result

    def icdf(self, q: Any) -> Any:
        """Evaluate icdf for each distribution independently."""
        self._assert_no_empty_leaves()
        q_meta, swapped = self._maybe_swap_input_to_meta(q)
        q_leaves = self._flatten_meta(q_meta)
        dist_leaves, _ = jax.tree_util.tree_flatten(
            self.distributions, is_leaf=_is_distribution_leaf
        )
        icdfs = []
        for dist, q_leaf in zip(dist_leaves, q_leaves, strict=True):
            if self._is_batch_pytree(q_leaf):
                leaf_dists = self._leaf_distributions(dist)
                if leaf_dists is not None:
                    icdfs.append(
                        jax.tree_util.tree_map(
                            lambda leaf_dist, leaf_value: self._squeeze_leaf(
                                leaf_dist,
                                leaf_dist.icdf(
                                    self._coerce_leaf(leaf_dist, leaf_value)
                                ),
                            ),
                            leaf_dists,
                            q_leaf,
                            is_leaf=_is_distribution_leaf,
                        )
                    )
                    continue
            icdfs.append(
                self._map_batch(
                    lambda leaf: self._squeeze_leaf(
                        dist, dist.icdf(self._coerce_leaf(dist, leaf))
                    ),
                    q_leaf,
                )
            )
        result = jax.tree_util.tree_unflatten(self._meta_def, icdfs)
        if swapped:
            return self._swap_meta_to_batch(result)
        return result

    def sample_and_log_prob(
        self,
        key: PRNGKeyArray,
        sample_shape: Any = (),
        condition: ArrayLike | PyTree | None = None,
        *,
        sample_as_outer_pytree: bool = True,
        sample_as_outer_array_dim: bool = True,
    ) -> tuple[Any, Any]:
        """Sample and compute log_prob for each distribution independently."""
        self._assert_no_empty_leaves()
        if isinstance(sample_shape, int):
            sample_shape = (sample_shape,)
        if _is_tuple_of_ints(sample_shape):
            dist_leaves, _ = jax.tree_util.tree_flatten(
                self.distributions, is_leaf=_is_distribution_leaf
            )
            cond_leaves = self._condition_leaves(condition)
            keys = jr.split(key, len(dist_leaves))
            samples = []
            log_probs = []
            for dist, k, cond in zip(dist_leaves, keys, cond_leaves, strict=True):
                # For batch pytrees, we need to handle each leaf separately
                if self._batch_def is not None:
                    leaf_dists = self._leaf_distributions(dist)
                    if leaf_dists is not None:
                        # Sample each batch leaf separately
                        leaf_samples = []
                        leaf_log_probs = []
                        leaf_keys = jr.split(k, self._batch_def.num_leaves)
                        leaf_keys_list = [
                            leaf_keys[i] for i in range(self._batch_def.num_leaves)
                        ]
                        leaf_dist_list = jax.tree_util.tree_leaves(
                            leaf_dists, is_leaf=_is_distribution_leaf
                        )
                        for leaf_dist, leaf_key in zip(leaf_dist_list, leaf_keys_list, strict=True):
                            s = leaf_dist.sample(leaf_key, sample_shape, cond)
                            lp = leaf_dist.log_prob(s, cond)
                            if sample_as_outer_array_dim:
                                s = self._move_sample_axes(
                                    s,
                                    len(sample_shape),
                                    self._batch_ndim(leaf_dist, cond),
                                    len(leaf_dist.shape),
                                )
                                # lp has shape (sample_shape,) but we need it to match s's structure
                                # s has shape (batch, dist, sample) after moving axes
                                # We need lp to have shape (batch, sample)
                                # So expand lp to (sample_shape + batch_shape) then move axes
                                if lp.ndim == len(sample_shape) and s.ndim > len(sample_shape):
                                    # Expand lp to include batch dimensions
                                    batch_shape = s.shape[len(sample_shape) : -len(leaf_dist.shape)]
                                    if batch_shape:
                                        # Reshape lp from (sample,) to (sample, 1, 1, ...) then broadcast
                                        lp = jnp.broadcast_to(
                                            lp[(...,) + (None,) * len(batch_shape)],
                                            sample_shape + batch_shape,
                                        )
                                lp = self._move_sample_axes(
                                    lp,
                                    len(sample_shape),
                                    self._batch_ndim(leaf_dist, cond),
                                    0,
                                )
                            leaf_samples.append(s)
                            leaf_log_probs.append(lp)
                        samples.append(
                            jax.tree_util.tree_unflatten(self._batch_def, leaf_samples)
                        )
                        log_probs.append(
                            jax.tree_util.tree_unflatten(self._batch_def, leaf_log_probs)
                        )
                        continue
                # Non-batch pytree case
                s, lp = dist.sample_and_log_prob(k, sample_shape, cond)
                if sample_as_outer_array_dim:
                    s = self._move_sample_axes(
                        s,
                        len(sample_shape),
                        self._batch_ndim(dist, cond),
                        len(dist.shape),
                    )
                    lp = self._move_sample_axes(
                        lp,
                        len(sample_shape),
                        self._batch_ndim(dist, cond),
                        0,  # log_prob has no distribution dims
                    )
                samples.append(s)
                log_probs.append(lp)
            samples_tree = jax.tree_util.tree_unflatten(self._meta_def, samples)
            log_probs_tree = jax.tree_util.tree_unflatten(self._meta_def, log_probs)
            if self.batch_as_outer_pytree:
                return (
                    self._swap_meta_to_batch(samples_tree),
                    self._swap_meta_to_batch(log_probs_tree),
                )
            return samples_tree, log_probs_tree

        leaves, treedef = jax.tree_util.tree_flatten(
            sample_shape, is_leaf=_is_sample_shape_leaf
        )
        if not leaves:
            raise ValueError("sample_shape pytree must contain at least one leaf.")
        if not all(_is_sample_shape_leaf(leaf) for leaf in leaves):
            raise TypeError("sample_shape pytree leaves must be int or tuple of ints.")
        keys = jr.split(key, len(leaves))
        results = [
            self.sample_and_log_prob(
                k,
                _normalize_sample_shape_leaf(leaf),
                condition,
                sample_as_outer_pytree=True,
                sample_as_outer_array_dim=sample_as_outer_array_dim,
            )
            for k, leaf in zip(keys, leaves, strict=True)
        ]
        samples = [item[0] for item in results]
        log_probs = [item[1] for item in results]
        outer_samples = jax.tree_util.tree_unflatten(treedef, samples)
        outer_log_probs = jax.tree_util.tree_unflatten(treedef, log_probs)
        if sample_as_outer_pytree:
            return outer_samples, outer_log_probs
        inner_def = jax.tree_util.tree_structure(samples[0])
        return (
            jax.tree_util.tree_transpose(treedef, inner_def, outer_samples),
            jax.tree_util.tree_transpose(treedef, inner_def, outer_log_probs),
        )


def combine_pytrees_of_independent_distributions(
    *distributions: PyTreeOfIndependentDistributions,
) -> PyTreeOfIndependentDistributions:
    """Combine PyTreeOfIndependentDistributions using equinox-style merging."""
    if not distributions:
        raise ValueError("At least one distribution must be provided.")
    meta_defs = {dist._meta_def for dist in distributions}
    if len(meta_defs) != 1:
        raise ValueError("Meta-batch structures do not match across distributions.")
    batch_flags = {dist.batch_as_outer_pytree for dist in distributions}
    if len(batch_flags) != 1:
        raise ValueError("batch_as_outer_pytree settings do not match.")
    leaves_by_dist = [
        jax.tree_util.tree_flatten(dist.distributions, is_leaf=_is_distribution_leaf)[0]
        for dist in distributions
    ]
    combined_leaves: list[Any] = []
    for leaf_group in zip(*leaves_by_dist, strict=True):
        non_empty = [leaf for leaf in leaf_group if leaf is not None]
        if len(non_empty) == 0:
            combined_leaves.append(None)
        elif len(non_empty) == 1:
            combined_leaves.append(non_empty[0])
        else:
            raise ValueError("Conflicting non-None distributions in combine.")
    combined = jax.tree_util.tree_unflatten(
        distributions[0]._meta_def, combined_leaves
    )
    return PyTreeOfIndependentDistributions(
        combined, batch_as_outer_pytree=distributions[0].batch_as_outer_pytree
    )
