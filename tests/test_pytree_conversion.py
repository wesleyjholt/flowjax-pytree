import jax
import jax.numpy as jnp
import pytest

from flowjax.pytree import array_to_pytree, pytree_to_array, shape_pytree_from_value


def _tree_allclose(a, b):
    assert jax.tree_util.tree_structure(a) == jax.tree_util.tree_structure(b)
    leaves_a = jax.tree_util.tree_leaves(a)
    leaves_b = jax.tree_util.tree_leaves(b)
    for leaf_a, leaf_b in zip(leaves_a, leaves_b):
        assert jnp.allclose(leaf_a, leaf_b)


def test_round_trip_tree():
    value = (jnp.arange(6).reshape(2, 3), (jnp.ones(()), jnp.zeros((4,))))
    shape_pytree = shape_pytree_from_value(value)
    flat = pytree_to_array(value, shape_pytree=shape_pytree)
    restored = array_to_pytree(flat, shape_pytree=shape_pytree)
    _tree_allclose(value, restored)


def test_round_trip_dict():
    value = {"b": jnp.arange(2.0), "a": jnp.ones(())}
    shape_pytree = {"a": (), "b": (2,)}
    flat = pytree_to_array(
        value, shape_pytree=shape_pytree, pytree_names=("a", "b")
    )
    restored = array_to_pytree(
        flat, shape_pytree=shape_pytree, pytree_names=("a", "b")
    )
    _tree_allclose(value, restored)


def test_batch_dims_round_trip():
    value = (jnp.ones((7, 2)), jnp.zeros((7, 3)))
    shape_pytree = ((2,), (3,))
    flat = pytree_to_array(value, shape_pytree=shape_pytree)
    assert flat.shape == (7, 5)
    restored = array_to_pytree(flat, shape_pytree=shape_pytree)
    assert restored[0].shape == (7, 2)
    assert restored[1].shape == (7, 3)


def test_structure_mismatch_raises():
    shape_pytree = ((), (2,))
    value = {"a": jnp.ones(()), "b": jnp.ones((2,))}
    with pytest.raises(ValueError, match="Pytree structure does not match"):
        pytree_to_array(value, shape_pytree=shape_pytree)


def test_leaf_shape_mismatch_raises():
    shape_pytree = ((2,),)
    value = (jnp.ones((3,)),)
    with pytest.raises(ValueError, match="Expected leaf trailing shape"):
        pytree_to_array(value, shape_pytree=shape_pytree)


def test_last_axis_mismatch_raises():
    shape_pytree = ((2,), (3,))
    value = jnp.zeros((4,))
    with pytest.raises(ValueError, match="Expected last axis size"):
        array_to_pytree(value, shape_pytree=shape_pytree)
