import jax
import jax.numpy as jnp
from flowjax.bijections import Affine, Chain, SoftPlus
from flowjax.pytree import pytree_to_array


def _tree_allclose(a, b):
    assert jax.tree_util.tree_structure(a) == jax.tree_util.tree_structure(b)
    leaves_a = jax.tree_util.tree_leaves(a)
    leaves_b = jax.tree_util.tree_leaves(b)
    for leaf_a, leaf_b in zip(leaves_a, leaves_b):
        assert jnp.allclose(leaf_a, leaf_b, atol=1e-6)


def test_affine_pytree_round_trip():
    shape_pytree = {"a": (2,), "b": (3,)}
    loc = {"a": jnp.zeros(2), "b": jnp.ones(3)}
    scale = {"a": jnp.ones(2), "b": jnp.full((3,), 2.0)}
    x = {"a": jnp.arange(2.0), "b": jnp.arange(3.0)}

    bijection = Affine(
        loc=loc,
        scale=scale,
        shape_pytree=shape_pytree,
        pytree_names=("a", "b"),
    )

    y = bijection.transform(x)
    x_rt = bijection.inverse(y)
    _tree_allclose(x, x_rt)

    y2, log_det = bijection.transform_and_log_det(x)
    flat_loc = pytree_to_array(loc, shape_pytree=shape_pytree, pytree_names=("a", "b"))
    flat_scale = pytree_to_array(
        scale, shape_pytree=shape_pytree, pytree_names=("a", "b")
    )
    flat_x = pytree_to_array(x, shape_pytree=shape_pytree, pytree_names=("a", "b"))
    base = Affine(flat_loc, flat_scale)
    base_y, base_log_det = base.transform_and_log_det(flat_x)
    _tree_allclose(y2, y)
    assert jnp.allclose(log_det, base_log_det)
    assert jnp.allclose(
        pytree_to_array(y, shape_pytree=shape_pytree, pytree_names=("a", "b")),
        base_y,
    )


def test_pytree_jit_and_grad():
    shape_pytree = {"a": (2,), "b": (1,)}
    loc = {"a": jnp.zeros(2), "b": jnp.ones(1)}
    scale = {"a": jnp.ones(2), "b": jnp.full((1,), 2.0)}
    x = {"a": jnp.arange(2.0), "b": jnp.ones(1)}
    bijection = Affine(
        loc=loc,
        scale=scale,
        shape_pytree=shape_pytree,
        pytree_names=("a", "b"),
    )
    y = jax.jit(bijection.transform)(x)
    assert jnp.allclose(y["a"], bijection.transform(x)["a"])

    def loss(loc_param):
        bij = Affine(
            loc=loc_param,
            scale=scale,
            shape_pytree=shape_pytree,
            pytree_names=("a", "b"),
        )
        y_val = bij.transform(x)
        return jnp.sum(
            pytree_to_array(
                y_val, shape_pytree=shape_pytree, pytree_names=("a", "b")
            )
        )

    grads = jax.grad(loss)(loc)
    assert grads["a"].shape == (2,)
    assert grads["b"].shape == (1,)


def test_pytree_chain_round_trip():
    shape_pytree = {"a": (2,), "b": (3,)}
    loc = {"a": jnp.zeros(2), "b": jnp.ones(3)}
    scale = {"a": jnp.ones(2), "b": jnp.full((3,), 2.0)}
    x = {"a": jnp.arange(2.0), "b": jnp.arange(3.0)}

    flat_loc = pytree_to_array(loc, shape_pytree=shape_pytree, pytree_names=("a", "b"))
    flat_scale = pytree_to_array(
        scale, shape_pytree=shape_pytree, pytree_names=("a", "b")
    )
    total = flat_loc.shape[-1]
    chain = Chain(
        [Affine(flat_loc, flat_scale), SoftPlus((total,))],
        shape_pytree=shape_pytree,
        pytree_names=("a", "b"),
    )

    y = chain.transform(x)
    x_rt = chain.inverse(y)
    _tree_allclose(x, x_rt)
