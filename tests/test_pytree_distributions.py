import jax
import jax.numpy as jnp
import jax.random as jr

from flowjax.distributions import Normal, Uniform
from flowjax.pytree import PytreeDistribution, pytree_to_array


def test_pytree_normal_sample_and_log_prob():
    shape_pytree = {"a": (2,), "b": (1,)}
    loc = {"a": jnp.zeros(2), "b": jnp.ones(1)}
    scale = {"a": jnp.ones(2), "b": jnp.full((1,), 2.0)}
    dist = Normal(
        loc=loc,
        scale=scale,
        shape_pytree=shape_pytree,
        pytree_names=("a", "b"),
    )

    samples = dist.sample(jr.key(0), sample_shape=(3,))
    assert samples["a"].shape == (3, 2)
    assert samples["b"].shape == (3, 1)

    x = {"a": jnp.zeros(2), "b": jnp.ones(1)}
    log_prob = dist.log_prob(x)
    flat_loc = pytree_to_array(loc, shape_pytree=shape_pytree, pytree_names=("a", "b"))
    flat_scale = pytree_to_array(
        scale, shape_pytree=shape_pytree, pytree_names=("a", "b")
    )
    flat_x = pytree_to_array(x, shape_pytree=shape_pytree, pytree_names=("a", "b"))
    base = Normal(flat_loc, flat_scale)
    assert jnp.allclose(log_prob, base.log_prob(flat_x))


def test_pytree_sample_shape_for_array_event():
    base = Normal(loc=jnp.zeros((2,)), scale=jnp.ones((2,)))
    dist = PytreeDistribution(base, shape_pytree=None)
    sample_shape = {"left": (2,), "right": (3, 4)}
    samples = dist.sample(jr.key(0), sample_shape=sample_shape)
    assert samples["left"].shape == (2, 2)
    assert samples["right"].shape == (3, 4, 2)


def test_pytree_sample_shape_and_event():
    shape_pytree = {"a": (2,), "b": (1,)}
    loc = {"a": jnp.zeros(2), "b": jnp.ones(1)}
    scale = {"a": jnp.ones(2), "b": jnp.full((1,), 2.0)}
    dist = Normal(
        loc=loc,
        scale=scale,
        shape_pytree=shape_pytree,
        pytree_names=("a", "b"),
    )
    sample_shape = {"left": (2,), "right": (3,)}
    samples = dist.sample(jr.key(0), sample_shape=sample_shape)
    assert samples["left"]["a"].shape == (2, 2)
    assert samples["left"]["b"].shape == (2, 1)
    assert samples["right"]["a"].shape == (3, 2)
    assert samples["right"]["b"].shape == (3, 1)

    log_prob = dist.log_prob(samples)
    assert log_prob["left"].shape == (2,)
    assert log_prob["right"].shape == (3,)

    samples2, log_prob2 = dist.sample_and_log_prob(jr.key(1), sample_shape=(4,))
    assert samples2["a"].shape == (4, 2)
    assert samples2["b"].shape == (4, 1)
    assert log_prob2.shape == (4,)

    def lp_sum(loc_param):
        alt = Normal(
            loc=loc_param,
            scale=scale,
            shape_pytree=shape_pytree,
            pytree_names=("a", "b"),
        )
        return jnp.sum(alt.log_prob(samples2))

    grads = jax.grad(lp_sum)(loc)
    assert grads["a"].shape == (2,)
    assert grads["b"].shape == (1,)

    samples_swapped = dist.sample(
        jr.key(2), sample_shape={"b": (3, 4)}, sample_as_outer_pytree=False
    )
    assert samples_swapped["a"]["b"].shape == (3, 4, 2)


def test_pytree_uniform_scalar_params_keep_scalar_shape():
    scalar = Uniform(minval=0.0, maxval=1.0)
    assert scalar.base_dist.shape == ()

    vector = Uniform(minval=jnp.array([0.0]), maxval=jnp.array([1.0]))
    assert vector.base_dist.shape == (1,)
