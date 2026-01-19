import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from flowjax.distributions import LogNormal, Normal
from flowjax.distributions import AbstractDistribution
from flowjax.pytree_distributions import (
    PyTreeOfIndependentDistributions,
    combine_pytrees_of_independent_distributions,
)


def test_meta_batch_basic_sample_log_prob_cdf_icdf():
    dist = PyTreeOfIndependentDistributions(
        {"a": Normal(loc=1.0, scale=2.0), "b": LogNormal(loc=4.0, scale=2.0)}
    )
    samples = dist.sample(jr.key(0), sample_shape=(3,))
    assert samples["a"].shape == (3,)
    assert samples["b"].shape == (3,)

    log_prob = dist.log_prob({"a": 1.0, "b": 4.0})
    assert log_prob["a"].shape == ()
    assert log_prob["b"].shape == ()

    log_prob_batch = dist.log_prob(
        {"a": jnp.ones(3), "b": jnp.full((3,), 4.0)}
    )
    assert log_prob_batch["a"].shape == (3,)
    assert log_prob_batch["b"].shape == (3,)

    cdf = dist.cdf({"a": 0.0, "b": 4.0})
    assert cdf["a"].shape == ()
    assert cdf["b"].shape == ()

    icdf = dist.icdf({"a": 0.2, "b": 0.8})
    assert icdf["a"].shape == ()
    assert icdf["b"].shape == ()


def test_meta_batch_and_batch_pytree_default_outer():
    dist = PyTreeOfIndependentDistributions(
        {
            "a": Normal(loc={"x": 1.0, "y": 2.0}, scale={"x": 2.0, "y": 3.0}),
            "b": LogNormal(
                loc={"x": 1.0, "y": 2.0}, scale={"x": 1.0, "y": 2.0}
            ),
        }
    )
    samples = dist.sample(jr.key(1), sample_shape=(3,))
    assert samples["x"]["a"].shape == (3,)
    assert samples["x"]["b"].shape == (3,)
    assert samples["y"]["a"].shape == (3,)
    assert samples["y"]["b"].shape == (3,)

    log_prob = dist.log_prob(
        {"x": {"a": 1.0, "b": 4.0}, "y": {"a": 1.0, "b": 4.0}}
    )
    assert log_prob["x"]["a"].shape == ()
    assert log_prob["x"]["b"].shape == ()
    assert log_prob["y"]["a"].shape == ()
    assert log_prob["y"]["b"].shape == ()

    log_prob_batch = dist.log_prob(
        {
            "x": {"a": jnp.ones(3), "b": jnp.full((3,), 4.0)},
            "y": {"a": jnp.ones(3), "b": jnp.full((3,), 4.0)},
        }
    )
    assert log_prob_batch["x"]["a"].shape == (3,)
    assert log_prob_batch["x"]["b"].shape == (3,)


def test_flip_batch_meta_order():
    dist = PyTreeOfIndependentDistributions(
        {
            "a": Normal(loc={"x": 1.0, "y": 2.0}, scale={"x": 2.0, "y": 3.0}),
            "b": LogNormal(
                loc={"x": 1.0, "y": 2.0}, scale={"x": 1.0, "y": 2.0}
            ),
        },
        batch_as_outer_pytree=False,
    )
    samples = dist.sample(jr.key(2), sample_shape=(3,))
    assert samples["a"]["x"].shape == (3,)
    assert samples["a"]["y"].shape == (3,)
    assert samples["b"]["x"].shape == (3,)
    assert samples["b"]["y"].shape == (3,)


def test_sample_shape_pytree_outer_and_inner_ordering():
    dist = PyTreeOfIndependentDistributions(
        {
            "a": Normal(loc={"x": 1.0, "y": 2.0}, scale={"x": 2.0, "y": 3.0}),
            "b": LogNormal(
                loc={"x": 1.0, "y": 2.0}, scale={"x": 1.0, "y": 2.0}
            ),
        }
    )
    sample_shape = {"aa": 3, "bb": 4}
    samples = dist.sample(jr.key(3), sample_shape=sample_shape)
    assert samples["aa"]["x"]["a"].shape == (3,)
    assert samples["aa"]["x"]["b"].shape == (3,)
    assert samples["bb"]["x"]["a"].shape == (4,)
    assert samples["bb"]["x"]["b"].shape == (4,)

    samples_inner = dist.sample(
        jr.key(4), sample_shape=sample_shape, sample_as_outer_pytree=False
    )
    assert samples_inner["x"]["a"]["aa"].shape == (3,)
    assert samples_inner["x"]["a"]["bb"].shape == (4,)
    assert samples_inner["x"]["b"]["aa"].shape == (3,)
    assert samples_inner["x"]["b"]["bb"].shape == (4,)


def test_sample_shape_pytree_with_batch_as_inner():
    dist = PyTreeOfIndependentDistributions(
        {
            "a": Normal(loc={"x": 1.0, "y": 2.0}, scale={"x": 2.0, "y": 3.0}),
            "b": LogNormal(
                loc={"x": 1.0, "y": 2.0}, scale={"x": 1.0, "y": 2.0}
            ),
        },
        batch_as_outer_pytree=False,
    )
    sample_shape = {"aa": 3, "bb": 4}
    samples = dist.sample(jr.key(5), sample_shape=sample_shape)
    assert samples["aa"]["a"]["x"].shape == (3,)
    assert samples["aa"]["b"]["x"].shape == (3,)
    assert samples["bb"]["a"]["x"].shape == (4,)
    assert samples["bb"]["b"]["x"].shape == (4,)

    samples_inner = dist.sample(
        jr.key(6), sample_shape=sample_shape, sample_as_outer_pytree=False
    )
    assert samples_inner["a"]["x"]["aa"].shape == (3,)
    assert samples_inner["a"]["x"]["bb"].shape == (4,)
    assert samples_inner["b"]["x"]["aa"].shape == (3,)
    assert samples_inner["b"]["x"]["bb"].shape == (4,)


def test_array_shapes_broadcast_and_error():
    dist = PyTreeOfIndependentDistributions(
        {
            "a": Normal(
                loc={"x": jnp.ones(2), "y": jnp.ones(2)},
                scale={"x": jnp.ones(2), "y": jnp.ones(2)},
            ),
            "b": LogNormal(
                loc={"x": jnp.ones(2), "y": jnp.ones(2)},
                scale={"x": jnp.ones(2), "y": jnp.ones(2)},
            ),
        }
    )
    sample_shape = {"aa": 3, "bb": 4}
    samples = dist.sample(jr.key(7), sample_shape=sample_shape)
    assert samples["aa"]["x"]["a"].shape == (2, 3)
    assert samples["bb"]["x"]["b"].shape == (2, 4)

    log_prob = dist.log_prob(
        {
            "x": {"a": jnp.ones(2), "b": jnp.ones(2)},
            "y": {"a": jnp.ones(2), "b": jnp.ones(2)},
        }
    )
    assert log_prob["x"]["a"].shape == ()
    assert log_prob["y"]["b"].shape == ()

    with pytest.raises(ValueError):
        dist.log_prob(
            {
                "x": {"a": jnp.ones(3), "b": jnp.ones(4)},
                "y": {"a": jnp.ones(3), "b": jnp.ones(4)},
            }
        )


def test_combine_pytrees_of_independent_distributions():
    d1 = PyTreeOfIndependentDistributions(
        {"a": Normal(loc=1.0, scale=2.0), "b": None, "c": None}
    )
    d2 = PyTreeOfIndependentDistributions(
        {"a": None, "b": LogNormal(loc=4.0, scale=2.0), "c": None}
    )
    with pytest.raises(ValueError):
        d1.sample(jr.key(0), sample_shape=(3,))
    with pytest.raises(ValueError):
        d2.sample(jr.key(0), sample_shape=(3,))

    combined = combine_pytrees_of_independent_distributions(d1, d2)
    with pytest.raises(ValueError):
        combined.sample(jr.key(8), sample_shape=(3,))

    d3 = PyTreeOfIndependentDistributions(
        {"a": None, "b": None, "c": Normal(loc=1.0, scale=2.0)}
    )
    combined_all = combine_pytrees_of_independent_distributions(d1, d2, d3)
    samples_all = combined_all.sample(jr.key(9), sample_shape=(3,))
    assert samples_all["a"].shape == (3,)
    assert samples_all["b"].shape == (3,)
    assert samples_all["c"].shape == (3,)


def test_edge_cases():
    with pytest.raises(ValueError):
        PyTreeOfIndependentDistributions({})

    single = PyTreeOfIndependentDistributions(Normal(loc=1.0, scale=2.0))
    samples = single.sample(jr.key(10), sample_shape=(2,))
    assert samples.shape == (2,)

    mismatched = {
        "a": Normal(loc={"x": 1.0}, scale={"x": 2.0}),
        "b": Normal(loc={"x": 1.0, "y": 2.0}, scale={"x": 2.0, "y": 3.0}),
    }
    with pytest.raises(ValueError):
        PyTreeOfIndependentDistributions(mismatched)

    d1 = PyTreeOfIndependentDistributions({"a": Normal(loc=1.0, scale=2.0)})
    d2 = PyTreeOfIndependentDistributions({"a": Normal(loc=1.0, scale=2.0), "b": Normal(loc=1.0, scale=2.0)})
    with pytest.raises(ValueError):
        combine_pytrees_of_independent_distributions(d1, d2)

    dist = PyTreeOfIndependentDistributions(
        {"a": Normal(loc=1.0, scale=2.0), "b": LogNormal(loc=4.0, scale=2.0)}
    )
    xs = {"a": jnp.ones(3), "b": jnp.full((3,), 4.0)}
    vmapped = jax.vmap(dist.log_prob)(xs)
    assert vmapped["a"].shape == (3,)
    assert vmapped["b"].shape == (3,)


def test_sample_as_outer_array_dim_conditional():
    class ConditionalSum(AbstractDistribution):
        shape = ()
        cond_shape = (2,)

        def _log_prob(self, x, condition=None):
            return jnp.asarray(0.0)

        def _sample(self, key, condition=None):
            return jnp.sum(condition)

    dist = PyTreeOfIndependentDistributions({"a": ConditionalSum()})
    condition = jnp.ones((5, 2))

    samples_outer = dist.sample(
        jr.key(11),
        sample_shape=(3,),
        condition=condition,
        sample_as_outer_array_dim=True,
    )
    assert samples_outer["a"].shape == (5, 3)

    samples_inner = dist.sample(
        jr.key(12),
        sample_shape=(3,),
        condition=condition,
        sample_as_outer_array_dim=False,
    )
    assert samples_inner["a"].shape == (3, 5)


def test_sample_shape_pytree_inner_array_dims():
    dist = PyTreeOfIndependentDistributions(
        {
            "a": Normal(
                loc={"x": jnp.ones(2), "y": jnp.ones(2)},
                scale={"x": jnp.ones(2), "y": jnp.ones(2)},
            ),
            "b": LogNormal(
                loc={"x": jnp.ones(2), "y": jnp.ones(2)},
                scale={"x": jnp.ones(2), "y": jnp.ones(2)},
            ),
        }
    )
    samples = dist.sample(
        jr.key(13),
        sample_shape={"aa": 3, "bb": 4},
        sample_as_outer_pytree=False,
        sample_as_outer_array_dim=True,
    )
    assert samples["x"]["a"]["aa"].shape == (2, 3)
    assert samples["x"]["a"]["bb"].shape == (2, 4)
    assert samples["y"]["b"]["aa"].shape == (2, 3)
    assert samples["y"]["b"]["bb"].shape == (2, 4)
