"""Comprehensive edge case tests for PyTreeOfIndependentDistributions."""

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


# ============================================================================
# Sample method edge cases - sample_as_outer_pytree and sample_as_outer_array_dim
# ============================================================================


def test_sample_all_combinations_of_flags():
    """Test all 4 combinations of sample_as_outer_pytree and sample_as_outer_array_dim."""
    dist = PyTreeOfIndependentDistributions(
        {
            "a": Normal(loc={"x": 1.0, "y": 2.0}, scale={"x": 2.0, "y": 3.0}),
            "b": LogNormal(
                loc={"x": 1.0, "y": 2.0}, scale={"x": 1.0, "y": 2.0}
            ),
        }
    )
    sample_shape = {"aa": 3, "bb": 4}

    # Combination 1: outer_pytree=True, outer_array_dim=True
    s1 = dist.sample(
        jr.key(20),
        sample_shape=sample_shape,
        sample_as_outer_pytree=True,
        sample_as_outer_array_dim=True,
    )
    assert s1["aa"]["x"]["a"].shape == (3,)
    assert s1["bb"]["x"]["b"].shape == (4,)

    # Combination 2: outer_pytree=True, outer_array_dim=False
    s2 = dist.sample(
        jr.key(21),
        sample_shape=sample_shape,
        sample_as_outer_pytree=True,
        sample_as_outer_array_dim=False,
    )
    assert s2["aa"]["x"]["a"].shape == (3,)
    assert s2["bb"]["x"]["b"].shape == (4,)

    # Combination 3: outer_pytree=False, outer_array_dim=True
    s3 = dist.sample(
        jr.key(22),
        sample_shape=sample_shape,
        sample_as_outer_pytree=False,
        sample_as_outer_array_dim=True,
    )
    assert s3["x"]["a"]["aa"].shape == (3,)
    assert s3["x"]["b"]["bb"].shape == (4,)

    # Combination 4: outer_pytree=False, outer_array_dim=False
    s4 = dist.sample(
        jr.key(23),
        sample_shape=sample_shape,
        sample_as_outer_pytree=False,
        sample_as_outer_array_dim=False,
    )
    assert s4["x"]["a"]["aa"].shape == (3,)
    assert s4["x"]["b"]["bb"].shape == (4,)


def test_sample_array_dims_with_batch_pytree():
    """Test sample_as_outer_array_dim with batch pytrees and array shapes."""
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

    # With tuple sample_shape
    s1 = dist.sample(
        jr.key(24), sample_shape=(3,), sample_as_outer_array_dim=True
    )
    assert s1["x"]["a"].shape == (2, 3)
    assert s1["x"]["b"].shape == (2, 3)

    s2 = dist.sample(
        jr.key(25), sample_shape=(3,), sample_as_outer_array_dim=False
    )
    assert s2["x"]["a"].shape == (3, 2)
    assert s2["x"]["b"].shape == (3, 2)

    # With pytree sample_shape
    s3 = dist.sample(
        jr.key(26),
        sample_shape={"aa": 3, "bb": 4},
        sample_as_outer_array_dim=True,
    )
    assert s3["aa"]["x"]["a"].shape == (2, 3)
    assert s3["bb"]["x"]["b"].shape == (2, 4)

    s4 = dist.sample(
        jr.key(27),
        sample_shape={"aa": 3, "bb": 4},
        sample_as_outer_array_dim=False,
    )
    assert s4["aa"]["x"]["a"].shape == (3, 2)
    assert s4["bb"]["x"]["b"].shape == (4, 2)


def test_sample_with_batch_as_inner_and_array_dims():
    """Test sample_as_outer_array_dim with batch_as_outer_pytree=False."""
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
        },
        batch_as_outer_pytree=False,
    )

    s1 = dist.sample(
        jr.key(28),
        sample_shape={"aa": 3, "bb": 4},
        sample_as_outer_pytree=True,
        sample_as_outer_array_dim=True,
    )
    assert s1["aa"]["a"]["x"].shape == (2, 3)
    assert s1["bb"]["b"]["x"].shape == (2, 4)

    s2 = dist.sample(
        jr.key(29),
        sample_shape={"aa": 3, "bb": 4},
        sample_as_outer_pytree=False,
        sample_as_outer_array_dim=True,
    )
    assert s2["a"]["x"]["aa"].shape == (2, 3)
    assert s2["b"]["x"]["bb"].shape == (2, 4)


def test_sample_scalar_sample_shape():
    """Test with scalar (int) sample_shape."""
    dist = PyTreeOfIndependentDistributions(
        {"a": Normal(loc=1.0, scale=2.0), "b": LogNormal(loc=4.0, scale=2.0)}
    )

    s1 = dist.sample(jr.key(30), sample_shape=5, sample_as_outer_array_dim=True)
    assert s1["a"].shape == (5,)
    assert s1["b"].shape == (5,)

    s2 = dist.sample(jr.key(31), sample_shape=5, sample_as_outer_array_dim=False)
    assert s2["a"].shape == (5,)
    assert s2["b"].shape == (5,)


def test_sample_empty_sample_shape():
    """Test with empty sample_shape."""
    dist = PyTreeOfIndependentDistributions(
        {"a": Normal(loc=1.0, scale=2.0), "b": LogNormal(loc=4.0, scale=2.0)}
    )

    s = dist.sample(jr.key(32), sample_shape=())
    assert s["a"].shape == ()
    assert s["b"].shape == ()


def test_sample_conditional_with_array_dims():
    """Test sample_as_outer_array_dim with conditional distributions."""
    class ConditionalSum(AbstractDistribution):
        shape = ()
        cond_shape = (2,)

        def _log_prob(self, x, condition=None):
            return jnp.asarray(0.0)

        def _sample(self, key, condition=None):
            return jnp.sum(condition)

    dist = PyTreeOfIndependentDistributions(
        {
            "a": ConditionalSum(),
            "b": ConditionalSum(),
        }
    )
    condition = {"a": jnp.ones((5, 2)), "b": jnp.ones((5, 2))}

    s1 = dist.sample(
        jr.key(33),
        sample_shape=(3,),
        condition=condition,
        sample_as_outer_array_dim=True,
    )
    assert s1["a"].shape == (5, 3)
    assert s1["b"].shape == (5, 3)

    s2 = dist.sample(
        jr.key(34),
        sample_shape=(3,),
        condition=condition,
        sample_as_outer_array_dim=False,
    )
    assert s2["a"].shape == (3, 5)
    assert s2["b"].shape == (3, 5)


# ============================================================================
# Combine function edge cases
# ============================================================================


def test_combine_single_distribution():
    """Test combining a single distribution (should work)."""
    d1 = PyTreeOfIndependentDistributions(
        {"a": Normal(loc=1.0, scale=2.0), "b": None}
    )
    combined = combine_pytrees_of_independent_distributions(d1)
    assert combined.distributions["a"] is not None
    assert combined.distributions["b"] is None


def test_combine_empty_raises():
    """Test that combining zero distributions raises error."""
    with pytest.raises(ValueError, match="At least one"):
        combine_pytrees_of_independent_distributions()


def test_combine_mismatched_batch_flag_raises():
    """Test that mismatched batch_as_outer_pytree raises error."""
    d1 = PyTreeOfIndependentDistributions(
        {"a": Normal(loc=1.0, scale=2.0)}, batch_as_outer_pytree=True
    )
    d2 = PyTreeOfIndependentDistributions(
        {"a": Normal(loc=2.0, scale=3.0)}, batch_as_outer_pytree=False
    )
    with pytest.raises(ValueError, match="batch_as_outer_pytree"):
        combine_pytrees_of_independent_distributions(d1, d2)


def test_combine_mismatched_meta_structure_raises():
    """Test that mismatched meta-batch structures raise error."""
    d1 = PyTreeOfIndependentDistributions({"a": Normal(loc=1.0, scale=2.0)})
    d2 = PyTreeOfIndependentDistributions(
        {"a": Normal(loc=1.0, scale=2.0), "b": Normal(loc=1.0, scale=2.0)}
    )
    with pytest.raises(ValueError, match="Meta-batch structures"):
        combine_pytrees_of_independent_distributions(d1, d2)


def test_combine_multiple_overlapping():
    """Test combining multiple distributions with overlapping None leaves."""
    d1 = PyTreeOfIndependentDistributions(
        {"a": Normal(loc=1.0, scale=2.0), "b": None, "c": None, "d": None}
    )
    d2 = PyTreeOfIndependentDistributions(
        {"a": None, "b": LogNormal(loc=4.0, scale=2.0), "c": None, "d": None}
    )
    d3 = PyTreeOfIndependentDistributions(
        {"a": None, "b": None, "c": Normal(loc=3.0, scale=1.0), "d": None}
    )
    d4 = PyTreeOfIndependentDistributions(
        {"a": None, "b": None, "c": None, "d": LogNormal(loc=5.0, scale=2.0)}
    )

    combined = combine_pytrees_of_independent_distributions(d1, d2, d3, d4)
    samples = combined.sample(jr.key(35), sample_shape=(2,))
    assert samples["a"].shape == (2,)
    assert samples["b"].shape == (2,)
    assert samples["c"].shape == (2,)
    assert samples["d"].shape == (2,)


def test_combine_nested_combinations():
    """Test nested combinations (combining already-combined distributions)."""
    d1 = PyTreeOfIndependentDistributions(
        {"a": Normal(loc=1.0, scale=2.0), "b": None, "c": None}
    )
    d2 = PyTreeOfIndependentDistributions(
        {"a": None, "b": LogNormal(loc=4.0, scale=2.0), "c": None}
    )
    d3 = PyTreeOfIndependentDistributions(
        {"a": None, "b": None, "c": Normal(loc=3.0, scale=1.0)}
    )

    combined_12 = combine_pytrees_of_independent_distributions(d1, d2)
    # combined_12 now has same meta structure as d3, so can combine
    combined_all = combine_pytrees_of_independent_distributions(combined_12, d3)
    samples = combined_all.sample(jr.key(36), sample_shape=(2,))
    assert samples["a"].shape == (2,)
    assert samples["b"].shape == (2,)
    assert samples["c"].shape == (2,)


def test_combine_with_batch_pytrees():
    """Test combining distributions with batch pytrees."""
    d1 = PyTreeOfIndependentDistributions(
        {
            "a": Normal(loc={"x": 1.0, "y": 2.0}, scale={"x": 2.0, "y": 3.0}),
            "b": None,
        }
    )
    d2 = PyTreeOfIndependentDistributions(
        {
            "a": None,
            "b": LogNormal(
                loc={"x": 1.0, "y": 2.0}, scale={"x": 1.0, "y": 2.0}
            ),
        }
    )

    combined = combine_pytrees_of_independent_distributions(d1, d2)
    samples = combined.sample(jr.key(37), sample_shape=(3,))
    assert samples["x"]["a"].shape == (3,)
    assert samples["x"]["b"].shape == (3,)
    assert samples["y"]["a"].shape == (3,)
    assert samples["y"]["b"].shape == (3,)


# ============================================================================
# PyTreeOfIndependentDistributions initialization edge cases
# ============================================================================


def test_single_distribution_non_dict():
    """Test with single distribution (not in dict)."""
    dist = PyTreeOfIndependentDistributions(Normal(loc=1.0, scale=2.0))
    samples = dist.sample(jr.key(38), sample_shape=(3,))
    assert samples.shape == (3,)


def test_nested_pytree_three_levels():
    """Test with three-level nested pytree structure."""
    dist = PyTreeOfIndependentDistributions(
        {
            "level1": {
                "level2a": Normal(loc=1.0, scale=2.0),
                "level2b": LogNormal(loc=4.0, scale=2.0),
            }
        }
    )
    samples = dist.sample(jr.key(39), sample_shape=(2,))
    assert samples["level1"]["level2a"].shape == (2,)
    assert samples["level1"]["level2b"].shape == (2,)


def test_mixed_distribution_types():
    """Test with different distribution types mixed."""
    dist = PyTreeOfIndependentDistributions(
        {
            "normal": Normal(loc=1.0, scale=2.0),
            "lognormal": LogNormal(loc=4.0, scale=2.0),
        }
    )
    samples = dist.sample(jr.key(40), sample_shape=(3,))
    assert samples["normal"].shape == (3,)
    assert samples["lognormal"].shape == (3,)

    log_prob = dist.log_prob({"normal": 1.0, "lognormal": 4.0})
    assert log_prob["normal"].shape == ()
    assert log_prob["lognormal"].shape == ()


def test_distributions_different_shapes():
    """Test that mixing distributions with and without shape_pytree raises error."""
    # Note: Normal with array loc/scale creates shape_pytree automatically
    # So mixing scalar and array parameters is not allowed
    # This is expected behavior - distributions must be consistent
    with pytest.raises(ValueError):
        PyTreeOfIndependentDistributions(
            {
                "scalar": Normal(loc=1.0, scale=2.0),
                "vector": Normal(loc=jnp.ones(3), scale=jnp.ones(3)),
            }
        )


def test_invalid_distribution_type_raises():
    """Test that non-distribution leaves raise error."""
    with pytest.raises(TypeError, match="AbstractDistribution"):
        PyTreeOfIndependentDistributions({"a": "not a distribution"})


def test_partial_shape_pytree_raises():
    """Test that partial shape_pytree definitions raise error."""
    d1 = Normal(loc={"x": 1.0}, scale={"x": 2.0})
    d2 = Normal(loc=1.0, scale=2.0)  # No shape_pytree
    with pytest.raises(ValueError, match="shape_pytree|structures"):
        PyTreeOfIndependentDistributions({"a": d1, "b": d2})


# ============================================================================
# log_prob/cdf/icdf edge cases
# ============================================================================


def test_log_prob_broadcasting_edge_cases():
    """Test log_prob with various broadcasting scenarios."""
    dist = PyTreeOfIndependentDistributions(
        {"a": Normal(loc=1.0, scale=2.0), "b": LogNormal(loc=4.0, scale=2.0)}
    )

    # Scalar input
    lp1 = dist.log_prob({"a": 1.0, "b": 4.0})
    assert lp1["a"].shape == ()
    assert lp1["b"].shape == ()

    # 1D array input
    lp2 = dist.log_prob({"a": jnp.ones(5), "b": jnp.full((5,), 4.0)})
    assert lp2["a"].shape == (5,)
    assert lp2["b"].shape == (5,)

    # 2D array input - note: distributions have shape (1,), so broadcasting works
    # but the trailing dimension must match
    lp3 = dist.log_prob({"a": jnp.ones((3, 1)), "b": jnp.full((3, 1), 4.0)})
    assert lp3["a"].shape == (3,)
    assert lp3["b"].shape == (3,)


def test_log_prob_with_batch_pytree_broadcasting():
    """Test log_prob broadcasting with batch pytrees."""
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

    # Scalar per batch leaf
    lp1 = dist.log_prob(
        {
            "x": {"a": jnp.ones(2), "b": jnp.ones(2)},
            "y": {"a": jnp.ones(2), "b": jnp.ones(2)},
        }
    )
    assert lp1["x"]["a"].shape == ()
    assert lp1["y"]["b"].shape == ()

    # Broadcasted batch dimension
    lp2 = dist.log_prob(
        {
            "x": {"a": jnp.ones((3, 2)), "b": jnp.ones((3, 2))},
            "y": {"a": jnp.ones((3, 2)), "b": jnp.ones((3, 2))},
        }
    )
    assert lp2["x"]["a"].shape == (3,)
    assert lp2["y"]["b"].shape == (3,)


def test_cdf_icdf_edge_cases():
    """Test cdf and icdf with various inputs."""
    dist = PyTreeOfIndependentDistributions(
        {"a": Normal(loc=1.0, scale=2.0), "b": LogNormal(loc=4.0, scale=2.0)}
    )

    # Scalar inputs
    cdf1 = dist.cdf({"a": 0.0, "b": 4.0})
    assert cdf1["a"].shape == ()
    assert cdf1["b"].shape == ()

    icdf1 = dist.icdf({"a": 0.5, "b": 0.5})
    assert icdf1["a"].shape == ()
    assert icdf1["b"].shape == ()

    # Array inputs
    cdf2 = dist.cdf({"a": jnp.ones(5), "b": jnp.full((5,), 4.0)})
    assert cdf2["a"].shape == (5,)
    assert cdf2["b"].shape == (5,)


# ============================================================================
# sample_and_log_prob edge cases
# ============================================================================


def test_sample_and_log_prob_with_flags():
    """Test sample_and_log_prob with sample_as_outer_array_dim."""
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

    samples, log_probs = dist.sample_and_log_prob(
        jr.key(42),
        sample_shape=(3,),
        sample_as_outer_array_dim=True,
    )
    assert samples["x"]["a"].shape == (2, 3)
    # For batch pytrees with sample_as_outer_array_dim=True:
    # - Samples have shape (batch, sample) = (2, 3) after axis movement
    # - log_probs maintain the batch pytree structure but have shape (sample,) = (3,)
    #   because the underlying distribution sums over event dimensions when computing log_prob
    # The batch dimension (2) in samples comes from the array shape, not the pytree structure
    assert log_probs["x"]["a"].shape == (3,)
    assert log_probs["y"]["b"].shape == (3,)

    samples2, log_probs2 = dist.sample_and_log_prob(
        jr.key(43),
        sample_shape=(3,),
        sample_as_outer_array_dim=False,
    )
    assert samples2["x"]["a"].shape == (3, 2)
    assert log_probs2["x"]["a"].shape == (3,)
    assert log_probs2["y"]["b"].shape == (3,)


def test_sample_and_log_prob_pytree_sample_shape():
    """Test sample_and_log_prob with pytree sample_shape."""
    dist = PyTreeOfIndependentDistributions(
        {"a": Normal(loc=1.0, scale=2.0), "b": LogNormal(loc=4.0, scale=2.0)}
    )

    samples, log_probs = dist.sample_and_log_prob(
        jr.key(44),
        sample_shape={"aa": 3, "bb": 4},
        sample_as_outer_pytree=True,
    )
    assert samples["aa"]["a"].shape == (3,)
    assert log_probs["aa"]["a"].shape == (3,)
    assert samples["bb"]["b"].shape == (4,)
    assert log_probs["bb"]["b"].shape == (4,)
