"""FlowJAX - Distributions, bijections and normalizing flows using JAX and equinox."""

from importlib.metadata import version

from flowjax.pytree import (
    PytreeDistribution,
    make_pytree_bijection,
    make_pytree_distribution,
)
from flowjax.pytree_distributions import (
    PyTreeOfIndependentDistributions,
    combine_pytrees_of_independent_distributions,
)

__version__ = version("flowjax")
__all__ = [
    "PytreeDistribution",
    "PyTreeOfIndependentDistributions",
    "__version__",
    "combine_pytrees_of_independent_distributions",
    "make_pytree_bijection",
    "make_pytree_distribution",
]
