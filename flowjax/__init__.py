"""FlowJAX - Distributions, bijections and normalizing flows using JAX and equinox."""

from importlib.metadata import version

from flowjax.pytree import (
    PytreeDistribution,
    make_pytree_bijection,
    make_pytree_distribution,
)

__version__ = version("flowjax")
__all__ = [
    "PytreeDistribution",
    "__version__",
    "make_pytree_bijection",
    "make_pytree_distribution",
]
