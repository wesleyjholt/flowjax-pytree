"""Normal CDF bijection."""

from typing import ClassVar

import jax.numpy as jnp
from jax.nn import softplus
from jax.scipy import stats as jstats
from jax.scipy.special import ndtr, ndtri
from jaxtyping import Array, ArrayLike
from paramax import AbstractUnwrappable, Parameterize
from paramax.utils import inv_softplus

from flowjax.bijections.bijection import AbstractBijection
from flowjax.utils import arraylike_to_array


class NormalCDF(AbstractBijection):
    """Apply the normal CDF transformation.

    Args:
        loc: Location parameter. Defaults to 0.
        scale: Scale parameter. Defaults to 1.
    """

    shape: tuple[int, ...]
    cond_shape: ClassVar[None] = None
    loc: Array
    scale: Array | AbstractUnwrappable[Array]

    def __init__(self, loc: ArrayLike = 0, scale: ArrayLike = 1):
        self.loc, scale = jnp.broadcast_arrays(
            *(arraylike_to_array(a, dtype=float) for a in (loc, scale)),
        )
        self.shape = self.loc.shape
        self.scale = Parameterize(softplus, inv_softplus(scale))

    def transform_and_log_det(self, x, condition=None):
        z = (x - self.loc) / self.scale
        y = ndtr(z)
        log_det = (jstats.norm.logpdf(z) - jnp.log(jnp.abs(self.scale))).sum()
        return y, log_det

    def inverse_and_log_det(self, y, condition=None):
        z = ndtri(y)
        x = self.loc + self.scale * z
        log_det = (jnp.log(jnp.abs(self.scale)) - jstats.norm.logpdf(z)).sum()
        return x, log_det
