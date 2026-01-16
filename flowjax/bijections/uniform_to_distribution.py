"""Uniform-to-distribution bijection factory."""

from __future__ import annotations

from typing import ClassVar

import jax.numpy as jnp
from jaxtyping import Array, ArrayLike

from flowjax.bijections.bijection import AbstractBijection
from flowjax.distributions import (
    AbstractDistribution,
    Beta,
    Cauchy,
    Exponential,
    Gamma,
    Gumbel,
    Laplace,
    Logistic,
    LogNormal,
    Normal,
    StandardNormal,
    StudentT,
    Uniform,
)


class _UniformToDistributionBase(AbstractBijection):
    """Map a standard uniform variable to a distribution via its inverse CDF."""

    dist: AbstractDistribution
    dist_cls: ClassVar[type[AbstractDistribution] | None] = None
    shape: tuple[int, ...]
    cond_shape: ClassVar[None] = None

    def __init__(self, *dist_args, **dist_kwargs):
        if self.dist_cls is None:
            raise ValueError("UniformToDistribution requires a distribution class.")
        dist = self.dist_cls(*dist_args, **dist_kwargs)
        if dist.cond_shape is not None:
            raise ValueError("UniformToDistribution does not support conditional distributions.")
        shape_pytree = getattr(dist, "shape_pytree", None)
        if dist.shape != () and not (dist.shape == (1,) and shape_pytree == ()):
            raise ValueError("UniformToDistribution requires a scalar distribution.")
        self.dist = dist
        self.shape = dist.shape

    def transform_and_log_det(self, x: ArrayLike, condition=None) -> tuple[Array, Array]:
        y = self.dist.icdf(x)
        log_det = -jnp.sum(self.dist.log_prob(y))
        return y, log_det

    def inverse_and_log_det(self, y: ArrayLike, condition=None) -> tuple[Array, Array]:
        x = self.dist.cdf(y)
        log_det = jnp.sum(self.dist.log_prob(y))
        return x, log_det


class UniformToDistributionMeta(type(_UniformToDistributionBase)):
    """Metaclass that creates bijections for specific distribution classes."""

    _cache: dict[type[AbstractDistribution], type[_UniformToDistributionBase]] = {}

    def __getitem__(
        cls,
        dist_cls: type[AbstractDistribution],
    ) -> type[_UniformToDistributionBase]:
        if not issubclass(dist_cls, AbstractDistribution):
            raise TypeError("UniformToDistribution expects a flowjax distribution class.")
        if dist_cls in cls._cache:
            return cls._cache[dist_cls]
        name = f"UniformTo{dist_cls.__name__}"
        new_cls = type(
            name,
            (cls,),
            {"dist_cls": dist_cls},
        )
        cls._cache[dist_cls] = new_cls
        return new_cls


class UniformToDistribution(
    _UniformToDistributionBase,
    metaclass=UniformToDistributionMeta,
):
    """Factory for uniform-to-distribution bijections.

    Example:
        >>> from flowjax.bijections import UniformToDistribution
        >>> from flowjax.distributions import Normal
        >>> UniformToNormal = UniformToDistribution[Normal]
        >>> bijection = UniformToNormal(loc=0.0, scale=1.0)
    """


UniformToStandardNormal = UniformToDistribution[StandardNormal]
UniformToNormal = UniformToDistribution[Normal]
UniformToLogNormal = UniformToDistribution[LogNormal]
UniformToUniform = UniformToDistribution[Uniform]
UniformToGumbel = UniformToDistribution[Gumbel]
UniformToCauchy = UniformToDistribution[Cauchy]
UniformToStudentT = UniformToDistribution[StudentT]
UniformToLaplace = UniformToDistribution[Laplace]
UniformToExponential = UniformToDistribution[Exponential]
UniformToLogistic = UniformToDistribution[Logistic]
UniformToGamma = UniformToDistribution[Gamma]
UniformToBeta = UniformToDistribution[Beta]
