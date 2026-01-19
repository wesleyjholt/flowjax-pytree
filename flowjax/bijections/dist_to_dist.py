"""Distribution-to-distribution bijection factory."""

from __future__ import annotations

from typing import ClassVar

import jax.numpy as jnp
from jaxtyping import Array, ArrayLike

from flowjax.bijections.bijection import AbstractBijection
from flowjax.bijections.normal_cdf import NormalCDF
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


class _DistributionToDistributionBase(AbstractBijection):
    """Map a standard uniform variable to a distribution via its inverse CDF."""

    dist: AbstractDistribution
    dist_cls: ClassVar[type[AbstractDistribution] | None] = None
    shape: tuple[int, ...]
    cond_shape: ClassVar[None] = None

    def __init__(self, *dist_args, **dist_kwargs):
        if self.dist_cls is None:
            raise ValueError("DistributionToDistribution requires a distribution class.")
        dist = self.dist_cls(*dist_args, **dist_kwargs)
        if dist.cond_shape is not None:
            raise ValueError(
                "DistributionToDistribution does not support conditional distributions.",
            )
        shape_pytree = getattr(dist, "shape_pytree", None)
        scalar_shape = dist.shape == (1,) and shape_pytree == ()
        if dist.shape != () and not scalar_shape:
            raise ValueError("DistributionToDistribution requires a scalar distribution.")
        self.dist = dist
        self.shape = () if scalar_shape else dist.shape

    def transform_and_log_det(self, x: ArrayLike, condition=None) -> tuple[Array, Array]:
        y = self.dist.icdf(x)
        shape_pytree = getattr(self.dist, "shape_pytree", None)
        scalar_shape = self.dist.shape == (1,) and shape_pytree == ()
        y_for_log_prob = y
        if scalar_shape and y.shape == ():
            y_for_log_prob = jnp.reshape(y, (1,))
        log_det = -jnp.sum(self.dist.log_prob(y_for_log_prob))
        if scalar_shape and y.shape == (1,):
            y = jnp.reshape(y, ())
        return y, log_det

    def inverse_and_log_det(self, y: ArrayLike, condition=None) -> tuple[Array, Array]:
        shape_pytree = getattr(self.dist, "shape_pytree", None)
        scalar_shape = self.dist.shape == (1,) and shape_pytree == ()
        y_for_dist = y
        if scalar_shape and y_for_dist.shape == ():
            y_for_dist = jnp.reshape(y_for_dist, (1,))
        x = self.dist.cdf(y_for_dist)
        log_det = jnp.sum(self.dist.log_prob(y_for_dist))
        if scalar_shape and x.shape == (1,):
            x = jnp.reshape(x, ())
        return x, log_det


class _UniformToDistributionBase(_DistributionToDistributionBase):
    """Map a standard uniform variable to a distribution via its inverse CDF."""


class _NormalToDistributionBase(_DistributionToDistributionBase):
    """Map a normal variable to a distribution via the normal CDF and inverse CDF."""

    normal_cdf: NormalCDF

    def __init__(
        self,
        *dist_args,
        normal_loc: ArrayLike = 0.0,
        normal_scale: ArrayLike = 1.0,
        **dist_kwargs,
    ):
        super().__init__(*dist_args, **dist_kwargs)
        self.normal_cdf = NormalCDF(loc=normal_loc, scale=normal_scale)
        shape_pytree = getattr(self.dist, "shape_pytree", None)
        scalar_shape = self.shape == (1,) and shape_pytree == ()
        if self.normal_cdf.shape != self.shape and not (
            scalar_shape and self.normal_cdf.shape == ()
        ):
            raise ValueError(
                "NormalToDistribution requires normal_loc/normal_scale to match the "
                "distribution shape.",
            )

    def transform_and_log_det(self, x: ArrayLike, condition=None) -> tuple[Array, Array]:
        u, log_det_normal = self.normal_cdf.transform_and_log_det(x)
        y, log_det_dist = super().transform_and_log_det(u)
        return y, log_det_normal + log_det_dist

    def inverse_and_log_det(self, y: ArrayLike, condition=None) -> tuple[Array, Array]:
        u, log_det_dist = super().inverse_and_log_det(y)
        x, log_det_normal = self.normal_cdf.inverse_and_log_det(u)
        return x, log_det_dist + log_det_normal


class UniformToDistributionMeta(type(_UniformToDistributionBase)):
    """Metaclass that creates uniform-to-distribution bijections."""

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


class NormalToDistributionMeta(type(_NormalToDistributionBase)):
    """Metaclass that creates normal-to-distribution bijections."""

    _cache: dict[type[AbstractDistribution], type[_NormalToDistributionBase]] = {}

    def __getitem__(
        cls,
        dist_cls: type[AbstractDistribution],
    ) -> type[_NormalToDistributionBase]:
        if not issubclass(dist_cls, AbstractDistribution):
            raise TypeError("NormalToDistribution expects a flowjax distribution class.")
        if dist_cls in cls._cache:
            return cls._cache[dist_cls]
        name = f"NormalTo{dist_cls.__name__}"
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


class NormalToDistribution(
    _NormalToDistributionBase,
    metaclass=NormalToDistributionMeta,
):
    """Factory for normal-to-distribution bijections.

    Example:
        >>> from flowjax.bijections import NormalToDistribution
        >>> from flowjax.distributions import Normal
        >>> NormalToNormal = NormalToDistribution[Normal]
        >>> bijection = NormalToNormal(
        ...     normal_loc=0.0, normal_scale=1.0, loc=0.0, scale=1.0
        ... )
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

NormalToStandardNormal = NormalToDistribution[StandardNormal]
NormalToNormal = NormalToDistribution[Normal]
NormalToLogNormal = NormalToDistribution[LogNormal]
NormalToUniform = NormalToDistribution[Uniform]
NormalToGumbel = NormalToDistribution[Gumbel]
NormalToCauchy = NormalToDistribution[Cauchy]
NormalToStudentT = NormalToDistribution[StudentT]
NormalToLaplace = NormalToDistribution[Laplace]
NormalToExponential = NormalToDistribution[Exponential]
NormalToLogistic = NormalToDistribution[Logistic]
NormalToGamma = NormalToDistribution[Gamma]
NormalToBeta = NormalToDistribution[Beta]
