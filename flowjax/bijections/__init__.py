"""Bijections from ``flowjax.bijections``."""

from .affine import AdditiveCondition, Affine, Loc, Scale, TriangularAffine
from .bijection import AbstractBijection
from .block_autoregressive_network import BlockAutoregressiveNetwork
from .chain import Chain
from .concatenate import Concatenate, Stack
from .coupling import Coupling
from .exp import Exp
from .jax_transforms import Scan, Vmap
from .masked_autoregressive import MaskedAutoregressive
from .normal_cdf import NormalCDF
from .orthogonal import DiscreteCosine, Householder
from .planar import Planar
from .power import Power
from .rational_quadratic_spline import RationalQuadraticSpline
from .sigmoid import Sigmoid
from .softplus import SoftPlus
from .tanh import LeakyTanh, Tanh
from .dist_to_dist import (
    NormalToBeta,
    NormalToCauchy,
    NormalToDistribution,
    NormalToExponential,
    NormalToGamma,
    NormalToGumbel,
    NormalToLaplace,
    NormalToLogNormal,
    NormalToLogistic,
    NormalToNormal,
    NormalToStandardNormal,
    NormalToStudentT,
    NormalToUniform,
    UniformToBeta,
    UniformToCauchy,
    UniformToDistribution,
    UniformToExponential,
    UniformToGamma,
    UniformToGumbel,
    UniformToLaplace,
    UniformToLogNormal,
    UniformToLogistic,
    UniformToNormal,
    UniformToStandardNormal,
    UniformToStudentT,
    UniformToUniform,
)
from .utils import (
    EmbedCondition,
    Flip,
    Identity,
    Indexed,
    Invert,
    NumericalInverse,
    Permute,
    Reshape,
    Sandwich,
)

def _enable_pytree_bijections(make_pytree_bijection):
    global Affine, Loc, Scale, TriangularAffine, NormalCDF
    global AdditiveCondition, BlockAutoregressiveNetwork, Chain, Concatenate, Stack
    global Coupling, Exp, Scan, Vmap, MaskedAutoregressive
    global DiscreteCosine, Householder, Planar, Power, RationalQuadraticSpline
    global Sigmoid, SoftPlus, LeakyTanh, Tanh
    global EmbedCondition, Flip, Identity, Indexed, Invert
    global NumericalInverse, Permute, Reshape, Sandwich
    global NormalToDistribution, NormalToBeta, NormalToCauchy, NormalToExponential
    global NormalToGamma, NormalToGumbel, NormalToLaplace, NormalToLogNormal
    global NormalToLogistic, NormalToNormal, NormalToStandardNormal, NormalToStudentT
    global NormalToUniform, UniformToDistribution, UniformToBeta, UniformToCauchy
    global UniformToExponential, UniformToGamma, UniformToGumbel, UniformToLaplace
    global UniformToLogNormal, UniformToLogistic, UniformToNormal, UniformToStandardNormal
    global UniformToStudentT, UniformToUniform

    Affine = make_pytree_bijection(Affine, param_names=("loc", "scale"))
    Loc = make_pytree_bijection(Loc, param_names=("loc",))
    Scale = make_pytree_bijection(Scale, param_names=("scale",))
    TriangularAffine = make_pytree_bijection(
        TriangularAffine, param_names=("loc", "triangular")
    )
    NormalCDF = make_pytree_bijection(NormalCDF, param_names=("loc", "scale"))
    AdditiveCondition = make_pytree_bijection(AdditiveCondition, param_names=())
    BlockAutoregressiveNetwork = make_pytree_bijection(
        BlockAutoregressiveNetwork, param_names=()
    )
    Chain = make_pytree_bijection(Chain, param_names=())
    Concatenate = make_pytree_bijection(Concatenate, param_names=())
    Stack = make_pytree_bijection(Stack, param_names=())
    Coupling = make_pytree_bijection(Coupling, param_names=())
    Exp = make_pytree_bijection(Exp, param_names=())
    Scan = make_pytree_bijection(Scan, param_names=())
    Vmap = make_pytree_bijection(Vmap, param_names=())
    MaskedAutoregressive = make_pytree_bijection(MaskedAutoregressive, param_names=())
    DiscreteCosine = make_pytree_bijection(DiscreteCosine, param_names=())
    Householder = make_pytree_bijection(Householder, param_names=())
    Planar = make_pytree_bijection(Planar, param_names=())
    Power = make_pytree_bijection(Power, param_names=())
    RationalQuadraticSpline = make_pytree_bijection(
        RationalQuadraticSpline, param_names=()
    )
    Sigmoid = make_pytree_bijection(Sigmoid, param_names=())
    SoftPlus = make_pytree_bijection(SoftPlus, param_names=())
    LeakyTanh = make_pytree_bijection(LeakyTanh, param_names=())
    Tanh = make_pytree_bijection(Tanh, param_names=())
    EmbedCondition = make_pytree_bijection(EmbedCondition, param_names=())
    Flip = make_pytree_bijection(Flip, param_names=())
    Identity = make_pytree_bijection(Identity, param_names=())
    Indexed = make_pytree_bijection(Indexed, param_names=())
    Invert = make_pytree_bijection(Invert, param_names=())
    NumericalInverse = make_pytree_bijection(NumericalInverse, param_names=())
    Permute = make_pytree_bijection(Permute, param_names=())
    Reshape = make_pytree_bijection(Reshape, param_names=())
    Sandwich = make_pytree_bijection(Sandwich, param_names=())
    NormalToDistribution = make_pytree_bijection(
        NormalToDistribution,
        param_names=(),
    )
    NormalToStandardNormal = make_pytree_bijection(NormalToStandardNormal, param_names=())
    NormalToNormal = make_pytree_bijection(NormalToNormal, param_names=())
    NormalToLogNormal = make_pytree_bijection(NormalToLogNormal, param_names=())
    NormalToUniform = make_pytree_bijection(NormalToUniform, param_names=())
    NormalToGumbel = make_pytree_bijection(NormalToGumbel, param_names=())
    NormalToCauchy = make_pytree_bijection(NormalToCauchy, param_names=())
    NormalToStudentT = make_pytree_bijection(NormalToStudentT, param_names=())
    NormalToLaplace = make_pytree_bijection(NormalToLaplace, param_names=())
    NormalToExponential = make_pytree_bijection(NormalToExponential, param_names=())
    NormalToLogistic = make_pytree_bijection(NormalToLogistic, param_names=())
    NormalToGamma = make_pytree_bijection(NormalToGamma, param_names=())
    NormalToBeta = make_pytree_bijection(NormalToBeta, param_names=())
    UniformToDistribution = make_pytree_bijection(
        UniformToDistribution,
        param_names=(),
    )
    UniformToStandardNormal = make_pytree_bijection(UniformToStandardNormal, param_names=())
    UniformToNormal = make_pytree_bijection(UniformToNormal, param_names=())
    UniformToLogNormal = make_pytree_bijection(UniformToLogNormal, param_names=())
    UniformToUniform = make_pytree_bijection(UniformToUniform, param_names=())
    UniformToGumbel = make_pytree_bijection(UniformToGumbel, param_names=())
    UniformToCauchy = make_pytree_bijection(UniformToCauchy, param_names=())
    UniformToStudentT = make_pytree_bijection(UniformToStudentT, param_names=())
    UniformToLaplace = make_pytree_bijection(UniformToLaplace, param_names=())
    UniformToExponential = make_pytree_bijection(UniformToExponential, param_names=())
    UniformToLogistic = make_pytree_bijection(UniformToLogistic, param_names=())
    UniformToGamma = make_pytree_bijection(UniformToGamma, param_names=())
    UniformToBeta = make_pytree_bijection(UniformToBeta, param_names=())

__all__ = [
    "AdditiveCondition",
    "Affine",
    "AbstractBijection",
    "BlockAutoregressiveNetwork",
    "Chain",
    "Concatenate",
    "Coupling",
    "DiscreteCosine",
    "EmbedCondition",
    "Exp",
    "Flip",
    "Householder",
    "Identity",
    "Invert",
    "LeakyTanh",
    "Loc",
    "MaskedAutoregressive",
    "Indexed",
    "Permute",
    "Power",
    "Planar",
    "NormalCDF",
    "NormalToDistribution",
    "NormalToStandardNormal",
    "NormalToNormal",
    "NormalToLogNormal",
    "NormalToUniform",
    "NormalToGumbel",
    "NormalToCauchy",
    "NormalToStudentT",
    "NormalToLaplace",
    "NormalToExponential",
    "NormalToLogistic",
    "NormalToGamma",
    "NormalToBeta",
    "RationalQuadraticSpline",
    "Reshape",
    "Sandwich",
    "Scale",
    "Scan",
    "Sigmoid",
    "SoftPlus",
    "Stack",
    "Tanh",
    "TriangularAffine",
    "UniformToDistribution",
    "UniformToStandardNormal",
    "UniformToNormal",
    "UniformToLogNormal",
    "UniformToUniform",
    "UniformToGumbel",
    "UniformToCauchy",
    "UniformToStudentT",
    "UniformToLaplace",
    "UniformToExponential",
    "UniformToLogistic",
    "UniformToGamma",
    "UniformToBeta",
    "Vmap",
    "NumericalInverse",
]
