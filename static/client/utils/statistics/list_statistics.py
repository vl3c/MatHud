"""Statistics of a list of numbers that expressions may call (mean, stdev, pvariance, ...)."""

from __future__ import annotations

import statistics
from typing import List, Sequence, Union

from utils.statistics.descriptive import population_spread

Number = Union[int, float]


def mean(values: Sequence[Number]) -> float:
    """Calculate the arithmetic mean (average) of a list of values.

    Args:
        values (list): List of numeric values

    Returns:
        float: Arithmetic mean of the values
    """
    return statistics.mean(values)


def median(values: Sequence[Number]) -> float:
    """Calculate the median (middle value) of a list of values.

    Args:
        values (list): List of numeric values

    Returns:
        float: Median value
    """
    return statistics.median(values)


def mode(values: Sequence[Number]) -> float:
    """Calculate the mode (most frequent value) of a list of values.

    Args:
        values (list): List of numeric values

    Returns:
        float: Most frequent value
    """
    return statistics.mode(values)


def stdev(values: Sequence[Number]) -> float:
    """Calculate the sample standard deviation of a list of values.

    Args:
        values (list): List of numeric values

    Returns:
        float: Sample standard deviation
    """
    return statistics.stdev(values)


def variance(values: Sequence[Number]) -> float:
    """Calculate the sample variance of a list of values.

    Args:
        values (list): List of numeric values

    Returns:
        float: Sample variance
    """
    return statistics.variance(values)


def pstdev(values: List[float]) -> float:
    """Calculate the population standard deviation (dividing by n) of a list of values.

    Uses the compute_descriptive_statistics routine, so both report the same figure.

    Args:
        values (list): Non-empty list of finite numbers

    Returns:
        float: Population standard deviation
    """
    std_dev: float = population_spread(values, "pstdev's list")[1]
    return std_dev


def pvariance(values: List[float]) -> float:
    """Calculate the population variance (dividing by n) of a list of values.

    Uses the compute_descriptive_statistics routine, so both report the same figure.

    Args:
        values (list): Non-empty list of finite numbers

    Returns:
        float: Population variance
    """
    variance: float = population_spread(values, "pvariance's list")[0]
    return variance
