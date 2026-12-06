import math


def dot(a, b):
    """Return the dot product of two equal-length float vectors."""
    return sum(x * y for x, y in zip(a, b, strict=True))


def scale(v, factor):
    """Return a new vector scaled by factor."""
    return [x * factor for x in v]


def norm(v):
    """Return the Euclidean norm of vector v."""
    return math.sqrt(dot(v, v))
