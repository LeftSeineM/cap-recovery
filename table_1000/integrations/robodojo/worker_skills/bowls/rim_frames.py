"""Build a TCP frame from opposing measured mesh-wall normals.
No fitted angle, seed, robot choice, or success-predicate adjustment.
"""
import numpy as np

def unit(vector):
    vector = np.asarray(vector, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError('wall normal must be finite 3D')
    length = np.linalg.norm(vector)
    if length < 1e-10:
        raise ValueError('degenerate wall normal')
    return vector/length

def wall_aligned_rotation(outer_normal, inner_normal, outward_radial, object_rotation):
    """Return world R=[downward tangent, outward closing bisector, cross]."""
    outer, inner, radial = map(unit, (outer_normal, inner_normal, outward_radial))
    if np.dot(outer, inner) >= 0:
        raise ValueError('normals must represent opposing wall faces')
    closing = unit(outer-inner)
    if np.dot(closing, radial) < 0:
        closing = -closing
    down = np.array([0., 0., -1.])
    tangent = unit(down-closing*np.dot(down, closing))
    local = np.column_stack((tangent, closing, unit(np.cross(tangent, closing))))
    rotation = np.asarray(object_rotation, dtype=float)
    if rotation.shape != (3, 3) or not np.allclose(rotation.T@rotation, np.eye(3), atol=1e-6) or np.linalg.det(rotation) <= 0:
        raise ValueError('invalid source object rotation')
    return rotation@local
