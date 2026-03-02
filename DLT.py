import numpy as np


def find_homography(points_source, points_target):
    """
    Estimates the homography matrix using the Direct Linear Transform (DLT) method.

    This implementation is based on the article:
    "Estimating the Homography Matrix with the Direct Linear Transform (DLT)"
    by Insight in Plain Sight, available at:
    https://medium.com/@insight-in-plain-sight/estimating-the-homography-matrix-with-the-direct-linear-transform-dlt-ec6bbb82ee2b
    """
    A = construct_A(points_source, points_target)
    u, s, vh = np.linalg.svd(A, full_matrices=True)

    homography = vh[-1].reshape((3, 3))
    return homography / homography[2, 2]


def construct_A(points_source, points_target):
    assert points_source.shape == points_target.shape, "Shape does not match"
    num_points = points_source.shape[0]

    matrices = []
    for i in range(num_points):
        partial_A = construct_A_partial(points_source[i], points_target[i])
        matrices.append(partial_A)
    return np.concatenate(matrices, axis=0)


def construct_A_partial(point_source, point_target):
    x, y, z = point_source[0], point_source[1], 1
    x_t, y_t, z_t = point_target[0], point_target[1], 1

    A_partial = np.array([
        [0, 0, 0, -z_t * x, -z_t * y, -z_t * z, y_t * x, y_t * y, y_t * z],
        [z_t * x, z_t * y, z_t * z, 0, 0, 0, -x_t * x, -x_t * y, -x_t * z]
    ])
    return A_partial
