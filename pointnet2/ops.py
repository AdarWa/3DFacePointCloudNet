"""PyTorch wrappers for the CUDA ops PointNet++ needs (compiled by setup.py)."""
from torch.autograd import Function

try:
    import pointnet2._ext as _ext
except ImportError as e:
    raise ImportError("The CUDA ops are not built. Run: python setup.py build_ext --inplace") from e


class _FurthestPointSample(Function):
    @staticmethod
    def forward(ctx, points, n):
        idx = _ext.furthest_point_sampling(points, n)
        ctx.mark_non_differentiable(idx)
        return idx

    @staticmethod
    def backward(ctx, grad):
        return None, None


class _BallQuery(Function):
    @staticmethod
    def forward(ctx, xyz, centres, radius, k):
        idx = _ext.ball_query(centres, xyz, radius, k)
        ctx.mark_non_differentiable(idx)
        return idx

    @staticmethod
    def backward(ctx, grad):
        return None, None, None, None


class _GroupPoints(Function):
    @staticmethod
    def forward(ctx, features, idx):
        ctx.idx, ctx.n = idx, features.size(2)
        return _ext.group_points(features, idx)

    @staticmethod
    def backward(ctx, grad):
        return _ext.group_points_grad(grad.contiguous(), ctx.idx, ctx.n), None


def furthest_point_sample(points, n):
    """Indices [B, n] of n points spread as far apart as possible. points: [B, N, 4] (xyz + curvature)."""
    return _FurthestPointSample.apply(points.contiguous(), n)


def ball_query(xyz, centres, radius, k):
    """Indices [B, M, k] of up to k points of xyz [B, N, 3] within radius of each centre [B, M, 3]."""
    return _BallQuery.apply(xyz.contiguous(), centres.contiguous(), radius, k)


def group_points(features, idx):
    """Pick features [B, C, N] at idx [B, M, k] -> [B, C, M, k]."""
    return _GroupPoints.apply(features.contiguous(), idx)
