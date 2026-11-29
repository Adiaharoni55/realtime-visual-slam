#include "rtvm/mapping.hpp"

#include <algorithm>
#include <cmath>
#include <random>

#include <Eigen/Geometry>
#include <Eigen/SVD>

namespace rtvm {

namespace {

// Indices of the points within max_dist of the plane.
std::vector<int> inliersOf(const std::vector<Eigen::Vector3d>& points, const Plane& plane,
                           double max_dist) {
    std::vector<int> inliers;
    for (int i = 0; i < static_cast<int>(points.size()); ++i) {
        if (std::abs(plane.height(points[i])) < max_dist) inliers.push_back(i);
    }
    return inliers;
}

// Least-squares plane through the given points: it passes through their centroid, and its
// normal is the direction in which they spread least (smallest singular vector).
// The normal is flipped to point toward up.
Plane refitPlane(const std::vector<Eigen::Vector3d>& points, const std::vector<int>& indices,
                 const Eigen::Vector3d& up) {
    Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
    for (int i : indices) centroid += points[i];
    centroid /= static_cast<double>(indices.size());

    // 3x3 scatter matrix: same singular vectors as the N x 3 matrix of centered points,
    // but much cheaper to decompose.
    Eigen::Matrix3d scatter = Eigen::Matrix3d::Zero();
    for (int i : indices) {
        const Eigen::Vector3d q = points[i] - centroid;
        scatter += q * q.transpose();
    }
    const Eigen::JacobiSVD<Eigen::Matrix3d> svd(scatter, Eigen::ComputeFullU);
    Eigen::Vector3d n = svd.matrixU().col(2);   // singular values are sorted, largest first
    if (n.dot(up) < 0.0) n = -n;

    return Plane{n, -n.dot(centroid)};
}

}  // namespace

std::optional<Plane> fitFloorPlane(const std::vector<Eigen::Vector3d>& points,
                                   const Eigen::Vector3d& up_hint, const FloorParams& params) {
    if (points.size() < 3 || up_hint.norm() < 1e-12) return std::nullopt;

    const Eigen::Vector3d up = up_hint.normalized();
    const double min_cos = std::cos(params.max_angle_deg * EIGEN_PI / 180.0);

    std::mt19937 rng(params.seed);
    std::uniform_int_distribution<int> pick(0, static_cast<int>(points.size()) - 1);

    std::optional<Plane> best;
    int best_count = 0;

    for (int it = 0; it < params.iterations; ++it) {
        const Eigen::Vector3d& a = points[pick(rng)];
        const Eigen::Vector3d& b = points[pick(rng)];
        const Eigen::Vector3d& c = points[pick(rng)];

        Eigen::Vector3d n = (b - a).cross(c - a);
        if (n.norm() < 1e-9) continue;   // repeated or collinear points: no plane
        n.normalize();
        if (n.dot(up) < 0.0) n = -n;

        // Angle test as a cosine comparison: angle <= max  <=>  cos(angle) >= cos(max).
        if (n.dot(up) < min_cos) continue;

        const Plane plane{n, -n.dot(a)};
        int count = 0;
        for (const auto& p : points) {
            if (std::abs(plane.height(p)) < params.inlier_distance) ++count;
        }
        if (count > best_count) {
            best_count = count;
            best = plane;
        }
    }

    if (!best || best_count < params.min_inliers) return std::nullopt;

    // Refine on the best plane's inliers, then check the refined plane still qualifies
    // (a refit can tilt a weak plane, e.g. one cutting across a wall, past the angle limit).
    const Plane refined = refitPlane(points, inliersOf(points, *best, params.inlier_distance), up);
    if (refined.n.dot(up) < min_cos) return std::nullopt;
    return refined;
}

}  // namespace rtvm
