#include "rtvm/mapping.hpp"

#include <cmath>
#include <random>

#include <Eigen/Geometry>
#include <Eigen/SVD>

#include "rtvm/random.hpp"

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

// One plane found by fitOnePlane, with the indices of its inliers.
struct PlaneCandidate {
    Plane plane;
    std::vector<int> inliers;
    double height;   // mean height of the inliers along up: where the plane's points are
};

// One RANSAC round: the plane within max_angle_deg of up (unit) with the most inliers, refit on
// them. The returned inliers are the points within slab_half_thickness of the refit plane.
// Nothing if there are fewer than 3 points, fewer than min_inliers support the plane,
// or the refit tilts past the angle limit.
std::optional<PlaneCandidate> fitOnePlane(const std::vector<Eigen::Vector3d>& points,
                                          const Eigen::Vector3d& up, const FloorParams& params,
                                          std::mt19937& rng) {
    if (points.size() < 3) return std::nullopt;

    const double min_cos = std::cos(params.max_angle_deg * EIGEN_PI / 180.0);
    const auto n_points = static_cast<std::uint32_t>(points.size());
    auto pick = [&](std::mt19937& g) { return uniformIndex(g, n_points); };   // same everywhere

    // Score samples on a fixed random subset (all points if there are few): the share of each
    // surface in it is about the same as in the whole cloud, and many iterations stay cheap.
    // The refits below use all points.
    std::vector<const Eigen::Vector3d*> scored;
    if (params.score_points > 0 && points.size() > static_cast<std::size_t>(params.score_points)) {
        scored.reserve(static_cast<std::size_t>(params.score_points));
        for (int i = 0; i < params.score_points; ++i) scored.push_back(&points[pick(rng)]);
    } else {
        for (const auto& p : points) scored.push_back(&p);
    }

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
        for (const Eigen::Vector3d* p : scored) {
            if (std::abs(plane.height(*p)) < params.inlier_distance) ++count;
        }
        if (count > best_count) {
            best_count = count;
            best = plane;
        }
    }

    if (!best) return std::nullopt;

    // Refine on the best plane's inliers. Then refit on the whole slab a few times: with noise
    // wider than inlier_distance, the RANSAC plane often sits at one edge of the surface (or
    // tilts through it), and the thin band around it keeps it there; the slab holds the whole
    // surface, so each refit pulls the plane toward the middle of it and levels it.
    Plane refined = refitPlane(points, inliersOf(points, *best, params.inlier_distance), up);
    std::vector<int> inliers = inliersOf(points, refined, params.slab_half_thickness);
    for (int r = 0; r < params.slab_refits && static_cast<int>(inliers.size()) >= 3; ++r) {
        refined = refitPlane(points, inliers, up);
        inliers = inliersOf(points, refined, params.slab_half_thickness);
    }
    // A refit can tilt a weak plane (e.g. one cutting across a wall) past the angle limit.
    if (refined.n.dot(up) < min_cos) return std::nullopt;
    if (static_cast<int>(inliers.size()) < params.min_inliers) return std::nullopt;

    double height = 0.0;
    for (int i : inliers) height += up.dot(points[static_cast<std::size_t>(i)]);
    height /= static_cast<double>(inliers.size());
    return PlaneCandidate{refined, std::move(inliers), height};
}

}  // namespace

Eigen::Isometry3d floorFrame(const Plane& plane) {
    const Eigen::Vector3d z = plane.n;
    // World x without its component along n; fall back to world y if x is (almost) along n.
    Eigen::Vector3d x = Eigen::Vector3d::UnitX() - z.x() * z;
    if (x.norm() < 1e-3) x = Eigen::Vector3d::UnitY() - z.y() * z;
    x.normalize();
    const Eigen::Vector3d y = z.cross(x);
    const Eigen::Vector3d origin = -plane.d * z;   // on the plane: n·origin + d = 0

    // The rows of R are the floor axes in world coordinates, so R * v gives v's floor coordinates.
    Eigen::Matrix3d R;
    R.row(0) = x.transpose();
    R.row(1) = y.transpose();
    R.row(2) = z.transpose();

    Eigen::Isometry3d world_to_floor = Eigen::Isometry3d::Identity();
    world_to_floor.linear() = R;
    world_to_floor.translation() = -R * origin;   // p_floor = R * (p - origin)
    return world_to_floor;
}

std::optional<FloorFit> fitFloorPlane(const std::vector<Eigen::Vector3d>& points,
                                      const Eigen::Vector3d& up_hint, const FloorParams& params) {
    if (points.size() < 3 || up_hint.norm() < 1e-12) return std::nullopt;

    const Eigen::Vector3d up = up_hint.normalized();
    const double min_count = params.min_fraction * static_cast<double>(points.size());
    // One generator for all rounds, used only through rtvm/random.hpp: the same result for the
    // same seed on every platform.
    std::mt19937 rng(params.seed);

    std::vector<Eigen::Vector3d> remaining = points;
    std::optional<FloorFit> floor;
    double floor_height = 0.0;   // the chosen candidate's height (see below)
    for (int round = 0; round < params.max_planes; ++round) {
        const std::optional<PlaneCandidate> candidate = fitOnePlane(remaining, up, params, rng);
        if (!candidate) break;   // no more planes with enough support

        const int count = static_cast<int>(candidate->inliers.size());
        // Lowest = the smallest mean height of its points along up. (-d is the plane's height at
        // the world origin, which for a tilted plane can be far from where its points are.)
        if (count >= min_count && (!floor || candidate->height < floor_height)) {
            floor = FloorFit{candidate->plane, count};
            floor_height = candidate->height;
        }

        // Drop this plane's slab before the next round. inliers is sorted, so walk both.
        std::vector<Eigen::Vector3d> rest;
        rest.reserve(remaining.size() - candidate->inliers.size());
        std::size_t k = 0;
        for (int i = 0; i < static_cast<int>(remaining.size()); ++i) {
            if (k < candidate->inliers.size() && candidate->inliers[k] == i) {
                ++k;
            } else {
                rest.push_back(remaining[i]);
            }
        }
        remaining = std::move(rest);
    }
    return floor;
}

}  // namespace rtvm
