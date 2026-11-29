#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include <Eigen/Core>

namespace rtvm {

// A plane n·p + d = 0, with n a unit normal pointing "up" (toward the hint it was fitted with).
struct Plane {
    Eigen::Vector3d n = Eigen::Vector3d::UnitZ();
    double d = 0.0;

    // Signed distance of p above the plane (positive on the side n points to), in meters.
    double height(const Eigen::Vector3d& p) const { return n.dot(p) + d; }
};

// Tuning parameters for fitFloorPlane.
struct FloorParams {
    int iterations = 500;              // RANSAC tries (3 random points each)
    double inlier_distance = 0.02;     // meters: a point this close to the plane supports it
    double max_angle_deg = 15.0;       // the floor normal may differ from up_hint by at most this
    int min_inliers = 50;              // fewer supporting points than this: no floor found
    std::uint32_t seed = 42;           // random seed, so results (and tests) are repeatable
};

// Finds the floor in a point cloud with RANSAC: the plane with the most inliers whose normal
// is within max_angle_deg of up_hint (e.g. the direction opposite gravity). The hint is what
// makes the floor win over a bigger wall. The best plane is then refit on its inliers
// (least squares). up_hint need not be unit length.
// Returns nothing if there are fewer than 3 points or no plane reaches min_inliers.
std::optional<Plane> fitFloorPlane(const std::vector<Eigen::Vector3d>& points,
                                   const Eigen::Vector3d& up_hint,
                                   const FloorParams& params = {});

}  // namespace rtvm
