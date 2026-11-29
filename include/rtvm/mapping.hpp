#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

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
    // RANSAC tries (3 random points each). Many, because the floor can be ~10% of what is left
    // once the desks are removed: 3 floor points come up in only 0.1% of the tries.
    int iterations = 4000;
    int score_points = 5000;           // tries are scored on this many random points (0 = all)
    double inlier_distance = 0.02;     // meters: a point this close to the plane supports it
    double max_angle_deg = 20.0;       // the floor normal may differ from up_hint by at most this
    // A found plane claims every point within this distance (meters): they count as its support
    // and are removed before the next round. Thicker than inlier_distance, so that a cluttered
    // desk top is used up in one round and the floor's noisy far-away points still count.
    double slab_half_thickness = 0.05;
    int slab_refits = 5;               // refits on the whole slab after the first one (see .cpp)
    int min_inliers = 50;              // a plane with fewer supporting points ends the search
    int max_planes = 4;                // how many horizontal planes to look for (floor, desks, ...)
    double min_fraction = 0.05;        // a floor candidate needs this share of all points
    std::uint32_t seed = 42;           // random seed: the same result on every platform
};

// A fitted floor and how many points support it.
struct FloorFit {
    Plane plane;
    int inliers = 0;   // points within slab_half_thickness of the plane (not counting points
                       // already claimed by a plane found in an earlier round)
};

// Finds the floor in a point cloud with sequential RANSAC. Each round finds the plane with the
// most inliers whose normal is within max_angle_deg of up_hint (e.g. the direction opposite
// gravity), refits it on its inliers (least squares), and removes those inliers before the next
// round (a slab of slab_half_thickness). The hint keeps walls out; up to max_planes horizontal
// planes are found (floor, desk tops, ...), stopping early at one with fewer than min_inliers.
// Of the planes holding at least min_fraction of all points, the lowest along up is the floor:
// a desk can have more points than the floor, but nothing large lies below the floor.
// up_hint need not be unit length. Repeatable for a given params.seed, on every platform
// (sampling uses rtvm/random.hpp, not the standard library's distributions).
// Returns nothing if there are fewer than 3 points or no plane qualifies.
std::optional<FloorFit> fitFloorPlane(const std::vector<Eigen::Vector3d>& points,
                                      const Eigen::Vector3d& up_hint,
                                      const FloorParams& params = {});

// World -> floor coordinates: z is the height above the plane (plane.height(p)), x and y lie in
// the plane. x is the world x-axis projected onto the plane (the world y-axis if x is nearly
// perpendicular to it), y = z cross x, origin = the point of the plane closest to the world origin.
// A rigid transform: it keeps distances. plane.n must be unit length.
Eigen::Isometry3d floorFrame(const Plane& plane);

}  // namespace rtvm
