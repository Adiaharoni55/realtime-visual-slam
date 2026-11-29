#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include <Eigen/Core>

#include "rtvm/occupancy_grid.hpp"

namespace rtvm {

// Turning wall cells into straight wall segments. From above, a vertical wall is a line, so
// everything here is 2D, in floor coordinates (meters).

struct WallParams {
    double min_height = 1.5;        // wall candidates: occupied cells at least this tall
    int iterations = 1000;          // RANSAC tries per line (2 random points each)
    double inlier_distance = 0.05;  // meters from the line (one 5 cm cell)
    double remove_distance = 0.15;  // after a line is found, points this close are removed, so
                                    // a thick wall or cupboard gives one line, not several
    bool boundary_only = true;      // candidates: only tall cells next to a free cell (the face
                                    // the room sees), not the inside of thick structures
    int min_line_points = 30;       // stop when the best line has fewer (30 cells = 1.5 m)
    int max_lines = 20;
    double max_gap = 0.5;           // split a line's points where they're farther apart (doors)
    double min_length = 1.0;        // keep segments at least this long
    double snap_deg = 10.0;         // snap to the room's axes when within this angle
    std::uint32_t seed = 42;
};

struct WallSegment {
    Eigen::Vector2d a, b;           // end points (floor x, y in meters)
    double raw_angle_deg = 0.0;     // direction as fitted, in [0, 180)
    double angle_deg = 0.0;         // after snapping (= raw_angle_deg if not snapped)
    bool snapped = false;
    int support = 0;                // points on this segment

    double length() const { return (b - a).norm(); }
    Eigen::Vector2d middle() const { return 0.5 * (a + b); }
};

// The cell centers of occupied cells (log-odds >= 0.1) whose max height is >= min_height;
// with boundary_only, only those with a free cell among their 4 neighbors.
std::vector<Eigen::Vector2d> wallCandidates(const OccupancyGrid& grid, double min_height,
                                            bool boundary_only = true);

// Walls in a set of 2D points:
// 1. Sequential RANSAC: the line through 2 random points with the most points within
//    inlier_distance, refit by least squares (2x2 scatter matrix); its points are removed and
//    the search repeats while the best line has at least min_line_points.
// 2. Each line's points are projected onto it, sorted, and split where they're more than
//    max_gap apart; pieces at least min_length long become segments.
// 3. Manhattan snap: the room's main direction is the length-weighted average of the segment
//    angles modulo 90 degrees. Segments within snap_deg of it (or of it + 90) get exactly that
//    angle, and only their offset is refit; the others keep their fitted angle.
// Sorted by length, longest first. Repeatable for a given seed on every platform.
std::vector<WallSegment> extractWalls(const std::vector<Eigen::Vector2d>& points,
                                      const WallParams& params = {});

// The room's main direction (degrees in [0, 90)): the length-weighted average of the segment
// angles modulo 90. Nothing if there are no walls.
std::optional<double> mainDirection(const std::vector<WallSegment>& walls);

// The room's size along its two axes (the longest snapped wall's direction and +90 degrees):
// for each axis, the distance between the longest wall in that direction and the longest
// parallel wall at least 1 m away from it. Uses snapped walls only.
struct RoomSize {
    std::optional<double> along_main;   // between walls at the main direction
    std::optional<double> across;       // between walls at the main direction + 90
};
RoomSize roomSize(const std::vector<WallSegment>& walls);

// Walls assume a right-angled (Manhattan) room: segments that didn't snap to the room's axes
// are furniture or clutter ("other structure"), not walls. Splits extractWalls' result.
struct WallsAndOther {
    std::vector<WallSegment> walls;   // snapped
    std::vector<WallSegment> other;   // not snapped
};
WallsAndOther splitManhattan(const std::vector<WallSegment>& segments);

// For each wall of other: the reference wall with a raw angle within max_angle_deg whose
// segment is nearest to the other wall's middle (and within max_distance). Run it both ways
// for precision (other's walls with a match) and recall (reference walls with a match).
struct WallMatch {
    int other = -1;                     // index into other
    int reference = -1;                 // index into reference, -1 if none matched
    double angle_diff_deg = 0.0;        // |raw angle difference|, in [0, 90]
    double offset = 0.0;                // distance from other's middle to the reference line
};
std::vector<WallMatch> matchWalls(const std::vector<WallSegment>& reference,
                                  const std::vector<WallSegment>& other,
                                  double max_angle_deg = 10.0, double max_distance = 0.5);

}  // namespace rtvm
