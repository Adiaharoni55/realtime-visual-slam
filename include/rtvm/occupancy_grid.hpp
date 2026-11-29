#pragma once

#include <optional>
#include <vector>

#include <Eigen/Core>
#include <opencv2/core.hpp>

namespace rtvm {

// A grid cell: column x, row y (y grows with the floor's +y).
struct Cell {
    int x = 0;
    int y = 0;
};
inline bool operator==(const Cell& a, const Cell& b) { return a.x == b.x && a.y == b.y; }
inline bool operator!=(const Cell& a, const Cell& b) { return !(a == b); }

// The cells on the straight line from a to b (Bresenham), starting with a and without b.
// Neighboring cells touch at least at a corner (8-connected); a == b gives an empty list.
std::vector<Cell> traceLine(Cell a, Cell b);

// How one depth point changes the grid. Heights are above the floor, in meters.
struct GridParams {
    double h_min = 0.10;          // obstacle band: a point this high...
    double h_max = 1.80;          // ...up to this high blocks the robot (walking robot for now)
    double floor_band = 0.05;     // |height| below this: the point is on the floor
    float l_occ = 0.85f;          // log-odds added to the cell an obstacle point hits
    float l_free = -0.4f;         // log-odds added to each cell a ray passes (weaker on purpose:
                                  // one ray grazing an edge shouldn't erase a wall)
};

// A top-down occupancy grid in floor coordinates. Each cell holds the log-odds that it is
// occupied: 0 = unknown, > 0 = occupied, < 0 = free. Evidence adds up (binary Bayes filter).
class OccupancyGrid {
public:
    // Log-odds are clamped to [-kMaxLogOdds, kMaxLogOdds] so a cell can still change its mind.
    static constexpr float kMaxLogOdds = 5.0f;

    // A grid of width x height cells of resolution meters; origin = the (x, y) of cell (0, 0)'s
    // lower-left corner. All cells start unknown.
    OccupancyGrid(double resolution, Eigen::Vector2d origin, int width, int height);

    // The smallest grid that holds the (x, y) of all points, plus margin meters on every side.
    // Throws std::invalid_argument if points is empty.
    static OccupancyGrid covering(const std::vector<Eigen::Vector3d>& points,
                                  double resolution = 0.05, double margin = 0.5);

    // The cell containing floor position (x, y), or nothing if it lies outside the grid.
    std::optional<Cell> worldToCell(double x, double y) const;

    // Adds delta to the cell's log-odds, clamped to [-kMaxLogOdds, kMaxLogOdds].
    // Throws std::out_of_range for a cell outside the grid (also logOdds, probability).
    void update(Cell cell, float delta);
    float logOdds(Cell cell) const;
    // P(occupied) = 1 - 1 / (1 + e^l): 0.5 for unknown.
    double probability(Cell cell) const;

    // Adds one frame's evidence. camera and points are in floor coordinates (z = height).
    // Obstacle points (h_min <= z <= h_max): cells along the ray are seen free, the hit cell
    // occupied. Floor points (|z| < floor_band): the ray and the hit cell are seen free.
    // Other points (below the floor, above the band) and points outside the grid are skipped;
    // so is the whole frame if the camera is outside the grid.
    // Each cell is updated at most once per frame (l_occ or l_free), and occupied wins: rays are
    // projected to 2D, so a ray to the wall behind a desk crosses the desk's cell high above it.
    void integrate(const Eigen::Vector3d& camera, const std::vector<Eigen::Vector3d>& points,
                   const GridParams& params = {});

    // One pixel per cell (CV_8UC1), +y up: unknown (|l| < 0.1) is 128 gray, otherwise
    // 255 * (1 - probability): white = free, black = occupied.
    cv::Mat toImage() const;

    double resolution() const { return resolution_; }
    Eigen::Vector2d origin() const { return origin_; }
    int width() const { return width_; }
    int height() const { return height_; }

private:
    int index(Cell cell) const;   // throws std::out_of_range

    double resolution_;
    Eigen::Vector2d origin_;
    int width_;
    int height_;
    std::vector<float> log_odds_;   // row-major: index = y * width + x
};

}  // namespace rtvm
