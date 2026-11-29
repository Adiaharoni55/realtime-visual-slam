#pragma once

#include <optional>
#include <vector>

#include <opencv2/core.hpp>

#include "rtvm/occupancy_grid.hpp"

namespace rtvm {

// Path planning on the occupancy grid. Masks here are CV_8UC1 with one pixel per cell and
// row = cell y (not flipped like the images): 255 = blocked, 0 = traversable.

// Blocked = everything that isn't free (log-odds <= -0.1). Unknown counts as blocked: a robot
// shouldn't drive where it hasn't looked.
cv::Mat blockedCells(const OccupancyGrid& grid);

// Inflate obstacles by the robot's radius (in cells): a cell whose center is closer than
// radius_cells to a blocked cell's center is blocked too (distance transform, Euclidean), so
// a path keeps the robot's body off walls. A gap stays open only if it is at least about
// 2 * radius wide.
cv::Mat inflate(const cv::Mat& blocked, double radius_cells);

// The shortest path from start to goal through unblocked cells (A*): 8-connected, step cost 1
// straight and sqrt(2) diagonal, octile-distance heuristic. A diagonal step is allowed only if
// both cells beside it are unblocked (no corner cutting). Returns the cells from start to
// goal, both included, or nothing if either is blocked or outside, or there is no path.
std::optional<std::vector<Cell>> planPath(const cv::Mat& blocked, Cell start, Cell goal);

// Path length in cells (1 per straight step, sqrt(2) per diagonal step).
double pathLength(const std::vector<Cell>& path);

// The unblocked cell farthest from start by path (Dijkstra over the same moves), or nothing
// if start is blocked or outside. Every cell it can return is reachable.
std::optional<Cell> farthestReachable(const cv::Mat& blocked, Cell start);

// The widest route from start to goal: the path whose narrowest point is as wide as possible
// (a maximin or bottleneck path: Dijkstra that maximizes the smallest clearance along the way
// instead of minimizing length). Clearance = a cell's distance to the nearest blocked cell
// center, in cells (as in inflate); a diagonal step also needs its two side cells, as in
// planPath. A robot of radius r cells has a path (planPath on inflate(blocked, r)) exactly when
// r <= clearance. Nothing if start or goal is blocked or there is no route at all.
struct Bottleneck {
    double clearance = 0.0;    // in cells: the widest robot radius that fits
    Cell where;                // the narrowest cell on the route
    std::vector<Cell> route;   // start to goal
};
std::optional<Bottleneck> widestPath(const cv::Mat& blocked, Cell start, Cell goal);

// Each unblocked cell's distance to the nearest blocked cell center, in cells (CV_32F, row = y);
// 0 on blocked cells.
cv::Mat clearance(const cv::Mat& blocked);

// The unblocked cell nearest to c (straight-line distance) within max_cells, c itself if it
// is unblocked, or nothing.
std::optional<Cell> nearestFree(const cv::Mat& blocked, Cell c, int max_cells);

}  // namespace rtvm
