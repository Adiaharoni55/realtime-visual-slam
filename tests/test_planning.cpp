#include <cmath>
#include <vector>

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include "rtvm/occupancy_grid.hpp"
#include "rtvm/planning.hpp"

using rtvm::Cell;

namespace {

// An open 30 x 20 cell area (row = y).
cv::Mat openArea() { return cv::Mat(20, 30, CV_8UC1, cv::Scalar(0)); }

void block(cv::Mat& m, int x, int y) { m.at<unsigned char>(y, x) = 255; }

// A wall across the area at column x, open only in rows [gap_from, gap_to).
cv::Mat wallWithGap(int x, int gap_from, int gap_to) {
    cv::Mat m = openArea();
    for (int y = 0; y < m.rows; ++y) {
        if (y < gap_from || y >= gap_to) block(m, x, y);
    }
    return m;
}

bool contains(const std::vector<Cell>& path, Cell c) {
    for (const Cell& p : path) {
        if (p == c) return true;
    }
    return false;
}

}  // namespace

// Nothing in the way: a straight row of cells, as long as the distance.
TEST(Planning, EmptyGridStraightPath) {
    const cv::Mat m = openArea();
    const auto path = rtvm::planPath(m, {2, 10}, {22, 10});
    ASSERT_TRUE(path.has_value());
    EXPECT_EQ(path->front(), Cell({2, 10}));
    EXPECT_EQ(path->back(), Cell({22, 10}));
    EXPECT_DOUBLE_EQ(rtvm::pathLength(*path), 20.0);
    for (const Cell& c : *path) EXPECT_EQ(c.y, 10);

    const auto diagonal = rtvm::planPath(m, {2, 2}, {12, 12});
    ASSERT_TRUE(diagonal.has_value());
    EXPECT_NEAR(rtvm::pathLength(*diagonal), 10.0 * std::sqrt(2.0), 1e-9);
}

// A wall with a one-cell gap: the path goes through the gap.
TEST(Planning, WallWithGapGoesThroughGap) {
    const cv::Mat m = wallWithGap(15, 5, 6);
    const auto path = rtvm::planPath(m, {5, 15}, {25, 15});
    ASSERT_TRUE(path.has_value());
    EXPECT_TRUE(contains(*path, {15, 5}));
}

TEST(Planning, WallWithoutGapNoPath) {
    const cv::Mat m = wallWithGap(15, 0, 0);
    EXPECT_FALSE(rtvm::planPath(m, {5, 15}, {25, 15}).has_value());
}

// A robot of radius 4 cells (0.2 m at 5 cm): a 6-cell gap (0.3 m) is narrower than its
// 8-cell body and gets blocked; a 10-cell gap (0.5 m) stays open.
TEST(Planning, InflationClosesNarrowGaps) {
    const double radius = 4.0;
    const cv::Mat narrow = rtvm::inflate(wallWithGap(15, 7, 13), radius);
    const cv::Mat wide = rtvm::inflate(wallWithGap(15, 5, 15), radius);
    EXPECT_FALSE(rtvm::planPath(narrow, {5, 10}, {25, 10}).has_value());
    const auto path = rtvm::planPath(wide, {5, 10}, {25, 10});
    ASSERT_TRUE(path.has_value());
    // The path keeps at least the radius from the wall cells: it passes the wall in rows 9-10.
    for (const Cell& c : *path) {
        if (c.x == 15) EXPECT_TRUE(c.y >= 9 && c.y <= 10) << c.y;
    }
    // Inflation keeps blocked cells blocked and adds the band around them.
    EXPECT_EQ(narrow.at<unsigned char>(0, 15), 255);
    EXPECT_EQ(narrow.at<unsigned char>(0, 12), 255);   // 3 cells from the wall: inside radius
    EXPECT_EQ(narrow.at<unsigned char>(0, 10), 0);     // 5 cells away: outside
}

// Two blocked cells touching at a corner: the path may not squeeze diagonally between them.
TEST(Planning, NoCornerCutting) {
    cv::Mat m = openArea();
    block(m, 5, 5);
    block(m, 6, 6);
    const auto path = rtvm::planPath(m, {5, 6}, {6, 5});
    ASSERT_TRUE(path.has_value());
    EXPECT_GT(rtvm::pathLength(*path), std::sqrt(2.0) + 1e-9);   // not the direct diagonal
    for (std::size_t i = 1; i < path->size(); ++i) {
        const Cell a = (*path)[i - 1], b = (*path)[i];
        if (a.x != b.x && a.y != b.y) {   // diagonal step: both side cells must be open
            EXPECT_EQ(m.at<unsigned char>(a.y, b.x), 0);
            EXPECT_EQ(m.at<unsigned char>(b.y, a.x), 0);
        }
    }
}

TEST(Planning, BlockedEndsGiveNoPath) {
    cv::Mat m = openArea();
    block(m, 3, 3);
    EXPECT_FALSE(rtvm::planPath(m, {3, 3}, {10, 10}).has_value());
    EXPECT_FALSE(rtvm::planPath(m, {10, 10}, {3, 3}).has_value());
    EXPECT_FALSE(rtvm::planPath(m, {10, 10}, {40, 3}).has_value());   // outside
}

// The farthest cell by path: behind a wall it's the far corner, reached through the gap.
TEST(Planning, FarthestReachable) {
    const cv::Mat m = wallWithGap(15, 0, 2);   // gap at the top (rows 0-1)
    const auto far = rtvm::farthestReachable(m, {0, 19});
    ASSERT_TRUE(far.has_value());
    EXPECT_EQ(*far, Cell({29, 19}));   // bottom right: around the wall's top end
    EXPECT_TRUE(rtvm::planPath(m, {0, 19}, *far).has_value());
}

TEST(Planning, NearestFree) {
    cv::Mat m = openArea();
    for (int y = 8; y <= 12; ++y) {
        for (int x = 8; x <= 12; ++x) block(m, x, y);
    }
    EXPECT_EQ(rtvm::nearestFree(m, {3, 3}, 2), Cell({3, 3}));   // already free
    const auto near = rtvm::nearestFree(m, {10, 10}, 5);
    ASSERT_TRUE(near.has_value());
    EXPECT_EQ(std::abs(near->x - 10) + std::abs(near->y - 10), 3);   // just outside the block
    EXPECT_FALSE(rtvm::nearestFree(m, {10, 10}, 2).has_value());
}

// From a grid: only free cells are open; unknown and occupied are blocked.
TEST(Planning, UnknownIsBlocked) {
    rtvm::OccupancyGrid grid(0.05, Eigen::Vector2d(-1.0, -1.0), 60, 40);
    grid.integrate({0.0, 0.0, 1.0}, {{1.5, 0.0, 0.5}});   // ray: free cells, hit: occupied
    const cv::Mat blocked = rtvm::blockedCells(grid);
    const Cell ray = *grid.worldToCell(0.75, 0.0), hit = *grid.worldToCell(1.5, 0.0);
    const Cell unknown = *grid.worldToCell(-0.9, 0.9);
    EXPECT_EQ(blocked.at<unsigned char>(ray.y, ray.x), 0);
    EXPECT_EQ(blocked.at<unsigned char>(hit.y, hit.x), 255);
    EXPECT_EQ(blocked.at<unsigned char>(unknown.y, unknown.x), 255);
}

// The widest robot that fits agrees with the planner: for every radius, A* on the inflated
// mask finds a path exactly when radius <= the bottleneck clearance. And the bottleneck is in
// the gap.
TEST(Planning, WidestPathMatchesPlanner) {
    const cv::Mat m = wallWithGap(15, 7, 13);   // a 6-cell gap
    const auto b = rtvm::widestPath(m, {5, 10}, {25, 10});
    ASSERT_TRUE(b.has_value());
    // Rows 7-12 are open; the best cells (rows 9, 10) are 3 cells from the nearest wall cell.
    EXPECT_NEAR(b->clearance, 3.0, 1e-6);
    EXPECT_EQ(b->where.x, 15);
    EXPECT_TRUE(b->where.y >= 7 && b->where.y < 13);
    EXPECT_EQ(b->route.front(), Cell({5, 10}));
    EXPECT_EQ(b->route.back(), Cell({25, 10}));
    for (double r = 0.5; r <= 6.0; r += 0.25) {
        const bool fits = rtvm::planPath(rtvm::inflate(m, r), {5, 10}, {25, 10}).has_value();
        EXPECT_EQ(fits, r <= b->clearance) << "radius " << r;
    }
}

// With no route at all there's no bottleneck either.
TEST(Planning, WidestPathNoRoute) {
    EXPECT_FALSE(rtvm::widestPath(wallWithGap(15, 0, 0), {5, 10}, {25, 10}).has_value());
}

// A diagonal squeeze between two corner-touching blocks is no route (no corner cutting), so
// the widest route goes around.
TEST(Planning, WidestPathNoCornerCutting) {
    cv::Mat m = openArea();
    block(m, 5, 5);
    block(m, 6, 6);
    const auto b = rtvm::widestPath(m, {5, 6}, {6, 5});
    ASSERT_TRUE(b.has_value());
    EXPECT_GT(b->route.size(), 2u);
}
