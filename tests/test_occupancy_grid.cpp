#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>
#include <Eigen/Core>

#include "rtvm/occupancy_grid.hpp"

using rtvm::Cell;

// gtest prints a failing Cell as (x, y) instead of raw bytes.
namespace rtvm {
void PrintTo(const Cell& c, std::ostream* os) { *os << '(' << c.x << ", " << c.y << ')'; }
}  // namespace rtvm

namespace {

// What every Bresenham line from a to b must satisfy: starts at a, one cell per step along the
// longer axis, neighbors touch, the last cell touches b, and no cell is more than half a cell
// off the ideal line along the shorter axis.
void expectValidLine(Cell a, Cell b) {
    SCOPED_TRACE(::testing::Message() << "line (" << a.x << ", " << a.y << ") -> (" << b.x
                                      << ", " << b.y << ")");
    const std::vector<Cell> cells = rtvm::traceLine(a, b);
    const int dx = b.x - a.x, dy = b.y - a.y;
    const int steps = std::max(std::abs(dx), std::abs(dy));
    ASSERT_EQ(static_cast<int>(cells.size()), steps);
    if (steps == 0) return;

    EXPECT_EQ(cells.front(), a);
    auto chebyshev = [](Cell p, Cell q) {
        return std::max(std::abs(p.x - q.x), std::abs(p.y - q.y));
    };
    for (std::size_t i = 1; i < cells.size(); ++i) EXPECT_EQ(chebyshev(cells[i - 1], cells[i]), 1);
    EXPECT_EQ(chebyshev(cells.back(), b), 1);

    for (const Cell& c : cells) {
        if (std::abs(dx) >= std::abs(dy)) {
            const double ideal_y = a.y + static_cast<double>(c.x - a.x) * dy / dx;
            EXPECT_LE(std::abs(c.y - ideal_y), 0.5 + 1e-9);
        } else {
            const double ideal_x = a.x + static_cast<double>(c.y - a.y) * dx / dy;
            EXPECT_LE(std::abs(c.x - ideal_x), 0.5 + 1e-9);
        }
    }
}

}  // namespace

// ---- traceLine ----

TEST(TraceLine, Horizontal) {
    EXPECT_EQ(rtvm::traceLine({0, 0}, {3, 0}), (std::vector<Cell>{{0, 0}, {1, 0}, {2, 0}}));
}

TEST(TraceLine, Vertical) {
    EXPECT_EQ(rtvm::traceLine({2, 1}, {2, 4}), (std::vector<Cell>{{2, 1}, {2, 2}, {2, 3}}));
}

TEST(TraceLine, Diagonal45) {
    EXPECT_EQ(rtvm::traceLine({0, 0}, {3, 3}), (std::vector<Cell>{{0, 0}, {1, 1}, {2, 2}}));
}

TEST(TraceLine, Steep) {
    // 1 across, 5 up: x changes once, in the middle.
    EXPECT_EQ(rtvm::traceLine({0, 0}, {1, 5}),
              (std::vector<Cell>{{0, 0}, {0, 1}, {0, 2}, {1, 3}, {1, 4}}));
    expectValidLine({0, 0}, {2, 7});
}

TEST(TraceLine, SameCellIsEmpty) {
    EXPECT_TRUE(rtvm::traceLine({4, -2}, {4, -2}).empty());
}

// Every direction: the 8 axis/diagonal ones, and shallow and steep lines in all 8 octants.
TEST(TraceLine, AllDirections) {
    const Cell a{10, -3};
    for (int sx : {-1, 0, 1}) {
        for (int sy : {-1, 0, 1}) {
            if (sx == 0 && sy == 0) continue;
            expectValidLine(a, {a.x + 4 * sx, a.y + 4 * sy});    // axis or 45 degrees
            expectValidLine(a, {a.x + 7 * sx, a.y + 3 * sy});    // shallow
            expectValidLine(a, {a.x + 3 * sx, a.y + 7 * sy});    // steep
        }
    }
}

// ---- OccupancyGrid basics ----

TEST(OccupancyGrid, WorldToCell) {
    const rtvm::OccupancyGrid grid(0.05, Eigen::Vector2d(-1.0, -2.0), 40, 60);   // 2 m x 3 m
    EXPECT_EQ(grid.worldToCell(-1.0, -2.0), Cell({0, 0}));
    EXPECT_EQ(grid.worldToCell(0.0, 0.0), Cell({20, 40}));
    EXPECT_EQ(grid.worldToCell(0.99, 0.99), Cell({39, 59}));
    EXPECT_FALSE(grid.worldToCell(1.01, 0.0).has_value());   // past the right edge
    EXPECT_FALSE(grid.worldToCell(-1.01, 0.0).has_value());  // past the left edge
    EXPECT_FALSE(grid.worldToCell(0.0, 1e300).has_value());  // huge: no int overflow
    EXPECT_FALSE(grid.worldToCell(std::nan(""), 0.0).has_value());
}

TEST(OccupancyGrid, StartsUnknownAndClamps) {
    rtvm::OccupancyGrid grid(0.05, Eigen::Vector2d::Zero(), 4, 4);
    EXPECT_FLOAT_EQ(grid.logOdds({1, 1}), 0.0f);
    EXPECT_DOUBLE_EQ(grid.probability({1, 1}), 0.5);

    for (int i = 0; i < 100; ++i) grid.update({1, 1}, 0.85f);
    EXPECT_FLOAT_EQ(grid.logOdds({1, 1}), rtvm::OccupancyGrid::kMaxLogOdds);
    for (int i = 0; i < 100; ++i) grid.update({2, 2}, -0.4f);
    EXPECT_FLOAT_EQ(grid.logOdds({2, 2}), -rtvm::OccupancyGrid::kMaxLogOdds);

    // probability = 1 - 1 / (1 + e^l)
    EXPECT_NEAR(grid.probability({1, 1}), 1.0 - 1.0 / (1.0 + std::exp(5.0)), 1e-6);
    EXPECT_THROW(grid.update({4, 0}, 1.0f), std::out_of_range);
    EXPECT_THROW(grid.logOdds({0, -1}), std::out_of_range);
}

TEST(OccupancyGrid, CoveringHoldsAllPointsWithMargin) {
    const std::vector<Eigen::Vector3d> points{{-1.0, 0.5, 0.0}, {2.0, 3.0, 1.0}, {0.3, -0.7, 9.0}};
    const rtvm::OccupancyGrid grid = rtvm::OccupancyGrid::covering(points, 0.05, 0.5);
    EXPECT_TRUE(grid.origin().isApprox(Eigen::Vector2d(-1.5, -1.2)));
    for (const auto& p : points) EXPECT_TRUE(grid.worldToCell(p.x(), p.y()).has_value());
    EXPECT_TRUE(grid.worldToCell(-1.45, 3.45).has_value());    // inside the margin
    EXPECT_FALSE(grid.worldToCell(-1.55, 0.0).has_value());    // beyond it
    EXPECT_THROW(rtvm::OccupancyGrid::covering({}), std::invalid_argument);
}

TEST(OccupancyGrid, ImageColorsAndFlip) {
    rtvm::OccupancyGrid grid(0.05, Eigen::Vector2d::Zero(), 3, 2);
    grid.update({0, 0}, 5.0f);    // occupied, bottom-left
    grid.update({2, 1}, -5.0f);   // free, top-right
    const cv::Mat image = grid.toImage();
    ASSERT_EQ(image.type(), CV_8UC1);
    ASSERT_EQ(image.rows, 2);
    ASSERT_EQ(image.cols, 3);
    EXPECT_LE(image.at<unsigned char>(1, 0), 2);     // bottom row of the image = y 0: black
    EXPECT_GE(image.at<unsigned char>(0, 2), 253);   // top row = y 1: white
    EXPECT_EQ(image.at<unsigned char>(0, 0), 128);   // unknown: gray
}

// ---- Integrating frames: a wall seen from the origin ----

// Camera at (0, 0), 1 m up; a wall at x = 2 m from y = -1 to 1, 0.5 m high; 10 frames.
class WallScene : public ::testing::Test {
protected:
    void SetUp() override {
        std::vector<Eigen::Vector3d> wall;
        for (int iy = 0; iy <= 100; ++iy) {
            for (int iz = 0; iz <= 10; ++iz) wall.emplace_back(2.0, -1.0 + 0.02 * iy, 0.05 * iz);
        }
        std::vector<Eigen::Vector3d> everything = wall;
        everything.push_back(camera);
        grid = rtvm::OccupancyGrid::covering(everything);   // x from -0.5 to 2.5 m
        for (int frame = 0; frame < 10; ++frame) grid.integrate(camera, wall);
    }

    float logOddsAt(double x, double y) const {
        const auto cell = grid.worldToCell(x, y);
        if (!cell) ADD_FAILURE() << "(" << x << ", " << y << ") is outside the grid";
        return cell ? grid.logOdds(*cell) : 0.0f;
    }

    const Eigen::Vector3d camera{0.0, 0.0, 1.0};
    rtvm::OccupancyGrid grid{0.05, Eigen::Vector2d::Zero(), 1, 1};
};

TEST_F(WallScene, WallIsOccupied) {
    for (double y = -0.95; y <= 0.95; y += 0.05) {
        EXPECT_GT(logOddsAt(2.0, y), 1.0f) << "y = " << y;
    }
}

TEST_F(WallScene, SpaceInFrontIsFree) {
    // The rays fill the wedge |y| <= x / 2; stay a bit inside it.
    for (double x = 0.1; x <= 1.9; x += 0.05) {
        for (double y = -0.4 * x; y <= 0.4 * x; y += 0.05) {
            EXPECT_LT(logOddsAt(x, y), -1.0f) << "(" << x << ", " << y << ")";
        }
    }
}

TEST_F(WallScene, BehindWallIsUnknown) {
    for (double x = 2.15; x <= 2.45; x += 0.05) {
        for (double y = -1.0; y <= 1.0; y += 0.1) {
            EXPECT_FLOAT_EQ(logOddsAt(x, y), 0.0f) << "(" << x << ", " << y << ")";
        }
    }
}

// Many points in one cell in one frame are one observation: the cell gets l_occ once.
TEST(OccupancyGrid, OneUpdatePerCellPerFrame) {
    rtvm::OccupancyGrid grid(0.05, Eigen::Vector2d(-1.0, -1.0), 60, 40);
    const std::vector<Eigen::Vector3d> points(100, Eigen::Vector3d(1.51, 0.01, 0.5));
    grid.integrate({0.0, 0.0, 1.0}, points);
    const rtvm::GridParams params;
    EXPECT_FLOAT_EQ(grid.logOdds(*grid.worldToCell(1.51, 0.01)), params.l_occ);
    EXPECT_FLOAT_EQ(grid.logOdds(*grid.worldToCell(0.75, 0.0)), params.l_free);
}

// Camera 1.5 m up, a desk top (0.75 m) at x = 1..1.5, a wall at x = 3 seen above the desk.
// In 2D, every ray to the wall crosses the desk's cells; the desk must stay occupied.
TEST(OccupancyGrid, DeskSurvivesRaysPassingOver) {
    std::vector<Eigen::Vector3d> points;
    for (int ix = 0; ix <= 25; ++ix) {
        for (int iy = 0; iy <= 20; ++iy) {
            points.emplace_back(1.0 + 0.02 * ix, -0.2 + 0.02 * iy, 0.75);
        }
    }
    for (int iy = 0; iy <= 100; ++iy) {
        for (int iz = 0; iz <= 16; ++iz) {
            points.emplace_back(3.0, -1.0 + 0.02 * iy, 0.8 + 0.05 * iz);
        }
    }
    rtvm::OccupancyGrid grid(0.05, Eigen::Vector2d(-0.5, -1.5), 80, 60);
    for (int frame = 0; frame < 10; ++frame) grid.integrate({0.0, 0.0, 1.5}, points);

    for (double x = 1.05; x <= 1.45; x += 0.1) {
        for (double y = -0.15; y <= 0.15; y += 0.1) {
            EXPECT_GT(grid.logOdds(*grid.worldToCell(x, y)), 1.0f) << "(" << x << ", " << y << ")";
        }
    }
    EXPECT_LT(grid.logOdds(*grid.worldToCell(0.5, 0.0)), -1.0f);   // in front of the desk: free
}

// Points below the floor or above the band leave the grid untouched.
TEST(OccupancyGrid, IgnoresPointsOutsideBands) {
    rtvm::OccupancyGrid grid(0.05, Eigen::Vector2d(-1.0, -1.0), 60, 40);
    grid.integrate({0.0, 0.0, 1.0}, {{1.5, 0.0, -0.2}, {1.5, 0.3, 2.2}, {1.5, -0.3, 0.07}});
    for (int y = 0; y < grid.height(); ++y) {
        for (int x = 0; x < grid.width(); ++x) ASSERT_FLOAT_EQ(grid.logOdds({x, y}), 0.0f);
    }
}

// A floor point clears its own cell too: the robot can stand there.
TEST(OccupancyGrid, FloorPointClearsEndCell) {
    rtvm::OccupancyGrid grid(0.05, Eigen::Vector2d(-1.0, -1.0), 60, 40);
    grid.integrate({0.0, 0.0, 1.0}, {{1.5, 0.0, 0.01}});
    EXPECT_LT(grid.logOdds(*grid.worldToCell(1.5, 0.0)), 0.0f);
    EXPECT_LT(grid.logOdds(*grid.worldToCell(0.75, 0.0)), 0.0f);
}
