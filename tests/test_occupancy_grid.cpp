#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>
#include <Eigen/Core>

#include "rtvm/occupancy_grid.hpp"
#include "rtvm/segmentation.hpp"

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

// ---- Semantic labels ----

// The wall scene, every point segmented as "chair": the wall cells end up labeled chair.
TEST(OccupancyGridLabels, ChairWallIsLabeledChair) {
    std::vector<Eigen::Vector3d> wall;
    for (int iy = 0; iy <= 100; ++iy) {
        for (int iz = 0; iz <= 10; ++iz) wall.emplace_back(2.0, -1.0 + 0.02 * iy, 0.05 * iz);
    }
    const std::vector<std::uint8_t> classes(wall.size(), rtvm::voc::kChair);
    rtvm::OccupancyGrid grid(0.05, Eigen::Vector2d(-0.5, -1.5), 60, 60);
    for (int frame = 0; frame < 10; ++frame) grid.integrate({0.0, 0.0, 1.0}, wall, classes);

    for (double y = -0.95; y <= 0.95; y += 0.05) {
        const auto label = grid.label(*grid.worldToCell(2.0, y));
        ASSERT_TRUE(label.has_value()) << "y = " << y;   // occupied
        EXPECT_EQ(*label, rtvm::CellLabel::kChair) << "y = " << y;
    }
    EXPECT_FALSE(grid.label(*grid.worldToCell(1.0, 0.0)).has_value());   // free: no label

    const cv::Mat image = grid.toLabelImage();
    ASSERT_EQ(image.type(), CV_8UC3);
    const rtvm::Cell c = *grid.worldToCell(2.0, 0.0);
    EXPECT_EQ(image.at<cv::Vec3b>(grid.height() - 1 - c.y, c.x),
              rtvm::labelColor(rtvm::CellLabel::kChair));
}

// Points on a person leave the grid exactly as it was: no rays, no hits, no votes.
TEST(OccupancyGridLabels, PersonPointsChangeNothing) {
    std::vector<Eigen::Vector3d> points;
    for (int i = 0; i <= 20; ++i) {
        points.emplace_back(1.5, -0.5 + 0.05 * i, 0.5);    // body
        points.emplace_back(1.5, -0.5 + 0.05 * i, 0.01);   // feet on the floor
    }
    const std::vector<std::uint8_t> classes(points.size(), rtvm::voc::kPerson);
    rtvm::OccupancyGrid grid(0.05, Eigen::Vector2d(-1.0, -1.0), 60, 40);
    for (int frame = 0; frame < 5; ++frame) grid.integrate({0.0, 0.0, 1.0}, points, classes);

    for (int y = 0; y < grid.height(); ++y) {
        for (int x = 0; x < grid.width(); ++x) {
            ASSERT_FLOAT_EQ(grid.logOdds({x, y}), 0.0f);
            for (std::uint16_t v : grid.votes({x, y})) ASSERT_EQ(v, 0);
        }
    }
}

namespace {

// One cell at (1.51, 0.01), seen in several frames. Each frame is the list of VOC classes of
// the obstacle points that land in the cell in that frame.
rtvm::OccupancyGrid cellSeenIn(const std::vector<std::vector<std::uint8_t>>& frames) {
    rtvm::OccupancyGrid grid(0.05, Eigen::Vector2d(-1.0, -1.0), 60, 40);
    for (const auto& classes : frames) {
        const std::vector<Eigen::Vector3d> points(classes.size(), Eigen::Vector3d(1.51, 0.01, 0.5));
        grid.integrate({0.0, 0.0, 1.0}, points, classes);
    }
    return grid;
}

// n frames whose points in the cell all have the given class.
std::vector<std::vector<std::uint8_t>> frames(int n, std::uint8_t voc_class, int points = 1) {
    const std::vector<std::uint8_t> one_frame(static_cast<std::size_t>(points), voc_class);
    return std::vector<std::vector<std::uint8_t>>(static_cast<std::size_t>(n), one_frame);
}

std::vector<std::vector<std::uint8_t>> operator+(std::vector<std::vector<std::uint8_t>> a,
                                                 const std::vector<std::vector<std::uint8_t>>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

rtvm::CellLabel labelOf(const rtvm::OccupancyGrid& grid) {
    return *grid.label(*grid.worldToCell(1.51, 0.01));
}

int votesFor(const rtvm::OccupancyGrid& grid, rtvm::CellLabel label) {
    return grid.votes(*grid.worldToCell(1.51, 0.01))[static_cast<std::size_t>(label)];
}

}  // namespace

// Votes count frames, not points: one frame with 42 "sofa" points (a blurry misread) is one
// vote and gives no label; the same class in 3 frames does.
TEST(OccupancyGridLabels, OneBadFrameNoLabelThreeFramesLabel) {
    const rtvm::OccupancyGrid one_frame = cellSeenIn(frames(1, rtvm::voc::kSofa, 42));
    EXPECT_EQ(votesFor(one_frame, rtvm::CellLabel::kSofa), 1);
    EXPECT_EQ(labelOf(one_frame), rtvm::CellLabel::kObstacle);

    const rtvm::OccupancyGrid three_frames = cellSeenIn(frames(3, rtvm::voc::kChair));
    EXPECT_EQ(votesFor(three_frames, rtvm::CellLabel::kChair), 3);
    EXPECT_EQ(labelOf(three_frames), rtvm::CellLabel::kChair);
}

// The share counts "none" too: a wall seen 40 times as background and 3 times as chair
// (3 of 43 votes) stays an unlabeled obstacle.
TEST(OccupancyGridLabels, BackgroundVotesCountInShare) {
    const rtvm::OccupancyGrid wall =
        cellSeenIn(frames(40, rtvm::voc::kBackground) + frames(3, rtvm::voc::kChair));
    EXPECT_EQ(votesFor(wall, rtvm::CellLabel::kObstacle), 40);
    EXPECT_EQ(votesFor(wall, rtvm::CellLabel::kChair), 3);
    EXPECT_EQ(labelOf(wall), rtvm::CellLabel::kObstacle);
}

// The share boundary is exact (integer fraction, default 1/3): 3 chair votes of 9 is exactly
// a third and gets the label; 3 of 10 doesn't.
TEST(OccupancyGridLabels, ShareBoundaryIsExact) {
    const std::uint8_t chair = rtvm::voc::kChair, bg = rtvm::voc::kBackground;
    EXPECT_EQ(labelOf(cellSeenIn(frames(6, bg) + frames(3, chair))), rtvm::CellLabel::kChair);
    EXPECT_EQ(labelOf(cellSeenIn(frames(7, bg) + frames(3, chair))), rtvm::CellLabel::kObstacle);
}

// The share comes from GridParams: with 1/2 (a strict majority needs more), 3 of 6 passes the
// >= test only because it's exactly half; 3 of 7 fails.
TEST(OccupancyGridLabels, ShareIsAParameter) {
    rtvm::GridParams half;
    half.label_share_num = 1;
    half.label_share_den = 2;
    const std::uint8_t chair = rtvm::voc::kChair, bg = rtvm::voc::kBackground;
    const rtvm::OccupancyGrid six = cellSeenIn(frames(3, bg) + frames(3, chair));
    const rtvm::OccupancyGrid seven = cellSeenIn(frames(4, bg) + frames(3, chair));
    EXPECT_EQ(six.label(*six.worldToCell(1.51, 0.01), half), rtvm::CellLabel::kChair);
    EXPECT_EQ(seven.label(*seven.worldToCell(1.51, 0.01), half), rtvm::CellLabel::kObstacle);
    EXPECT_EQ(labelOf(seven), rtvm::CellLabel::kChair);   // default 1/3: 3 of 7 passes

    rtvm::GridParams more_frames;
    more_frames.min_label_votes = 4;
    EXPECT_EQ(six.label(*six.worldToCell(1.51, 0.01), more_frames), rtvm::CellLabel::kObstacle);
}

// Within one frame the cell votes for the class most of its points had; ties go to "none".
TEST(OccupancyGridLabels, OneVotePerFrameForTheMostCommonClass) {
    using V = std::vector<std::uint8_t>;
    const std::uint8_t chair = rtvm::voc::kChair, bg = rtvm::voc::kBackground;
    const rtvm::OccupancyGrid grid = cellSeenIn({V{chair, chair, bg}, V{chair, bg}});
    EXPECT_EQ(votesFor(grid, rtvm::CellLabel::kChair), 1);      // frame 1: 2 chair vs 1 none
    EXPECT_EQ(votesFor(grid, rtvm::CellLabel::kObstacle), 1);   // frame 2: tie -> none
}

// 2 chair frames + 2 table frames: no class has 3 votes, and they tie, so unlabeled.
TEST(OccupancyGridLabels, TiedVotesStayUnlabeled) {
    const rtvm::OccupancyGrid grid =
        cellSeenIn(frames(2, rtvm::voc::kChair) + frames(2, rtvm::voc::kDiningTable));
    EXPECT_EQ(votesFor(grid, rtvm::CellLabel::kChair), 2);
    EXPECT_EQ(votesFor(grid, rtvm::CellLabel::kTable), 2);
    EXPECT_EQ(labelOf(grid), rtvm::CellLabel::kObstacle);
}

// The rules separately: 3 vs 3 is a tie between two furniture classes; 3 vs 2 wins; 2 vs 0 has
// the share but too few frames.
TEST(OccupancyGridLabels, LabelNeedsThreeFramesAndNoTie) {
    const std::uint8_t chair = rtvm::voc::kChair, table = rtvm::voc::kDiningTable;
    EXPECT_EQ(labelOf(cellSeenIn(frames(3, chair) + frames(3, table))), rtvm::CellLabel::kObstacle);
    EXPECT_EQ(labelOf(cellSeenIn(frames(3, chair) + frames(2, table))), rtvm::CellLabel::kChair);
    EXPECT_EQ(labelOf(cellSeenIn(frames(2, chair))), rtvm::CellLabel::kObstacle);
}

TEST(OccupancyGridLabels, ClassesMustMatchPoints) {
    rtvm::OccupancyGrid grid(0.05, Eigen::Vector2d::Zero(), 10, 10);
    const std::vector<Eigen::Vector3d> one_point{{0.3, 0.3, 0.5}};
    const std::vector<std::uint8_t> no_classes;
    EXPECT_THROW(grid.integrate({0.1, 0.1, 1.0}, one_point, no_classes), std::invalid_argument);
}

// ---- Max height layer ----

namespace {

rtvm::OccupancyGrid emptyRoom() { return {0.05, Eigen::Vector2d(-1.0, -1.0), 60, 40}; }
const Eigen::Vector3d kCam{0.0, 0.0, 1.0};

}  // namespace

// Two frames with points at 0.4 m and 0.75 m in the same cell: the cell's max is 0.75.
TEST(OccupancyGridHeight, KeepsTheHighestPoint) {
    rtvm::OccupancyGrid grid = emptyRoom();
    grid.integrate(kCam, {{1.51, 0.01, 0.40}});
    grid.integrate(kCam, {{1.52, 0.02, 0.75}});
    grid.integrate(kCam, {{1.53, 0.03, 0.60}});   // lower again: no change

    const auto h = grid.maxHeight(*grid.worldToCell(1.51, 0.01));
    ASSERT_TRUE(h.has_value());
    EXPECT_FLOAT_EQ(*h, 0.75f);
}

// No obstacle point landed: no value. That includes cells rays only passed through and cells
// that only saw the floor.
TEST(OccupancyGridHeight, NoValueWithoutObstaclePoints) {
    rtvm::OccupancyGrid grid = emptyRoom();
    grid.integrate(kCam, {{1.51, 0.01, 0.5}, {0.51, 0.51, 0.01}});   // obstacle + floor point

    EXPECT_FALSE(grid.maxHeight(*grid.worldToCell(0.76, 0.0)).has_value());    // on the ray
    EXPECT_FALSE(grid.maxHeight(*grid.worldToCell(0.51, 0.51)).has_value());   // floor point
    EXPECT_FALSE(grid.maxHeight(*grid.worldToCell(-0.9, -0.9)).has_value());   // never seen
    EXPECT_TRUE(grid.maxHeight(*grid.worldToCell(1.51, 0.01)).has_value());
}

// Person points don't change the height layer.
TEST(OccupancyGridHeight, PersonPointsDontCount) {
    rtvm::OccupancyGrid grid = emptyRoom();
    grid.integrate(kCam, {{1.51, 0.01, 0.75}}, std::vector<std::uint8_t>{rtvm::voc::kChair});
    grid.integrate(kCam, {{1.51, 0.01, 1.70}, {0.51, 0.51, 1.2}},
                   std::vector<std::uint8_t>{rtvm::voc::kPerson, rtvm::voc::kPerson});

    EXPECT_FLOAT_EQ(*grid.maxHeight(*grid.worldToCell(1.51, 0.01)), 0.75f);
    EXPECT_FALSE(grid.maxHeight(*grid.worldToCell(0.51, 0.51)).has_value());
}

// The height band reaches above h_max (true wall height), but those points still don't touch
// occupancy; points above height_max are ignored entirely.
TEST(OccupancyGridHeight, OwnBandAboveObstacleBand) {
    rtvm::OccupancyGrid grid = emptyRoom();
    grid.integrate(kCam, {{1.51, 0.01, 2.40}, {0.51, 0.51, 3.20}});   // h_max 1.8, height_max 3

    const rtvm::Cell wall_top = *grid.worldToCell(1.51, 0.01);
    EXPECT_FLOAT_EQ(*grid.maxHeight(wall_top), 2.40f);
    EXPECT_FLOAT_EQ(grid.logOdds(wall_top), 0.0f);                    // occupancy untouched
    EXPECT_FLOAT_EQ(grid.logOdds(*grid.worldToCell(0.76, 0.0)), 0.0f);   // no ray either
    EXPECT_FALSE(grid.maxHeight(*grid.worldToCell(0.51, 0.51)).has_value());   // above 3 m

    rtvm::GridParams robot_view;   // height_max = h_max: the layer ends where obstacles end
    robot_view.height_max = robot_view.h_max;
    rtvm::OccupancyGrid capped = emptyRoom();
    capped.integrate(kCam, {{1.51, 0.01, 2.40}}, robot_view);
    EXPECT_FALSE(capped.maxHeight(*capped.worldToCell(1.51, 0.01)).has_value());
}

// Images: the colored one is gray where nothing is known and white where free; the raw one
// holds millimeters, 0 = none, +y up.
TEST(OccupancyGridHeight, Images) {
    rtvm::OccupancyGrid grid = emptyRoom();
    grid.integrate(kCam, {{1.51, 0.01, 0.75}});
    const rtvm::Cell hit = *grid.worldToCell(1.51, 0.01);
    const rtvm::Cell ray = *grid.worldToCell(0.76, 0.0);
    const int hit_row = grid.height() - 1 - hit.y;

    const cv::Mat mm = grid.toHeightMillimeters();
    ASSERT_EQ(mm.type(), CV_16UC1);
    EXPECT_EQ(mm.at<std::uint16_t>(hit_row, hit.x), 750);
    EXPECT_EQ(mm.at<std::uint16_t>(0, 0), 0);

    const cv::Mat color = grid.toHeightImage();
    ASSERT_EQ(color.type(), CV_8UC3);
    EXPECT_EQ(color.at<cv::Vec3b>(0, 0), cv::Vec3b(128, 128, 128));                // unknown
    EXPECT_EQ(color.at<cv::Vec3b>(grid.height() - 1 - ray.y, ray.x), cv::Vec3b(255, 255, 255));
    const cv::Vec3b c = color.at<cv::Vec3b>(hit_row, hit.x);
    EXPECT_NE(c, cv::Vec3b(128, 128, 128));
    EXPECT_NE(c, cv::Vec3b(255, 255, 255));

    // A cell with a height but unknown occupancy (only a point above h_max) stays gray.
    grid.integrate(kCam, {{-0.49, 0.51, 2.4}});
    const rtvm::Cell high = *grid.worldToCell(-0.49, 0.51);
    ASSERT_TRUE(grid.maxHeight(high).has_value());
    EXPECT_EQ(grid.toHeightImage().at<cv::Vec3b>(grid.height() - 1 - high.y, high.x),
              cv::Vec3b(128, 128, 128));
}

// ---- Comparing two maps on the same grid ----

namespace {

// A small room seen from (0, 0, 1): walls at x = 2.025 and y = +-1.025 (cell centers), a desk
// block at 0.75 m, and floor points. shift moves every point by that much in x.
std::vector<Eigen::Vector3d> roomPoints(double shift = 0.0) {
    std::vector<Eigen::Vector3d> pts;
    for (int i = 0; i <= 80; ++i) {
        const double t = -1.0 + 0.025 * i;
        for (double z : {0.3, 0.9, 1.5}) {
            pts.emplace_back(2.025 + shift, t, z);           // back wall
            pts.emplace_back(t + 1.0 + shift, 1.025, z);     // side walls
            pts.emplace_back(t + 1.0 + shift, -1.025, z);
        }
    }
    for (double x = 0.8; x <= 1.2; x += 0.025) {
        for (double y = -0.2; y <= 0.2; y += 0.025) pts.emplace_back(x + shift, y, 0.75);   // desk
    }
    for (double x = 0.2; x <= 1.9; x += 0.05) pts.emplace_back(x + shift, 0.6, 0.01);    // floor
    return pts;
}

rtvm::OccupancyGrid roomGrid(double shift) {
    rtvm::OccupancyGrid grid(0.05, Eigen::Vector2d(-0.5, -1.5), 60, 60);
    for (int frame = 0; frame < 5; ++frame) grid.integrate(kCam, roomPoints(shift));
    return grid;
}

}  // namespace

// A map compared with itself: everything matches, and the difference image has no red or blue.
TEST(CompareGrids, IdenticalMapsMatchExactly) {
    const rtvm::OccupancyGrid grid = roomGrid(0.0);
    const rtvm::GridComparison r = rtvm::compareGrids(grid, grid);

    EXPECT_GT(r.occupied_both, 50);
    EXPECT_DOUBLE_EQ(r.occupied_iou, 1.0);
    EXPECT_DOUBLE_EQ(r.free_iou, 1.0);
    EXPECT_DOUBLE_EQ(r.precision, 1.0);
    EXPECT_DOUBLE_EQ(r.recall, 1.0);
    EXPECT_DOUBLE_EQ(r.tolerant_iou, 1.0);
    EXPECT_DOUBLE_EQ(r.median_height_diff, 0.0);

    const cv::Mat diff = rtvm::comparisonImage(grid, grid);
    for (int y = 0; y < diff.rows; ++y) {
        for (int x = 0; x < diff.cols; ++x) {
            const cv::Vec3b c = diff.at<cv::Vec3b>(y, x);
            ASSERT_TRUE(c == cv::Vec3b(0, 0, 0) || c == cv::Vec3b(255, 255, 255) ||
                        c == cv::Vec3b(128, 128, 128));
        }
    }
}

// Every point shifted by one cell: exact matching misses the thin walls, but within one cell
// nearly everything matches.
TEST(CompareGrids, OneCellShiftLowStrictHighTolerant) {
    const rtvm::OccupancyGrid reference = roomGrid(0.0);
    const rtvm::OccupancyGrid shifted = roomGrid(0.05);
    const rtvm::GridComparison r = rtvm::compareGrids(reference, shifted, 1);

    EXPECT_LT(r.occupied_iou, 0.6);
    EXPECT_GT(r.precision, 0.95);
    EXPECT_GT(r.recall, 0.95);
    EXPECT_GT(r.tolerant_iou, 0.9);

    const rtvm::GridComparison exact = rtvm::compareGrids(reference, shifted, 0);
    EXPECT_NEAR(exact.tolerant_iou, exact.occupied_iou, 1e-12);   // tolerance 0 = strict IoU
}

// Labels and heights: one map calls the wall chair, the other table; heights differ by 0.1 m.
TEST(CompareGrids, LabelsAndHeights) {
    std::vector<Eigen::Vector3d> wall, lower;
    for (int i = 0; i <= 40; ++i) {
        wall.emplace_back(1.525, -0.5 + 0.025 * i, 0.8);
        lower.emplace_back(1.525, -0.5 + 0.025 * i, 0.7);
    }
    rtvm::OccupancyGrid a(0.05, Eigen::Vector2d(-1.0, -1.0), 60, 40), b = a, c = a;
    for (int frame = 0; frame < 5; ++frame) {
        a.integrate(kCam, wall, std::vector<std::uint8_t>(wall.size(), rtvm::voc::kChair));
        b.integrate(kCam, lower, std::vector<std::uint8_t>(lower.size(), rtvm::voc::kDiningTable));
        c.integrate(kCam, wall, std::vector<std::uint8_t>(wall.size(), rtvm::voc::kChair));
    }
    const rtvm::GridComparison ab = rtvm::compareGrids(a, b);
    EXPECT_GT(ab.labeled_both, 10);
    EXPECT_EQ(ab.labels_agree, 0);
    EXPECT_NEAR(ab.median_height_diff, 0.1, 1e-6);
    EXPECT_DOUBLE_EQ(rtvm::compareGrids(a, c).label_agreement, 1.0);
}

TEST(CompareGrids, DifferentGridsThrow) {
    const rtvm::OccupancyGrid a(0.05, Eigen::Vector2d::Zero(), 10, 10);
    const rtvm::OccupancyGrid b(0.05, Eigen::Vector2d(0.05, 0.0), 10, 10);
    const rtvm::OccupancyGrid c(0.05, Eigen::Vector2d::Zero(), 11, 10);
    EXPECT_THROW(rtvm::compareGrids(a, b), std::invalid_argument);
    EXPECT_THROW(rtvm::compareGrids(a, c), std::invalid_argument);
    EXPECT_THROW(rtvm::comparisonImage(a, b), std::invalid_argument);
}
