#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include <gtest/gtest.h>
#include <Eigen/Geometry>

#include "rtvm/random.hpp"
#include "rtvm/walls.hpp"

namespace {

constexpr double kDeg = EIGEN_PI / 180.0;

// Points every 5 cm (one per grid cell) from a to b, with +-noise across the line, then
// rotated by rot_deg about the origin. Portable random numbers, fixed seed.
void addWall(std::vector<Eigen::Vector2d>& pts, Eigen::Vector2d a, Eigen::Vector2d b,
             std::mt19937& rng, double noise = 0.02) {
    const Eigen::Vector2d d = (b - a).normalized();
    const Eigen::Vector2d n(-d.y(), d.x());
    const int count = static_cast<int>((b - a).norm() / 0.05);
    for (int i = 0; i <= count; ++i) {
        pts.push_back(a + 0.05 * i * d + rtvm::uniformReal(rng, -noise, noise) * n);
    }
}

void rotate(std::vector<Eigen::Vector2d>& pts, double deg) {
    const Eigen::Rotation2Dd r(deg * kDeg);
    for (auto& p : pts) p = r * p;
}

// Angle between two line angles (degrees), in [0, 90].
double lineAngle(double a, double b) {
    double d = std::fmod(std::abs(a - b), 180.0);
    return d > 90.0 ? 180.0 - d : d;
}

}  // namespace

// An L of two noisy walls (3 m and 2 m), rotated 20 degrees: two segments about 90 degrees
// apart as fitted, exactly 90 after snapping.
TEST(Walls, LShapeSnapsToRightAngle) {
    std::mt19937 rng(1);
    std::vector<Eigen::Vector2d> pts;
    addWall(pts, {0.0, 0.0}, {3.0, 0.0}, rng);
    addWall(pts, {0.0, 0.1}, {0.0, 2.0}, rng);
    rotate(pts, 20.0);

    const auto walls = rtvm::extractWalls(pts);
    ASSERT_EQ(walls.size(), 2u);
    EXPECT_NEAR(walls[0].length(), 3.0, 0.1);
    EXPECT_NEAR(walls[1].length(), 1.9, 0.1);
    EXPECT_NEAR(lineAngle(walls[0].raw_angle_deg, walls[1].raw_angle_deg), 90.0, 3.0);
    EXPECT_TRUE(walls[0].snapped && walls[1].snapped);
    EXPECT_NEAR(lineAngle(walls[0].angle_deg, walls[1].angle_deg), 90.0, 1e-9);
    EXPECT_NEAR(lineAngle(walls[0].angle_deg, 20.0), 0.0, 2.0);   // the room's direction
}

// A 5 m wall with a 1 m gap (a door): two segments, about 2 m each.
TEST(Walls, GapSplitsWall) {
    std::mt19937 rng(2);
    std::vector<Eigen::Vector2d> pts;
    addWall(pts, {0.0, 0.0}, {2.0, 0.0}, rng);
    addWall(pts, {3.0, 0.0}, {5.0, 0.0}, rng);

    const auto walls = rtvm::extractWalls(pts);
    ASSERT_EQ(walls.size(), 2u);
    for (const auto& w : walls) EXPECT_NEAR(w.length(), 2.0, 0.1);
    // One on each side of the gap (2 to 3 m).
    const double mid0 = walls[0].middle().x(), mid1 = walls[1].middle().x();
    EXPECT_NEAR(std::min(mid0, mid1), 1.0, 0.1);
    EXPECT_NEAR(std::max(mid0, mid1), 4.0, 0.1);
}

// Points scattered over a 5 x 5 m area: no line has 30 points, so no wall.
TEST(Walls, ScatteredPointsGiveNoWall) {
    std::mt19937 rng(3);
    std::vector<Eigen::Vector2d> pts;
    for (int i = 0; i < 300; ++i) {
        const double x = rtvm::uniformReal(rng, 0.0, 5.0);
        const double y = rtvm::uniformReal(rng, 0.0, 5.0);
        pts.emplace_back(x, y);
    }
    EXPECT_TRUE(rtvm::extractWalls(pts).empty());
}

// A 4 x 3 m room rotated 30 degrees: four walls, room size 4 and 3 (in some order).
TEST(Walls, RoomSize) {
    std::mt19937 rng(4);
    std::vector<Eigen::Vector2d> pts;
    addWall(pts, {0.0, 0.0}, {4.0, 0.0}, rng);
    addWall(pts, {0.0, 3.0}, {4.0, 3.0}, rng);
    addWall(pts, {0.0, 0.2}, {0.0, 2.8}, rng);
    addWall(pts, {4.0, 0.2}, {4.0, 2.8}, rng);
    rotate(pts, 30.0);

    const auto walls = rtvm::extractWalls(pts);
    ASSERT_EQ(walls.size(), 4u);
    const rtvm::RoomSize size = rtvm::roomSize(walls);
    ASSERT_TRUE(size.along_main && size.across);
    const double big = std::max(*size.along_main, *size.across);
    const double small = std::min(*size.along_main, *size.across);
    EXPECT_NEAR(big, 4.0, 0.03);     // the short walls are 4 m apart
    EXPECT_NEAR(small, 3.0, 0.03);   // the long walls are 3 m apart
}

// The same room, shifted 4 cm and rotated 1 degree: every wall matches, within ~1 degree and
// a few cm.
TEST(Walls, MatchShiftedRoom) {
    std::mt19937 rng(5);
    std::vector<Eigen::Vector2d> pts;
    addWall(pts, {0.0, 0.0}, {4.0, 0.0}, rng, 0.0);
    addWall(pts, {0.0, 3.0}, {4.0, 3.0}, rng, 0.0);
    addWall(pts, {0.0, 0.2}, {0.0, 2.8}, rng, 0.0);
    addWall(pts, {4.0, 0.2}, {4.0, 2.8}, rng, 0.0);
    std::vector<Eigen::Vector2d> moved = pts;
    rotate(moved, 1.0);
    for (auto& p : moved) p += Eigen::Vector2d(0.04, 0.0);

    const auto ref = rtvm::extractWalls(pts);
    const auto oth = rtvm::extractWalls(moved);
    const auto matches = rtvm::matchWalls(ref, oth);
    ASSERT_EQ(matches.size(), oth.size());
    for (const auto& m : matches) {
        ASSERT_GE(m.reference, 0);
        EXPECT_NEAR(m.angle_diff_deg, 1.0, 0.2);
        EXPECT_LT(m.offset, 0.1);
    }
}

// A 20 cm thick wall (5 rows of points): removing a +-15 cm band around the first line takes
// all of it, so it's one wall, not several parallel ones.
TEST(Walls, ThickWallGivesOneSegment) {
    std::mt19937 rng(6);
    std::vector<Eigen::Vector2d> pts;
    for (int row = 0; row < 5; ++row) {
        addWall(pts, {0.0, 0.05 * row}, {3.0, 0.05 * row}, rng, 0.005);
    }
    EXPECT_EQ(rtvm::extractWalls(pts).size(), 1u);

    rtvm::WallParams thin;
    thin.remove_distance = thin.inlier_distance;   // the old behavior: parallel copies
    EXPECT_GT(rtvm::extractWalls(pts, thin).size(), 1u);
}

// Only the face the room sees: a 3-cell thick wall in front of the camera gives candidates in
// its front column only; the cells behind it have no free neighbor.
TEST(Walls, CandidatesAreTheFaceOnly) {
    rtvm::OccupancyGrid grid(0.05, Eigen::Vector2d(-0.5, -1.5), 60, 60);
    std::vector<Eigen::Vector3d> pts;
    for (int i = 0; i <= 40; ++i) {
        for (double x : {2.025, 2.075, 2.125}) pts.emplace_back(x, -0.5 + 0.025 * i, 2.0);
    }
    for (int frame = 0; frame < 5; ++frame) grid.integrate({0.0, 0.0, 1.0}, pts);
    // Points at 2 m only set the height (above h_max = 1.8); the same wall at 1.6 m makes the
    // cells occupied.
    for (auto& p : pts) p.z() = 1.6;
    for (int frame = 0; frame < 5; ++frame) grid.integrate({0.0, 0.0, 1.0}, pts);

    const auto all = rtvm::wallCandidates(grid, 1.5, false);
    const auto face = rtvm::wallCandidates(grid, 1.5, true);
    EXPECT_GT(all.size(), face.size());
    ASSERT_FALSE(face.empty());
    for (const auto& c : face) EXPECT_NEAR(c.x(), 2.025, 1e-9);
}

// splitManhattan keeps the walls at the room's angles and sets the rest aside.
TEST(Walls, SplitManhattan) {
    std::mt19937 rng(7);
    std::vector<Eigen::Vector2d> pts;
    addWall(pts, {0.0, 0.0}, {4.0, 0.0}, rng);
    addWall(pts, {0.0, 0.2}, {0.0, 3.0}, rng);
    addWall(pts, {1.0, 1.0}, {2.5, 2.5}, rng);   // 45 degrees: a shelf at an angle
    const auto split = rtvm::splitManhattan(rtvm::extractWalls(pts));
    EXPECT_EQ(split.walls.size(), 2u);
    ASSERT_EQ(split.other.size(), 1u);
    EXPECT_FALSE(split.other[0].snapped);
}

// Matching both ways: a map that misses one of the four walls has all its walls matched
// (precision 3/3) but only 3 of the 4 reference walls (recall).
TEST(Walls, MatchBothWays) {
    std::mt19937 rng(8);
    std::vector<Eigen::Vector2d> room, missing_one;
    addWall(room, {0.0, 0.0}, {4.0, 0.0}, rng, 0.0);
    addWall(room, {0.0, 3.0}, {4.0, 3.0}, rng, 0.0);
    addWall(room, {0.0, 0.2}, {0.0, 2.8}, rng, 0.0);
    addWall(room, {4.0, 0.2}, {4.0, 2.8}, rng, 0.0);
    addWall(missing_one, {0.0, 0.0}, {4.0, 0.0}, rng, 0.0);
    addWall(missing_one, {0.0, 3.0}, {4.0, 3.0}, rng, 0.0);
    addWall(missing_one, {0.0, 0.2}, {0.0, 2.8}, rng, 0.0);

    const auto ref = rtvm::extractWalls(room);
    const auto oth = rtvm::extractWalls(missing_one);
    ASSERT_EQ(ref.size(), 4u);
    ASSERT_EQ(oth.size(), 3u);
    auto matched = [](const std::vector<rtvm::WallMatch>& ms) {
        return std::count_if(ms.begin(), ms.end(), [](const auto& m) { return m.reference >= 0; });
    };
    EXPECT_EQ(matched(rtvm::matchWalls(ref, oth)), 3);   // precision 3 / 3
    EXPECT_EQ(matched(rtvm::matchWalls(oth, ref)), 3);   // recall 3 / 4
}
