#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include <gtest/gtest.h>
#include <Eigen/Geometry>

#include "rtvm/mapping.hpp"

namespace {

constexpr double kDegToRad = EIGEN_PI / 180.0;

// Angle in degrees between two unit vectors.
double angleDeg(const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
    return std::acos(std::clamp(a.dot(b), -1.0, 1.0)) / kDegToRad;
}

// Random point generator with a fixed seed, so every run sees the same cloud.
class Cloud {
public:
    // count points on the floor z = 0, x and y in [-2, 2], with +-noise in z.
    void addFloor(int count, double noise = 0.005) {
        for (int i = 0; i < count; ++i) points.emplace_back(u(-2, 2), u(-2, 2), u(-noise, noise));
    }
    // count points on the wall x = 2, y in [-2, 2], z in [0, 2.5], with +-noise in x.
    void addWall(int count, double noise = 0.005) {
        for (int i = 0; i < count; ++i) points.emplace_back(2.0 + u(-noise, noise), u(-2, 2), u(0, 2.5));
    }
    // count points anywhere in the room's box (clutter / outliers).
    void addClutter(int count) {
        for (int i = 0; i < count; ++i) points.emplace_back(u(-2, 2), u(-2, 2), u(0, 2.5));
    }

    std::vector<Eigen::Vector3d> points;

private:
    double u(double lo, double hi) { return std::uniform_real_distribution<double>(lo, hi)(rng_); }
    std::mt19937 rng_{1234};
};

const Eigen::Vector3d kUp = Eigen::Vector3d::UnitZ();

}  // namespace

// Noisy floor + 30% random points: finds z = 0 with the normal pointing up.
TEST(FitFloorPlane, FindsCleanFloor) {
    Cloud cloud;
    cloud.addFloor(700);
    cloud.addClutter(300);

    const auto plane = rtvm::fitFloorPlane(cloud.points, kUp);

    ASSERT_TRUE(plane.has_value());
    EXPECT_LT(angleDeg(plane->n, kUp), 1.0);
    EXPECT_NEAR(plane->d, 0.0, 0.01);
    EXPECT_NEAR(plane->n.norm(), 1.0, 1e-9);
}

// A wall with twice as many points as the floor would win plain RANSAC; the hint rejects it.
TEST(FitFloorPlane, FloorBeatsLargerWallThanksToHint) {
    Cloud cloud;
    cloud.addFloor(500);
    cloud.addWall(1000);

    const auto plane = rtvm::fitFloorPlane(cloud.points, kUp);

    ASSERT_TRUE(plane.has_value());
    EXPECT_LT(angleDeg(plane->n, kUp), 1.0);
    EXPECT_NEAR(plane->d, 0.0, 0.01);
}

// The hint is only a hint: 10 degrees off (and not unit length), the true floor is still found.
TEST(FitFloorPlane, ToleratesTiltedHint) {
    Cloud cloud;
    cloud.addFloor(700);
    cloud.addClutter(300);
    const Eigen::Vector3d tilted =
        3.0 * (Eigen::AngleAxisd(10.0 * kDegToRad, Eigen::Vector3d::UnitX()) * kUp);

    const auto plane = rtvm::fitFloorPlane(cloud.points, tilted);

    ASSERT_TRUE(plane.has_value());
    EXPECT_LT(angleDeg(plane->n, kUp), 1.0);
    EXPECT_NEAR(plane->d, 0.0, 0.01);
}

// Only a wall: no plane is close enough to the hint, so no floor.
TEST(FitFloorPlane, NoFloorReturnsNothing) {
    Cloud cloud;
    cloud.addWall(1000);

    EXPECT_FALSE(rtvm::fitFloorPlane(cloud.points, kUp).has_value());
}

// Fewer than 3 points can't define a plane.
TEST(FitFloorPlane, TooFewPointsReturnsNothing) {
    const std::vector<Eigen::Vector3d> two{{0, 0, 0}, {1, 0, 0}};
    EXPECT_FALSE(rtvm::fitFloorPlane(two, kUp).has_value());
}
