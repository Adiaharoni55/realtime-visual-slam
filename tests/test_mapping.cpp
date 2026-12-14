#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

#include <gtest/gtest.h>
#include <Eigen/Geometry>

#include "rtvm/mapping.hpp"
#include "rtvm/random.hpp"

namespace {

constexpr double kDegToRad = EIGEN_PI / 180.0;

// Angle in degrees between two unit vectors.
double angleDeg(const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
    return std::acos(std::clamp(a.dot(b), -1.0, 1.0)) / kDegToRad;
}

// Random point generator with a fixed seed, so every run sees the same cloud, on every platform:
// - rtvm::uniformReal, not std::uniform_real_distribution, whose output differs between
//   libc++, libstdc++ and MSVC for the same seed;
// - coordinates drawn x, then y, then z: a call like f(u(), u(), u()) would leave the order to
//   the compiler, and GCC and Clang would then build different clouds from the same seed.
class Cloud {
public:
    explicit Cloud(std::uint32_t seed = 1234) : rng_(seed) {}

    // count points on the floor z = 0, x and y in [-2, 2], with +-noise in z.
    void addFloor(int count, double noise = 0.005) { addBox(count, -2, 2, -2, 2, -noise, noise); }
    // count points on the wall x = 2, y in [-2, 2], z in [0, 2.5], with +-noise in x.
    void addWall(int count, double noise = 0.005) {
        addBox(count, 2.0 - noise, 2.0 + noise, -2, 2, 0, 2.5);
    }
    // count points on a horizontal rectangle [x0, x1] x [y0, y1] at height z (desk top, step, ...).
    void addPatch(int count, double z, double x0, double x1, double y0, double y1,
                  double noise = 0.005) {
        addBox(count, x0, x1, y0, y1, z - noise, z + noise);
    }
    // count points anywhere in the room's box (clutter / outliers).
    void addClutter(int count) { addBox(count, -2, 2, -2, 2, 0, 2.5); }

    std::vector<Eigen::Vector3d> points;

private:
    // count points uniformly in the box [x0, x1] x [y0, y1] x [z0, z1].
    void addBox(int count, double x0, double x1, double y0, double y1, double z0, double z1) {
        for (int i = 0; i < count; ++i) {
            const double x = u(x0, x1);
            const double y = u(y0, y1);
            const double z = u(z0, z1);
            points.emplace_back(x, y, z);
        }
    }
    double u(double lo, double hi) { return rtvm::uniformReal(rng_, lo, hi); }
    std::mt19937 rng_;
};

const Eigen::Vector3d kUp = Eigen::Vector3d::UnitZ();

}  // namespace

// Noisy floor + 30% random points: finds z = 0 with the normal pointing up.
TEST(FitFloorPlane, FindsCleanFloor) {
    Cloud cloud;
    cloud.addFloor(700);
    cloud.addClutter(300);

    const auto fit = rtvm::fitFloorPlane(cloud.points, kUp);

    ASSERT_TRUE(fit.has_value());
    const rtvm::Plane& plane = fit->plane;
    EXPECT_LT(angleDeg(plane.n, kUp), 1.0);
    EXPECT_NEAR(plane.d, 0.0, 0.01);
    EXPECT_NEAR(plane.n.norm(), 1.0, 1e-9);
    EXPECT_GE(fit->inliers, 650);   // nearly all 700 floor points (clutter adds a few)
}

// A desk top with twice the floor's points (smaller, denser) wins plain RANSAC; the lowest
// well-supported plane is still the floor.
TEST(FitFloorPlane, FloorBeatsDenserDeskAbove) {
    Cloud cloud;
    cloud.addFloor(500);
    cloud.addPatch(1000, 0.75, -0.5, 0.5, -0.3, 0.3);   // 1 m x 0.6 m desk

    const auto fit = rtvm::fitFloorPlane(cloud.points, kUp);

    ASSERT_TRUE(fit.has_value());
    EXPECT_LT(angleDeg(fit->plane.n, kUp), 1.0);
    EXPECT_NEAR(fit->plane.d, 0.0, 0.01);
}

// A noisy floor (+-4 cm, like Kinect depth at 3-4 m) under a dense desk, in a room with a big
// wall. Only about half the floor lies within inlier_distance, under 5% of all points; the
// whole floor slab (slab_half_thickness) counts as support, so it still qualifies.
// A hard scene: once the desk is gone the floor is ~11% of the points, and the wall's bottom
// tempts tilted planes. It runs over 5 cloud / RANSAC seed pairs so it checks a margin, not one
// lucky draw. (Measured over 200 pairs: 200 pass; 110 fail with a 2 cm
// slab, 81 with no slab refits, 52 with 500 iterations.)
TEST(FitFloorPlane, NoisyFloorCountsItsWholeSlab) {
    for (std::uint32_t s = 0; s < 5; ++s) {
        SCOPED_TRACE(::testing::Message() << "seed pair " << s);
        Cloud cloud(1000u + s);
        cloud.addFloor(1000, 0.04);
        cloud.addPatch(3000, 0.75, -0.5, 0.5, -0.3, 0.3);
        cloud.addWall(8000);
        rtvm::FloorParams params;
        params.seed = s;

        const auto fit = rtvm::fitFloorPlane(cloud.points, kUp, params);

        ASSERT_TRUE(fit.has_value());
        EXPECT_LT(angleDeg(fit->plane.n, kUp), 2.0);   // noisy floor: looser angle...
        EXPECT_NEAR(fit->plane.d, 0.0, 0.02);          // ...and height (noise sigma ~2.3 cm)
    }
}

// The 200-seed version of the test above, for measuring, not for CI (slow): prints how many of
// 200 cloud / RANSAC seed pairs pass with today's 20 degree limit (hint exact, and 15 degrees
// off like the cameras' average up on fr1/room), and with the 5 degree limit that gravity
// allows (hint 0, 1 or 2 degrees off: gravity's error).
// Run: rtvm_tests --gtest_also_run_disabled_tests --gtest_filter='*NoisyFloorSeedSweep'
TEST(FitFloorPlane, DISABLED_NoisyFloorSeedSweep) {
    struct Setting {
        double limit_deg, hint_error_deg;
    };
    for (const Setting setting :
         {Setting{20, 0}, Setting{20, 15}, Setting{5, 0}, Setting{5, 1}, Setting{5, 2}}) {
        const Eigen::Vector3d hint =
            Eigen::AngleAxisd(setting.hint_error_deg * kDegToRad, Eigen::Vector3d::UnitX()) * kUp;
        int pass = 0;
        for (std::uint32_t s = 0; s < 200; ++s) {
            Cloud cloud(1000u + s);
            cloud.addFloor(1000, 0.04);
            cloud.addPatch(3000, 0.75, -0.5, 0.5, -0.3, 0.3);
            cloud.addWall(8000);
            rtvm::FloorParams params;
            params.seed = s;
            params.max_angle_deg = setting.limit_deg;
            const auto fit = rtvm::fitFloorPlane(cloud.points, hint, params);
            if (fit && angleDeg(fit->plane.n, kUp) < 2.0 && std::abs(fit->plane.d) < 0.02) ++pass;
        }
        std::cout << "limit " << setting.limit_deg << " deg, hint " << setting.hint_error_deg
                  << " deg off: " << pass << " of 200 pass\n";
    }
}

// A small patch below the floor (noise, a step down) is lower, but too small to be the floor.
TEST(FitFloorPlane, IgnoresSmallPatchBelowFloor) {
    Cloud cloud;
    cloud.addFloor(3000);
    cloud.addClutter(900);
    cloud.addPatch(80, -0.3, 1.0, 1.3, 1.0, 1.3);   // ~2% of the points: above min_inliers,
                                                    // below min_fraction

    const auto fit = rtvm::fitFloorPlane(cloud.points, kUp);

    ASSERT_TRUE(fit.has_value());
    EXPECT_LT(angleDeg(fit->plane.n, kUp), 1.0);
    EXPECT_NEAR(fit->plane.d, 0.0, 0.01);
}

// A wall with twice as many points as the floor would win plain RANSAC; the hint rejects it.
TEST(FitFloorPlane, FloorBeatsLargerWallThanksToHint) {
    Cloud cloud;
    cloud.addFloor(500);
    cloud.addWall(1000);

    const auto fit = rtvm::fitFloorPlane(cloud.points, kUp);

    ASSERT_TRUE(fit.has_value());
    const rtvm::Plane& plane = fit->plane;
    EXPECT_LT(angleDeg(plane.n, kUp), 1.0);
    EXPECT_NEAR(plane.d, 0.0, 0.01);
}

// The hint is only a hint: 10 degrees off (and not unit length), the true floor is still found.
TEST(FitFloorPlane, ToleratesTiltedHint) {
    Cloud cloud;
    cloud.addFloor(700);
    cloud.addClutter(300);
    const Eigen::Vector3d tilted =
        3.0 * (Eigen::AngleAxisd(10.0 * kDegToRad, Eigen::Vector3d::UnitX()) * kUp);

    const auto fit = rtvm::fitFloorPlane(cloud.points, tilted);

    ASSERT_TRUE(fit.has_value());
    const rtvm::Plane& plane = fit->plane;
    EXPECT_LT(angleDeg(plane.n, kUp), 1.0);
    EXPECT_NEAR(plane.d, 0.0, 0.01);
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

// ---- floorFrame ----

namespace {

// A tilted plane 0.7 m from the origin, like a floor seen in a world frame that isn't level.
rtvm::Plane tiltedPlane() {
    const Eigen::Vector3d n = Eigen::Vector3d(0.1, -0.2, 1.0).normalized();
    return rtvm::Plane{n, -0.7};
}

// Two unit vectors that, with n, form an orthonormal basis (to build points on a plane).
void planeAxes(const Eigen::Vector3d& n, Eigen::Vector3d& t1, Eigen::Vector3d& t2) {
    t1 = n.unitOrthogonal();
    t2 = n.cross(t1);
}

}  // namespace

// Points on the plane have height 0 in the floor frame, wherever they are on it.
TEST(FloorFrame, PointsOnPlaneHaveZeroHeight) {
    const rtvm::Plane plane = tiltedPlane();
    const Eigen::Isometry3d T = rtvm::floorFrame(plane);
    Eigen::Vector3d t1, t2;
    planeAxes(plane.n, t1, t2);
    const Eigen::Vector3d on_plane = -plane.d * plane.n;

    for (double a : {-3.0, -0.5, 0.0, 1.2, 4.0}) {
        for (double b : {-2.0, 0.0, 0.7, 3.5}) {
            EXPECT_NEAR((T * (on_plane + a * t1 + b * t2)).z(), 0.0, 1e-12);
        }
    }
}

// Any point's floor z is its height above the plane.
TEST(FloorFrame, ZIsHeightAbovePlane) {
    const rtvm::Plane plane = tiltedPlane();
    const Eigen::Isometry3d T = rtvm::floorFrame(plane);

    for (const Eigen::Vector3d& p : {Eigen::Vector3d(0, 0, 0), Eigen::Vector3d(1, 2, 3),
                                     Eigen::Vector3d(-2, 0.5, -1), Eigen::Vector3d(5, -4, 0.7)}) {
        EXPECT_NEAR((T * p).z(), plane.height(p), 1e-12);
    }
}

// A rotation plus a translation: distances between points don't change.
TEST(FloorFrame, KeepsDistances) {
    const Eigen::Isometry3d T = rtvm::floorFrame(tiltedPlane());
    const Eigen::Matrix3d R = T.linear();
    EXPECT_TRUE((R * R.transpose()).isApprox(Eigen::Matrix3d::Identity(), 1e-12));
    EXPECT_NEAR(R.determinant(), 1.0, 1e-12);   // a rotation, not a mirror

    const Eigen::Vector3d a(1, 2, 3), b(-2, 0.5, 4);
    EXPECT_NEAR((T * a - T * b).norm(), (a - b).norm(), 1e-12);
}

// A level floor at height 0.06 (like TUM's): only a shift down, no rotation.
TEST(FloorFrame, LevelFloorIsAShift) {
    const Eigen::Isometry3d T = rtvm::floorFrame(rtvm::Plane{Eigen::Vector3d::UnitZ(), -0.06});
    EXPECT_TRUE(T.linear().isApprox(Eigen::Matrix3d::Identity(), 1e-12));
    EXPECT_TRUE((T * Eigen::Vector3d(1, 2, 0.06)).isApprox(Eigen::Vector3d(1, 2, 0), 1e-12));
}

// A plane whose normal is the world x-axis can't use x as its in-plane x; it must still work.
TEST(FloorFrame, NormalAlongWorldX) {
    const Eigen::Isometry3d T = rtvm::floorFrame(rtvm::Plane{Eigen::Vector3d::UnitX(), -1.0});
    const Eigen::Matrix3d R = T.linear();
    EXPECT_TRUE(R.allFinite());
    EXPECT_NEAR(R.determinant(), 1.0, 1e-12);
    EXPECT_NEAR((T * Eigen::Vector3d(1.0, 3.0, -2.0)).z(), 0.0, 1e-12);
}
