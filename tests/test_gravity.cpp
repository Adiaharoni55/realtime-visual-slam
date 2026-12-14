#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <Eigen/Geometry>

#include "rtvm/gravity.hpp"

namespace {

constexpr double kDegToRad = EIGEN_PI / 180.0;

double angleDeg(const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
    // atan2 rather than acos: acos cannot resolve angles below ~1e-6 deg (one rounding step in the dot).
    return std::atan2(a.cross(b).norm(), a.dot(b)) / kDegToRad;
}

// Writes text to a file in the test's temporary folder and returns its path.
std::string writeFile(const std::string& name, const std::string& text) {
    const std::filesystem::path path = std::filesystem::temp_directory_path() / name;
    std::ofstream(path) << text;
    return path.string();
}

// Samples every 5 ms (TUM's ~200 Hz) from t0 to t1, all reading a.
std::vector<rtvm::AccelSample> steady(double t0, double t1, const Eigen::Vector3d& a) {
    std::vector<rtvm::AccelSample> s;
    for (double t = t0; t <= t1 + 1e-9; t += 0.005) s.push_back({t, a});
    return s;
}

}  // namespace

// ---- reading ----

TEST(ReadTumAccelerometer, ParsesSamplesAndSkipsComments) {
    const std::string path = writeFile("rtvm_accel.txt",
                                       "# accelerometer data\n"
                                       "# timestamp ax ay az\n"
                                       "2.0 0.1 9.8 -0.2\n"
                                       "1.0 0.0 9.81 0.0\n");
    const auto samples = rtvm::readTumAccelerometer(path);
    ASSERT_EQ(samples.size(), 2u);
    EXPECT_DOUBLE_EQ(samples[0].timestamp, 1.0);   // sorted by time
    EXPECT_DOUBLE_EQ(samples[1].acceleration.y(), 9.8);
}

TEST(ReadTumAccelerometer, EmptyFileGivesNoSamples) {   // fr3's files have only comments
    const std::string path = writeFile("rtvm_accel_empty.txt", "# timestamp ax ay az\n");
    EXPECT_TRUE(rtvm::readTumAccelerometer(path).empty());
}

TEST(ReadTumAccelerometer, ThrowsOnBadLineOrMissingFile) {
    EXPECT_THROW(rtvm::readTumAccelerometer(writeFile("rtvm_accel_bad.txt", "1.0 0.1 x\n")),
                 std::runtime_error);
    EXPECT_THROW(rtvm::readTumAccelerometer("/nonexistent/accelerometer.txt"), std::runtime_error);
}

// ---- AccelerometerGravity ----

// The reading is rotated into camera axes with R_cam_acc.
TEST(AccelerometerGravity, RotatesIntoCameraAxes) {
    const Eigen::Matrix3d R =
        Eigen::AngleAxisd(EIGEN_PI, Eigen::Vector3d::UnitZ()).toRotationMatrix();   // flips x, y
    const rtvm::AccelerometerGravity gravity(steady(0.0, 1.0, {0.0, 9.81, 0.0}), R);
    const auto up = gravity.upInCamera(0.5);
    ASSERT_TRUE(up.has_value());
    EXPECT_LT(angleDeg(*up, {0.0, -1.0, 0.0}), 1e-6);   // camera y points down: up is -y
    EXPECT_NEAR(up->norm(), 1.0, 1e-12);
}

// Samples whose length is far from 9.81 (the hand accelerating) are dropped, not averaged in.
TEST(AccelerometerGravity, DropsMotionSamples) {
    std::vector<rtvm::AccelSample> samples = steady(0.0, 1.0, {0.0, 9.81, 0.0});
    for (double t = 0.4; t < 0.6; t += 0.005) samples.push_back({t, {6.0, 9.81, 0.0}});   // |a| 11.5
    const rtvm::AccelerometerGravity gravity(samples, Eigen::Matrix3d::Identity());
    EXPECT_EQ(gravity.keptSamples(), 201);
    EXPECT_LT(angleDeg(*gravity.upInCamera(0.5), {0.0, 1.0, 0.0}), 1e-6);
}

// Averages only within the window around the asked time.
TEST(AccelerometerGravity, AveragesWithinTheWindow) {
    const Eigen::Vector3d tilted =
        9.81 * (Eigen::AngleAxisd(10.0 * kDegToRad, Eigen::Vector3d::UnitX()) *
                Eigen::Vector3d::UnitY());
    std::vector<rtvm::AccelSample> samples = steady(0.0, 1.0, {0.0, 9.81, 0.0});
    const auto later = steady(2.0, 3.0, tilted);
    samples.insert(samples.end(), later.begin(), later.end());
    const rtvm::AccelerometerGravity gravity(samples, Eigen::Matrix3d::Identity());
    EXPECT_LT(angleDeg(*gravity.upInCamera(0.5), Eigen::Vector3d::UnitY()), 1e-6);
    EXPECT_NEAR(angleDeg(*gravity.upInCamera(2.5), Eigen::Vector3d::UnitY()), 10.0, 1e-6);
    // Half old, half new samples: about half way.
    rtvm::AccelGravityParams params;
    params.window_s = 2.0;
    const rtvm::AccelerometerGravity wide(samples, Eigen::Matrix3d::Identity(), params);
    EXPECT_NEAR(angleDeg(*wide.upInCamera(1.5), Eigen::Vector3d::UnitY()), 5.0, 0.2);
}

// No data near the time (a gap, before the start, after the end): no answer.
TEST(AccelerometerGravity, NothingWithoutDataNearby) {
    const rtvm::AccelerometerGravity gravity(steady(0.0, 1.0, {0.0, 9.81, 0.0}),
                                             Eigen::Matrix3d::Identity());
    EXPECT_FALSE(gravity.upInCamera(-1.0).has_value());
    EXPECT_FALSE(gravity.upInCamera(5.0).has_value());
    EXPECT_TRUE(gravity.upInCamera(1.2).has_value());    // samples 0.95-1.0 are within 0.25 s
    EXPECT_FALSE(gravity.upInCamera(1.3).has_value());   // none within 0.25 s
}

// ---- loadAccelerometerRotation ----

TEST(LoadAccelerometerRotation, ReadsOptionalField) {
    const std::string with = writeFile("rtvm_cam_acc.yaml",
                                       "fx: 500\nR_cam_acc: [-1, 0, 0,  0, -1, 0,  0, 0, 1]\n");
    const auto R = rtvm::loadAccelerometerRotation(with);
    ASSERT_TRUE(R.has_value());
    EXPECT_DOUBLE_EQ((*R)(0, 0), -1.0);
    EXPECT_DOUBLE_EQ((*R)(2, 2), 1.0);
    EXPECT_FALSE(rtvm::loadAccelerometerRotation(writeFile("rtvm_cam_no_acc.yaml", "fx: 500\n"))
                     .has_value());
}

TEST(LoadAccelerometerRotation, RejectsWrongSizeOrNotRotation) {
    EXPECT_THROW(rtvm::loadAccelerometerRotation(
                     writeFile("rtvm_cam_acc8.yaml", "R_cam_acc: [1, 0, 0, 0, 1, 0, 0, 0]\n")),
                 std::invalid_argument);
    EXPECT_THROW(rtvm::loadAccelerometerRotation(
                     writeFile("rtvm_cam_acc2.yaml", "R_cam_acc: [2, 0, 0, 0, 1, 0, 0, 0, 1]\n")),
                 std::invalid_argument);
}

// ---- combineWorldUp ----

// Cameras in many orientations, all seeing the same gravity: turned into the world with each
// camera's rotation, every frame gives the same world up.
TEST(CombineWorldUp, RecoversUpFromRotatedCameras) {
    const Eigen::Vector3d world_up =
        (Eigen::AngleAxisd(2.0 * kDegToRad, Eigen::Vector3d::UnitY()) * Eigen::Vector3d::UnitZ());
    std::vector<Eigen::Vector3d> ups;
    for (int i = 0; i < 30; ++i) {
        const Eigen::Matrix3d R_wc =
            (Eigen::AngleAxisd(i * 0.2, Eigen::Vector3d::UnitZ()) *
             Eigen::AngleAxisd(0.3 * std::sin(i), Eigen::Vector3d::UnitX()))
                .toRotationMatrix();
        const rtvm::ConstantGravity gravity(R_wc.transpose() * world_up);   // up in the camera
        ups.push_back(R_wc * *gravity.upInCamera(0.0));
    }
    const auto result = rtvm::combineWorldUp(ups);
    ASSERT_TRUE(result.has_value());
    EXPECT_LT(angleDeg(result->up, world_up), 1e-6);
    EXPECT_EQ(result->used, 30);
    EXPECT_LT(result->spread_deg, 1e-4);
}

// A few frames far off (a hard shake) are left out of the second mean.
TEST(CombineWorldUp, DropsOutliers) {
    std::vector<Eigen::Vector3d> ups(20, Eigen::Vector3d::UnitZ());
    ups[3] = Eigen::AngleAxisd(30.0 * kDegToRad, Eigen::Vector3d::UnitX()) * Eigen::Vector3d::UnitZ();
    ups[7] = Eigen::AngleAxisd(-25.0 * kDegToRad, Eigen::Vector3d::UnitY()) * Eigen::Vector3d::UnitZ();
    const auto result = rtvm::combineWorldUp(ups, 5.0);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->used, 18);
    EXPECT_EQ(result->total, 20);
    EXPECT_LT(angleDeg(result->up, Eigen::Vector3d::UnitZ()), 1e-9);
}

TEST(CombineWorldUp, NothingWithoutVectors) {
    EXPECT_FALSE(rtvm::combineWorldUp({}).has_value());
}

// ---- levelRotation ----

// A map tilted by 2 degrees: the rotation from its measured up to z recovers the level map.
TEST(LevelRotation, RecoversATiltedMap) {
    const Eigen::Matrix3d tilt =
        Eigen::AngleAxisd(2.0 * kDegToRad, Eigen::Vector3d(1, 1, 0).normalized()).toRotationMatrix();
    const std::vector<Eigen::Vector3d> level{{0, 0, 0}, {3, 0, 0}, {0, 4, 0}, {2, 2, 0.75}};
    const Eigen::Matrix3d R = rtvm::levelRotation(tilt * Eigen::Vector3d::UnitZ());
    for (const Eigen::Vector3d& p : level) {
        const Eigen::Vector3d back = R * (tilt * p);
        EXPECT_NEAR(back.z(), p.z(), 1e-9);   // heights come back exactly
        EXPECT_NEAR((back - p).norm(), 0.0, 1e-9);   // tilt about a horizontal axis: no yaw
    }
    EXPECT_NEAR(R.determinant(), 1.0, 1e-12);
}

TEST(LevelRotation, TurnsOntoAnyTarget) {
    const Eigen::Vector3d from(0.1, -0.2, 3.0), to(0.0, 0.05, 1.0);
    EXPECT_LT(angleDeg(rtvm::levelRotation(from, to) * from, to), 1e-9);
}
