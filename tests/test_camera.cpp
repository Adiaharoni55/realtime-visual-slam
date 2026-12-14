#include <gtest/gtest.h>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include "rtvm/camera.hpp"

// A point 2 m ahead, a bit right and down, lands at pixel (370, 265).
TEST(PinholeCameraTest, ProjectsKnownPoint) {
    rtvm::PinholeCamera cam(500.0, 500.0, 320.0, 240.0);
    Eigen::Vector2d pixel = cam.project(Eigen::Vector3d(0.2, 0.1, 2.0));
    EXPECT_NEAR(pixel.x(), 370.0, 1e-9);
    EXPECT_NEAR(pixel.y(), 265.0, 1e-9);
}

// A point straight ahead of the camera lands on the principal point (cx, cy).
TEST(PinholeCameraTest, PointOnAxisProjectsToPrincipalPoint) {
    rtvm::PinholeCamera cam(500.0, 500.0, 320.0, 240.0);
    Eigen::Vector2d pixel = cam.project(Eigen::Vector3d(0.0, 0.0, 1.0));
    EXPECT_NEAR(pixel.x(), 320.0, 1e-9);
    EXPECT_NEAR(pixel.y(), 240.0, 1e-9);
}

// Projecting and then back-projecting with the same depth returns the original point.
TEST(PinholeCameraTest, BackprojectInvertsProject) {
    rtvm::PinholeCamera cam(500.0, 500.0, 320.0, 240.0);
    Eigen::Vector3d original(0.2, 0.1, 2.0);
    Eigen::Vector2d pixel = cam.project(original);
    Eigen::Vector3d back = cam.backproject(pixel, 2.0);
    EXPECT_NEAR(back.x(), original.x(), 1e-9);
    EXPECT_NEAR(back.y(), original.y(), 1e-9);
    EXPECT_NEAR(back.z(), original.z(), 1e-9);
}

// Invalid camera parameters or inputs throw instead of returning garbage.
TEST(PinholeCameraTest, RejectsInvalidInput) {
    EXPECT_THROW(rtvm::PinholeCamera(0.0, 500.0, 320.0, 240.0), std::invalid_argument);

    rtvm::PinholeCamera cam(500.0, 500.0, 320.0, 240.0);
    EXPECT_THROW(cam.project(Eigen::Vector3d(0.2, 0.1, -2.0)), std::invalid_argument);
    EXPECT_THROW(cam.backproject(Eigen::Vector2d(370.0, 265.0), -2.0), std::invalid_argument);
}

// Loading the TUM fr1 config gives exactly the values in the file.
TEST(PinholeCameraTest, LoadsFromYaml) {
    std::string path = std::string(RTVM_CONFIG_DIR) + "/tum_fr1.yaml";

    rtvm::PinholeCamera cam = rtvm::loadCameraFromYaml(path);

    EXPECT_NEAR(cam.fx, 517.3, 1e-9);
    EXPECT_NEAR(cam.fy, 516.5, 1e-9);
    EXPECT_NEAR(cam.cx, 318.6, 1e-9);
    EXPECT_NEAR(cam.cy, 255.3, 1e-9);
    EXPECT_NEAR(cam.distortion[0], 0.2624, 1e-9);
    EXPECT_NEAR(cam.distortion[4], 1.1633, 1e-9);
    EXPECT_DOUBLE_EQ(cam.depth_factor, 5000.0);   // not in the file: TUM's default
}

// depth_factor is read when the file has it, and must be positive.
TEST(PinholeCameraTest, LoadsDepthFactorFromYaml) {
    const std::filesystem::path dir = std::filesystem::temp_directory_path();
    const std::filesystem::path good = dir / "rtvm_test_depth_factor.yaml";
    const std::filesystem::path bad = dir / "rtvm_test_depth_factor_bad.yaml";
    std::ofstream(good) << "fx: 500\nfy: 500\ncx: 320\ncy: 240\ndepth_factor: 5155\n";
    std::ofstream(bad) << "fx: 500\nfy: 500\ncx: 320\ncy: 240\ndepth_factor: 0\n";

    EXPECT_DOUBLE_EQ(rtvm::loadCameraFromYaml(good.string()).depth_factor, 5155.0);
    EXPECT_THROW(rtvm::loadCameraFromYaml(bad.string()), std::invalid_argument);

    std::filesystem::remove(good);
    std::filesystem::remove(bad);
}

// Loading a file that doesn't exist throws instead of returning a broken camera.

TEST(PinholeCameraTest, LoadFromMissingFileThrows) {
    std::string path = std::string(RTVM_CONFIG_DIR) + "/no_such_file.yaml";
    EXPECT_ANY_THROW(rtvm::loadCameraFromYaml(path));
}

// Half-size image: intrinsics halved, and a 3D point lands at half its original pixel.
TEST(PinholeCameraTest, ScaledCameraHalvesPixels) {
    const rtvm::PinholeCamera cam(525.0, 520.0, 319.5, 239.5, {0.1, -0.2, 0.0, 0.0, 0.0});
    const rtvm::PinholeCamera half = cam.scaled(0.5);
    EXPECT_DOUBLE_EQ(half.fx, 262.5);
    EXPECT_DOUBLE_EQ(half.fy, 260.0);
    EXPECT_DOUBLE_EQ(half.cx, 159.75);
    EXPECT_DOUBLE_EQ(half.cy, 119.75);
    EXPECT_EQ(half.distortion, cam.distortion);
    EXPECT_DOUBLE_EQ(half.depth_factor, cam.depth_factor);

    const Eigen::Vector3d point(0.3, -0.2, 1.7);
    const Eigen::Vector2d full_pixel = cam.project(point);
    const Eigen::Vector2d half_pixel = half.project(point);
    EXPECT_NEAR(half_pixel.x(), 0.5 * full_pixel.x(), 1e-9);
    EXPECT_NEAR(half_pixel.y(), 0.5 * full_pixel.y(), 1e-9);

    EXPECT_THROW(cam.scaled(0.0), std::invalid_argument);
}
