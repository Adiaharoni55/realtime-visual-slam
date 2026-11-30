#pragma once

#include <Eigen/Core>
#include <array>

namespace rtvm {

// Pinhole camera model: converts between 3D points (camera frame) and pixels.
struct PinholeCamera {
    double fx;  // focal length in pixels (x)
    double fy;  // focal length in pixels (y)
    double cx;  // principal point (x)
    double cy;  // principal point (y)
    std::array<double, 5> distortion{};   // k1, k2, p1, p2, k3 (all 0 = perfect lens)

    // constructor 
    // Throws std::invalid_argument if fx or fy is not positive.
    PinholeCamera(double fx_in, double fy_in, double cx_in, double cy_in,
                  std::array<double, 5> distortion_in = {});

    // 3D point (X, Y, Z) -> pixel (u, v). Z must be > 0.
    Eigen::Vector2d project(const Eigen::Vector3d& point) const;

    // Pixel (u, v) + depth Z -> 3D point (X, Y, Z).
    Eigen::Vector3d backproject(const Eigen::Vector2d& pixel, double depth) const;

    // The same camera for an image resized by `scale` (e.g. 0.5 for half size): fx, fy, cx, cy
    // multiplied by scale. Distortion is unchanged (it acts on normalized coordinates).
    // Throws std::invalid_argument if scale is not positive.
    PinholeCamera scaled(double scale) const;
};

// Read fx, fy, cx, cy from a YAML file. Throws if the file or a value is missing.
PinholeCamera loadCameraFromYaml(const std::string& path);

}  // namespace rtvm