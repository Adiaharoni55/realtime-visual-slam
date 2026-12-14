#include "rtvm/gravity.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include <yaml-cpp/yaml.h>

namespace rtvm {

ConstantGravity::ConstantGravity(const Eigen::Vector3d& up_in_camera)
    : up_(up_in_camera.normalized()) {}

std::optional<Eigen::Vector3d> ConstantGravity::upInCamera(double /*timestamp*/) const {
    return up_;
}

std::vector<AccelSample> readTumAccelerometer(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("readTumAccelerometer: cannot open " + path);
    std::vector<AccelSample> samples;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream fields(line);
        AccelSample s;
        if (!(fields >> s.timestamp >> s.acceleration.x() >> s.acceleration.y() >>
              s.acceleration.z())) {
            throw std::runtime_error("readTumAccelerometer: bad line in " + path + ": " + line);
        }
        samples.push_back(s);
    }
    std::sort(samples.begin(), samples.end(),
              [](const AccelSample& a, const AccelSample& b) { return a.timestamp < b.timestamp; });
    return samples;
}

AccelerometerGravity::AccelerometerGravity(std::vector<AccelSample> samples,
                                           const Eigen::Matrix3d& R_cam_acc,
                                           const AccelGravityParams& params)
    : R_cam_acc_(R_cam_acc), params_(params) {
    std::sort(samples.begin(), samples.end(),
              [](const AccelSample& a, const AccelSample& b) { return a.timestamp < b.timestamp; });
    for (const AccelSample& s : samples) {
        const double length = s.acceleration.norm();
        if (std::abs(length - params_.gravity) > params_.max_deviation) continue;   // motion
        times_.push_back(s.timestamp);
        directions_.push_back(s.acceleration / length);
    }
}

std::optional<Eigen::Vector3d> AccelerometerGravity::upInCamera(double timestamp) const {
    const double half = 0.5 * params_.window_s;
    const auto first = std::lower_bound(times_.begin(), times_.end(), timestamp - half);
    const auto last = std::upper_bound(times_.begin(), times_.end(), timestamp + half);
    if (last - first < params_.min_samples) return std::nullopt;
    Eigen::Vector3d sum = Eigen::Vector3d::Zero();
    for (auto it = first; it != last; ++it) sum += directions_[it - times_.begin()];
    if (sum.norm() < 1e-9) return std::nullopt;
    return (R_cam_acc_ * sum).normalized();
}

std::optional<Eigen::Matrix3d> loadAccelerometerRotation(const std::string& yaml_path) {
    const YAML::Node config = YAML::LoadFile(yaml_path);
    if (!config["R_cam_acc"]) return std::nullopt;
    const auto values = config["R_cam_acc"].as<std::vector<double>>();
    if (values.size() != 9) {
        throw std::invalid_argument("loadAccelerometerRotation: R_cam_acc needs 9 values");
    }
    Eigen::Matrix3d R;
    for (int i = 0; i < 9; ++i) R(i / 3, i % 3) = values[static_cast<std::size_t>(i)];
    if (!(R * R.transpose()).isApprox(Eigen::Matrix3d::Identity(), 1e-3) ||
        std::abs(R.determinant() - 1.0) > 1e-3) {
        throw std::invalid_argument("loadAccelerometerRotation: R_cam_acc is not a rotation");
    }
    return R;
}

namespace {

double angleDeg(const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
    return std::acos(std::clamp(a.dot(b), -1.0, 1.0)) * 180.0 / EIGEN_PI;
}

}  // namespace

std::optional<WorldUp> combineWorldUp(const std::vector<Eigen::Vector3d>& world_ups,
                                      double outlier_deg) {
    Eigen::Vector3d sum = Eigen::Vector3d::Zero();
    for (const Eigen::Vector3d& v : world_ups) sum += v.normalized();
    if (sum.norm() < 1e-9) return std::nullopt;
    const Eigen::Vector3d first = sum.normalized();

    Eigen::Vector3d kept = Eigen::Vector3d::Zero();
    std::vector<Eigen::Vector3d> used;
    for (const Eigen::Vector3d& v : world_ups) {
        const Eigen::Vector3d u = v.normalized();
        if (angleDeg(u, first) > outlier_deg) continue;
        kept += u;
        used.push_back(u);
    }
    WorldUp result;
    result.total = static_cast<int>(world_ups.size());
    result.used = static_cast<int>(used.size());
    result.up = used.empty() ? first : kept.normalized();
    std::vector<double> angles;
    angles.reserve(used.size());
    for (const Eigen::Vector3d& u : used) angles.push_back(angleDeg(u, result.up));
    if (!angles.empty()) {
        const auto mid = angles.begin() + static_cast<std::ptrdiff_t>(angles.size() / 2);
        std::nth_element(angles.begin(), mid, angles.end());
        result.spread_deg = *mid;
    }
    return result;
}

Eigen::Matrix3d levelRotation(const Eigen::Vector3d& measured_up,
                              const Eigen::Vector3d& target_up) {
    return Eigen::Quaterniond::FromTwoVectors(measured_up, target_up).toRotationMatrix();
}

}  // namespace rtvm
