#pragma once

#include <optional>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace rtvm {

// Which way is "up" (opposite gravity)? Gravity fixes roll and pitch, never yaw.

// One question: "which way is up in the camera at time t?" The floor fit and the map levelling
// ask only this, so they don't know which sensor answered (TUM's Kinect accelerometer here,
// a phone's gravity vector later).
class GravitySource {
public:
    virtual ~GravitySource() = default;
    // A unit vector in camera axes (x right, y down, z forward), or nothing if there is no
    // data near that time.
    virtual std::optional<Eigen::Vector3d> upInCamera(double timestamp) const = 0;
};

// The same up at every time (tests).
class ConstantGravity : public GravitySource {
public:
    explicit ConstantGravity(const Eigen::Vector3d& up_in_camera);
    std::optional<Eigen::Vector3d> upInCamera(double timestamp) const override;

private:
    Eigen::Vector3d up_;
};

// One accelerometer reading: m/s^2, in the accelerometer's own axes. At rest it measures
// +9.81 pointing up (the reaction to gravity); hand motion adds to it.
struct AccelSample {
    double timestamp = 0.0;
    Eigen::Vector3d acceleration = Eigen::Vector3d::Zero();
};

// Reads TUM's accelerometer.txt ("timestamp ax ay az", '#' comments). Throws if it can't be
// opened or a line is malformed. An empty file gives no samples (fr3 has none).
std::vector<AccelSample> readTumAccelerometer(const std::string& path);

struct AccelGravityParams {
    double window_s = 0.5;           // average the samples within +-window_s / 2 of the time
    double gravity = 9.81;           // m/s^2
    double max_deviation = 1.0;      // drop samples whose length is farther than this from
                                     // gravity: the hand was accelerating
    int min_samples = 5;             // fewer kept samples in the window: no answer
};

// Up from an accelerometer: drops motion samples, averages the unit directions within the
// window around the asked time, and turns the result into camera axes with R_cam_acc
// (a fixed property of the hardware, calibrated once: scripts/calibrate_gravity.py).
class AccelerometerGravity : public GravitySource {
public:
    AccelerometerGravity(std::vector<AccelSample> samples, const Eigen::Matrix3d& R_cam_acc,
                         const AccelGravityParams& params = {});
    std::optional<Eigen::Vector3d> upInCamera(double timestamp) const override;

    int keptSamples() const { return static_cast<int>(times_.size()); }

private:
    std::vector<double> times_;              // kept samples only, sorted
    std::vector<Eigen::Vector3d> directions_;   // their unit directions, accelerometer axes
    Eigen::Matrix3d R_cam_acc_;
    AccelGravityParams params_;
};

// R_cam_acc from a camera YAML's optional "R_cam_acc" field (9 numbers, row by row); nothing
// if the field is missing. Throws if it isn't 9 numbers or not a rotation (to 1e-3).
std::optional<Eigen::Matrix3d> loadAccelerometerRotation(const std::string& yaml_path);

// Many per-frame "up" estimates in the world combined into one.
struct WorldUp {
    Eigen::Vector3d up = Eigen::Vector3d::UnitZ();   // unit
    double spread_deg = 0.0;   // median angle of the used vectors to up
    int used = 0;              // vectors within outlier_deg of the first mean
    int total = 0;
};

// The mean of the unit vectors, then again without those more than outlier_deg from it.
// Nothing if there are none (or they cancel out).
std::optional<WorldUp> combineWorldUp(const std::vector<Eigen::Vector3d>& world_ups,
                                      double outlier_deg = 5.0);

// The smallest rotation that turns measured_up into target_up (both need not be unit).
// Applied to a whole map it removes a constant tilt (not drift that changes over time).
Eigen::Matrix3d levelRotation(const Eigen::Vector3d& measured_up,
                              const Eigen::Vector3d& target_up = Eigen::Vector3d::UnitZ());

}  // namespace rtvm
