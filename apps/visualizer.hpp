#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <opencv2/core.hpp>

#include "rtvm/camera.hpp"
#include "rtvm/pose.hpp"
#include "rtvm/visual_odometry.hpp"

namespace rtvm {

// How much to log: full() for a live session, light() for recordings to publish.
// Measured recording sizes: fr2/desk 288 MB full, 48 MB light; fr3/walking_xyz 96 MB full,
// 22 MB light. All size-related constants live here.
struct VizSettings {
    int image_every = 1;              // log the image (and keypoints, mask) every N-th frame
    double image_scale = 1.0;         // resize images by this (0.5: 640x480 -> 320x240)
    int jpeg_quality = 85;
    int map_every_keyframes = 5;      // re-log the map every N-th keyframe
    double map_snap_min_move = 0.0;   // at a snap, re-log the map only if keyframes move this
                                      // far (meters); smaller corrections move only keyframes
    int animation_map_every = 1;      // during a snap animation, the map every N-th step
    int dense_step = 8;               // dense map: every N-th depth pixel of each keyframe
    bool sparse_map = false;          // also log SLAM's sparse map points (what it tracks with)

    static VizSettings full() { return {}; }
    static VizSettings light() {
        VizSettings s;
        s.image_every = 4;
        s.image_scale = 0.5;
        s.jpeg_quality = 70;
        s.map_every_keyframes = 20;
        s.map_snap_min_move = 0.05;
        s.animation_map_every = 2;
        s.dense_step = 16;
        return s;
    }
};

// Logs the SLAM state to the Rerun viewer, frame by frame. Rerun stays inside the .cpp, so
// only programs built with RTVM_WITH_RERUN need its headers.
//
// Entity tree (a transform on a parent moves everything below it):
//   world                  world frame, Z up
//   world/camera           camera-to-world pose, every frame
//   world/camera/image     pinhole + image: drawn as a frustum in the 3D view
//     .../keypoints        this frame's keypoints: inliers green, outliers red, unmatched gray
//     .../mask             the person mask (only with --mask), drawn over the image
//   world/trajectory/<k>   estimated camera path (blue), in segments, corrected at each loop
//   world/trajectory_before  the path before the last correction (faded blue)
//   world/keyframes        keyframe positions (points) and viewing directions (arrows)
//   world/map              sparse map points (optional), colored by the pixel that first saw them
//   world/dense/kf_<k>     keyframe k's pose: moves its dense patch when BA or a loop moves it
//     .../points           keyframe k's depth image as colored points, in its camera frame
//   world/loops            accepted loop closures: a yellow line between the two keyframes
//   world/ground_truth     true camera path (gray), logged once
//   plots/<name>           one value per frame, as a time series (e.g. plots/inliers)
//   events                 text log: keyframes, loops, tracking failures
class Visualizer {
public:
    // rrd_path empty: open the viewer (the `rerun` command must be on PATH).
    // Otherwise: write a recording to that file, to open later with `rerun <file>`.
    // Uses settings.image_scale and jpeg_quality for images, the pinhole, keypoints and mask.
    Visualizer(const PinholeCamera& camera, const std::string& rrd_path,
               const VizSettings& settings = VizSettings::full());
    ~Visualizer();

    // Sets the time for everything logged next: frame index and TUM timestamp (seconds).
    void setFrame(int index, double timestamp);

    // Sets the "playback" timeline: one tick per frame, plus extra ticks for animations
    // (e.g. a loop-closure correction) that would otherwise happen within one frame.
    void setStep(std::int64_t step);

    // Only the camera pose (camera-to-world), e.g. while animating a correction.
    void logCameraPose(const Pose& T_wc);

    // The camera pose (camera-to-world) and its image (BGR, as OpenCV loads it).
    void logFrame(const cv::Mat& bgr, const Pose& T_wc);

    // Only the image (BGR, full size: resized here if image_scale != 1).
    void logImage(const cv::Mat& bgr);

    // The estimated path so far (world positions), as a blue line. Logged in segments of
    // 100 frames (world/trajectory/<k>), so a growing path only re-sends its
    // newest segment. all_segments: re-send every segment (after a correction moved them all).
    void logTrajectory(const std::vector<Eigen::Vector3d>& positions, bool all_segments = false);

    // The true path, as a gray line. Static: shown at every time, log it once.
    void logGroundTruth(const std::vector<Eigen::Vector3d>& positions);

    // Keyframe k's dense patch: points in its camera frame, logged once (they never change).
    void logDensePatch(int k, const std::vector<Eigen::Vector3f>& points,
                       const std::vector<std::array<std::uint8_t, 3>>& colors);

    // Where keyframe k's patch is shown: its pose in the world. Re-log it when the keyframe moves.
    void logDensePose(int k, const Pose& T_wk);

    // The uncorrected path, faded, next to the corrected one ("before" and "after").
    void logTrajectoryBefore(const std::vector<Eigen::Vector3d>& positions);

    // All keyframes: positions as points, viewing directions (camera z axis) as short arrows.
    void logKeyframes(const std::vector<Pose>& T_wk);

    // The whole current map (re-log it after changes: bundle adjustment moves points).
    void logMap(const std::vector<Eigen::Vector3d>& points,
                const std::vector<std::array<std::uint8_t, 3>>& colors);

    // All accepted loops so far, one yellow line per loop (the two keyframes' positions).
    void logLoops(const std::vector<std::pair<Eigen::Vector3d, Eigen::Vector3d>>& loops);

    // The keypoints on the image (raw pixel coordinates of the full-size image; scaled here),
    // colored by role.
    void logKeypoints(const FrameKeypoints& keypoints);

    // The pixels left out of tracking (CV_8U, full size, non-zero = masked person), drawn
    // translucent over the image.
    void logPersonMask(const cv::Mat& mask);

    // One value of a time series, under plots/<name>.
    void logScalar(const std::string& name, double value);

    enum class Level { Info, Warning, Error };
    // A line in the event log, at the current time.
    void logEvent(const std::string& text, Level level = Level::Info);

private:
    struct Impl;                    // holds the Rerun recording, defined in the .cpp
    std::unique_ptr<Impl> impl_;
};

}  // namespace rtvm
