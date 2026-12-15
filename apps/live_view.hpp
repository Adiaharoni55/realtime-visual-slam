#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <opencv2/core.hpp>

#include "rtvm/camera.hpp"
#include "rtvm/dense.hpp"
#include "rtvm/pose.hpp"
#include "rtvm/pose_graph.hpp"
#include "rtvm/segmentation.hpp"
#include "rtvm/tum_dataset.hpp"
#include "rtvm/visual_odometry.hpp"
#include "visualizer.hpp"

namespace rtvm {

// What run_vo shows in the viewer, frame by frame: decides what to show, the Visualizer logs it.
//
// World frame: SLAM's own frame (the first camera), turned Z up. Everything that shows the
// system (path, keyframes, dense map) comes from SLAM alone. Ground truth is only the
// comparison: its path (and the error plot) is moved into this frame by one rigid transform,
// so its pose at the first frame that has one lands on SLAM's pose there.
//
// Loop closures: at each accepted loop, a COPY of the pose graph is optimized and the corrected
// keyframes, map and path are shown ("the snap"). Tracking keeps the real graph unchanged, so
// the results are the same as without the viewer. Frames after a snap are shown with the
// newest keyframe's correction.
//
// Dense map: each keyframe's depth image becomes a patch of colored points in its camera frame
// (people left out with --mask), logged once. Only the patch's pose is re-logged when bundle
// adjustment or a loop moves the keyframe, so the map follows the corrections and ends where
// the final trajectory puts it.
class LiveView {
public:
    // rrd_path empty: open the viewer; otherwise save to that file. settings: how much to log.
    // person_model: the segmentation model; if given, people are left out of every dense patch
    // even without --mask (one segmentation per keyframe, not per frame).
    LiveView(const PinholeCamera& camera, const std::string& rrd_path,
             const std::vector<Frame>& frames, const VizSettings& settings = VizSettings::full(),
             const std::string& person_model = "");

    // After vo.track() on a frame. index: frame number shown on the timeline. color: BGR image;
    // depth: the 16-bit depth image. person_mask: the masked pixels (empty without --mask).
    // frame_ms: masking + tracking time.
    void addFrame(int index, const Frame& frame, const cv::Mat& color, const cv::Mat& depth,
                  const cv::Mat& person_mask, const Pose& pose, const VisualOdometry& vo,
                  double frame_ms);

    // After vo.optimize() at the end: shows the final correction one tick after the last frame.
    // before: a copy of vo.graph() from just before optimize().
    void showFinalCorrection(const VisualOdometry& vo, const PoseGraph& before);

    double seconds() const { return seconds_; }   // time spent in addFrame / showFinal...

private:
    // Show a correction: optimized vs reference are the same graph before/after optimizing.
    // A large correction is animated over extra "playback" ticks. pose: the current frame's
    // VO pose; truth: its true position in the world (for the error plot), if known. always_map: re-log the
    // map even for a small correction (the final one).
    void snap(const VisualOdometry& vo, const PoseGraph& optimized, const PoseGraph& reference,
              const Pose& pose, const std::optional<Eigen::Vector3d>& truth, bool always_map);

    // Keyframes and loop lines (and the map points, if with_map), with the current corrections.
    // graph: the keyframe poses the corrections apply to: vo.graph() during the run, the graph
    // from before optimize() for the final correction (vo.graph() is already corrected then).
    void logBackEnd(const VisualOdometry& vo, const PoseGraph& graph, bool with_map);

    // Shown world pose of keyframe k: world <- correction <- the graph's pose.
    Pose shownKeyframe(const PoseGraph& graph, int k) const;

    // Logs keyframe k's dense patch once, in its own camera frame (people masked out).
    void logDensePatch(int k, const cv::Mat& color, const cv::Mat& depth,
                       const cv::Mat& person_mask);

    // Re-logs the pose of every dense patch whose keyframe is now shown elsewhere (moved by more
    // than 1 mm or 0.1 degrees). shown: every keyframe's shown pose.
    void updateDensePoses(const std::vector<Pose>& shown);

    VizSettings settings_;
    Visualizer viz_;
    std::size_t shown_ = 0;                    // frames shown so far (for the every-N rules)
    // World position of a frame's true pose (for the error plot), if it has one and the
    // ground truth is placed yet.
    std::optional<Eigen::Vector3d> worldTruth(const std::optional<Pose>& truth) const;

    Pose T_world_vo_ = Pose::Identity();       // VO's frame (first camera) -> world (Z up)
    std::vector<Eigen::Vector3d> truth_;       // true positions, ground-truth frame
    std::optional<Pose> T_world_gt_;           // ground-truth frame -> world, once placed
    PinholeCamera camera_;
    std::optional<DepthBackprojector> backproject_;   // from the first depth image's size
    std::unique_ptr<PersonSegmenter> segmenter_;      // people out of the dense map (or none)
    std::vector<Pose> dense_poses_;            // per keyframe with a patch: its last logged pose
    std::size_t tracked_ = 0;                  // frames tracked so far
    std::vector<Eigen::Vector3d> raw_path_;    // uncorrected positions (world), shown frames
    std::vector<Eigen::Vector3d> shown_path_;  // corrected positions (world), shown frames
    std::vector<Pose> correction_;             // per keyframe, in VO's frame: graph -> shown
    Pose live_correction_ = Pose::Identity();  // for frames and keyframes after the last snap
    std::vector<std::array<std::uint8_t, 3>> map_colors_;   // per map point id
    std::int64_t step_ = 0;                    // next tick on the "playback" timeline
    Pose last_pose_ = Pose::Identity();        // VO pose of the last frame
    int last_index_ = 0;                       // timeline position of the last frame
    double last_timestamp_ = 0.0;
    std::optional<Pose> last_truth_;
    double seconds_ = 0.0;
};

}  // namespace rtvm
