#include "live_view.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <utility>

#include <opencv2/imgproc.hpp>

namespace rtvm {

namespace {

// The map shown: only points seen by at least this many keyframes (a point seen once is just
// one depth reading; BA works with the others). How often it's re-logged: VizSettings (BA
// moves points by millimeters in between, and the whole map each time is big: fr2/desk
// ~70,000 points).
constexpr int kMapMinObservations = 2;

// Dense patches: depth beyond this (meters) is left out (noisy), as in export_cloud. A patch
// is re-logged when its keyframe is shown more than 1 mm or 0.1 degrees from where it was.
constexpr double kDenseMaxDepth = 4.0;
constexpr double kDenseMinMove = 0.001;
constexpr double kDenseMinTurnDeg = 0.1;

// A correction that moves keyframes by at least this much (meters) is animated over this many
// playback ticks (about 2/3 s at 30 FPS), so the viewer shows the path sliding into place.
constexpr double kAnimateMinMove = 0.05;
constexpr int kAnimationSteps = 20;

// Measures the time spent in a scope and adds it to a total (seconds).
class ScopedTimer {
public:
    explicit ScopedTimer(double& total) : total_(total) {}
    ~ScopedTimer() {
        total_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();
    }
    ScopedTimer(const ScopedTimer&) = delete;
    ScopedTimer& operator=(const ScopedTimer&) = delete;

private:
    double& total_;
    std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();
};

// Between two poses: position along a straight line, rotation by slerp. t in [0, 1].
Pose interpolate(const Pose& a, const Pose& b, double t) {
    Pose result = Pose::Identity();
    result.translation() = (1.0 - t) * a.translation() + t * b.translation();
    const Eigen::Quaterniond qa(a.rotation());
    const Eigen::Quaterniond qb(b.rotation());
    result.linear() = qa.slerp(t, qb).toRotationMatrix();
    return result;
}

// The color (RGB) of a BGR image at a pixel, rounded and clamped to the image.
std::array<std::uint8_t, 3> colorAt(const cv::Mat& bgr, const cv::Point2f& pixel) {
    const int u = std::clamp(static_cast<int>(std::lround(pixel.x)), 0, bgr.cols - 1);
    const int v = std::clamp(static_cast<int>(std::lround(pixel.y)), 0, bgr.rows - 1);
    const cv::Vec3b c = bgr.at<cv::Vec3b>(v, u);
    return {c[2], c[1], c[0]};
}

}  // namespace

LiveView::LiveView(const PinholeCamera& camera, const std::string& rrd_path,
                   const std::vector<Frame>& frames, const VizSettings& settings,
                   const std::string& person_model)
    : settings_(settings), viz_(camera, rrd_path, settings), camera_(camera) {
    if (!person_model.empty()) segmenter_ = std::make_unique<PersonSegmenter>(person_model);
    Eigen::Matrix3d R;   // columns: where the camera's x, y, z axes point in the world
    R << 1, 0,  0,
         0, 0,  1,
         0, -1, 0;
    T_world_vo_.linear() = R;
    for (const Frame& f : frames) {
        if (f.ground_truth) truth_.push_back(f.ground_truth->translation());
    }
    raw_path_.reserve(frames.size());
    shown_path_.reserve(frames.size());
}

std::optional<Eigen::Vector3d> LiveView::worldTruth(const std::optional<Pose>& truth) const {
    if (!truth || !T_world_gt_) return std::nullopt;
    return *T_world_gt_ * truth->translation();
}

Pose LiveView::shownKeyframe(const PoseGraph& graph, int k) const {
    return T_world_vo_ * correction_[k] * graph.pose(k);
}

void LiveView::addFrame(int index, const Frame& frame, const cv::Mat& color,
                        const cv::Mat& depth, const cv::Mat& person_mask, const Pose& pose,
                        const VisualOdometry& vo, double frame_ms) {
    ScopedTimer timer(seconds_);
    const TrackStats& s = vo.lastStats();
    ++tracked_;

    // Bookkeeping: every keyframe needs a correction, every new sparse map point its color
    // (new points are created by the newest keyframe: this frame).
    while (static_cast<int>(correction_.size()) < vo.keyframes()) {
        correction_.push_back(live_correction_);
    }
    if (s.new_keyframe && settings_.sparse_map) {
        const std::vector<MapPointView> map = vo.mapPoints();
        for (std::size_t id = map_colors_.size(); id < map.size(); ++id) {
            map_colors_.push_back(colorAt(color, map[id].first_pixel));
        }
    }

    if (!T_world_gt_ && frame.ground_truth && !truth_.empty()) {
        // The comparison only: the true path is moved so this frame's true pose lands on its
        // shown SLAM pose (world <- camera <- ground-truth frame).
        T_world_gt_ = T_world_vo_ * live_correction_ * pose * frame.ground_truth->inverse();
        std::vector<Eigen::Vector3d> truth(truth_.size());
        for (std::size_t i = 0; i < truth_.size(); ++i) truth[i] = *T_world_gt_ * truth_[i];
        viz_.logGroundTruth(truth);
    }

    viz_.setFrame(index, frame.timestamp);
    viz_.setStep(step_++);
    if (s.new_keyframe) logDensePatch(vo.keyframes() - 1, color, depth, person_mask);
    const bool image_due = shown_ % settings_.image_every == 0;
    ++shown_;
    last_pose_ = pose;
    last_index_ = index;
    last_timestamp_ = frame.timestamp;
    last_truth_ = frame.ground_truth;

    raw_path_.push_back((T_world_vo_ * pose).translation());
    // Position error (cm) of this frame shown with a given correction; -1 without ground truth.
    const std::optional<Eigen::Vector3d> truth = worldTruth(frame.ground_truth);
    const auto error_cm = [&](const Pose& correction) {
        if (!truth) return -1.0;
        return 100.0 * ((T_world_vo_ * correction * pose).translation() - *truth).norm();
    };
    if (s.loop_accepted) {
        const double error_before = error_cm(live_correction_);
        // Preview the correction on a copy: refresh chain edges and optimize, as optimize()
        // does at the end. The real graph (and tracking) is left alone.
        PoseGraph optimized = vo.graph();
        optimized.refreshChainEdges();
        optimized.optimize();
        snap(vo, optimized, vo.graph(), pose, truth, false);   // incl. this frame
        if (truth) {
            viz_.logEvent("Snap: this frame's error " +
                          std::to_string(static_cast<int>(std::lround(error_before))) + " -> " +
                          std::to_string(static_cast<int>(std::lround(error_cm(live_correction_)))) +
                          " cm");
        }
    } else {
        shown_path_.push_back((T_world_vo_ * live_correction_ * pose).translation());
        viz_.logTrajectory(shown_path_);
        if (s.new_keyframe) {
            logBackEnd(vo, vo.graph(), vo.keyframes() % settings_.map_every_keyframes == 0);
        } else if (s.ba_applied_delay >= 0) {
            // Background BA moved keyframes: their patches follow.
            std::vector<Pose> shown;
            for (int k = 0; k < vo.keyframes(); ++k) shown.push_back(shownKeyframe(vo.graph(), k));
            updateDensePoses(shown);
        }
    }

    const Pose T_wc = T_world_vo_ * live_correction_ * pose;
    viz_.logCameraPose(T_wc);   // every frame: the frustum moves smoothly
    if (image_due) {
        viz_.logImage(color);
        viz_.logKeypoints(vo.lastKeypoints());
        if (!person_mask.empty()) viz_.logPersonMask(person_mask);
    }

    viz_.logScalar("inliers", s.inliers);
    viz_.logScalar("frame_ms", frame_ms);
    if (truth) viz_.logScalar("position_error_cm", 100.0 * (T_wc.translation() - *truth).norm());

    using Level = Visualizer::Level;
    if (!s.success) {
        viz_.logEvent(s.rejected ? "Tracking: estimate rejected by the sanity check (" +
                                       std::to_string(s.inliers) + " inliers)"
                                 : "Tracking failed: PnP found no pose (" +
                                       std::to_string(s.matches) + " matches)",
                      Level::Error);
    }
    if (s.new_keyframe) {
        viz_.logEvent("New keyframe " + std::to_string(vo.keyframes() - 1) + " (" +
                      std::to_string(s.inliers) + " inliers)");
    }
    if (s.loop_accepted) {
        viz_.logEvent("Loop accepted: keyframe " + std::to_string(s.loop_candidate) + " (" +
                      std::to_string(s.loop_inliers) + " inliers), pose graph optimized");
    } else if (s.loop_candidate >= 0) {
        const std::string reason =
            s.loop_inconsistent
                ? "disagrees with odometry (consistency check)"
                : "PnP verification failed (" + std::to_string(s.loop_inliers) + " inliers)";
        viz_.logEvent("Loop rejected: keyframe " + std::to_string(s.loop_candidate) + ", " +
                          reason,
                      Level::Warning);
    }
}

void LiveView::snap(const VisualOdometry& vo, const PoseGraph& optimized,
                    const PoseGraph& reference, const Pose& pose,
                    const std::optional<Eigen::Vector3d>& truth, bool always_map) {
    // Per keyframe: the change optimizing made (VO frame), applied to the reference pose.
    // moved: how far keyframes jump in the view (from where they were shown until now).
    const std::vector<Pose> old_correction = correction_;
    const Pose old_live = live_correction_;
    std::vector<Pose> new_correction(correction_.size());
    double moved = 0.0;
    for (int k = 0; k < reference.numNodes(); ++k) {
        const Eigen::Vector3d shown_before = (correction_[k] * reference.pose(k)).translation();
        new_correction[k] = optimized.pose(k) * reference.pose(k).inverse();
        moved = std::max(moved, (optimized.pose(k).translation() - shown_before).norm());
    }
    const Pose new_live = new_correction.back();

    // The path of every shown frame, as it was shown (this frame: with the old correction)
    // and corrected. The uncorrected one stays visible, faded.
    const std::vector<Pose> corrected = vo.trajectory(optimized);
    std::vector<Eigen::Vector3d> old_path = shown_path_;
    std::vector<Eigen::Vector3d> new_path;
    for (std::size_t f = 0; f < corrected.size(); ++f) {
        new_path.push_back((T_world_vo_ * corrected[f]).translation());
    }
    while (old_path.size() < new_path.size()) {
        old_path.push_back((T_world_vo_ * old_live * pose).translation());
    }
    viz_.logTrajectoryBefore(raw_path_);

    // Step from old to new: one step for a small correction, kAnimationSteps for a large one,
    // eased in and out (smoothstep) so the path starts and stops gently.
    const int steps = moved >= kAnimateMinMove ? kAnimationSteps : 1;
    const bool with_map = always_map || moved >= settings_.map_snap_min_move;
    for (int i = 1; i <= steps; ++i) {
        if (i > 1) viz_.setStep(step_++);
        const double x = static_cast<double>(i) / steps;
        const double t = x * x * (3.0 - 2.0 * x);
        for (std::size_t k = 0; k < correction_.size(); ++k) {
            correction_[k] = interpolate(old_correction[k], new_correction[k], t);
        }
        std::vector<Eigen::Vector3d> path(new_path.size());
        for (std::size_t f = 0; f < path.size(); ++f) {
            path[f] = (1.0 - t) * old_path[f] + t * new_path[f];
        }
        viz_.logTrajectory(path, true);
        logBackEnd(vo, reference,
                   with_map && (i % settings_.animation_map_every == 0 || i == steps));
        const Pose T_wc = T_world_vo_ * interpolate(old_live, new_live, t) * pose;
        viz_.logCameraPose(T_wc);
        if (truth) {
            viz_.logScalar("position_error_cm", 100.0 * (T_wc.translation() - *truth).norm());
        }
    }
    correction_ = new_correction;
    live_correction_ = new_live;
    shown_path_ = new_path;
    viz_.logEvent("Pose graph: keyframes moved up to " +
                  std::to_string(static_cast<int>(std::lround(100.0 * moved))) + " cm");
}

void LiveView::logBackEnd(const VisualOdometry& vo, const PoseGraph& graph, bool with_map) {
    std::vector<Pose> keyframes;
    keyframes.reserve(correction_.size());
    for (int k = 0; k < vo.keyframes(); ++k) keyframes.push_back(shownKeyframe(graph, k));
    viz_.logKeyframes(keyframes);
    updateDensePoses(keyframes);

    if (with_map && settings_.sparse_map) {
        // Map points move with the keyframe that created them.
        const std::vector<MapPointView> map = vo.mapPoints();
        std::vector<Eigen::Vector3d> points;
        std::vector<std::array<std::uint8_t, 3>> colors;
        for (std::size_t id = 0; id < map.size(); ++id) {
            if (map[id].observations < kMapMinObservations) continue;
            points.push_back(T_world_vo_ * correction_[map[id].first_keyframe] * map[id].position);
            colors.push_back(map_colors_[id]);
        }
        viz_.logMap(points, colors);
    }

    std::vector<std::pair<Eigen::Vector3d, Eigen::Vector3d>> loops;
    for (const LoopRecord& loop : vo.loops()) {
        loops.emplace_back(keyframes[loop.from].translation(), keyframes[loop.to].translation());
    }
    if (!loops.empty()) viz_.logLoops(loops);
}

void LiveView::logDensePatch(int k, const cv::Mat& color, const cv::Mat& depth,
                             const cv::Mat& person_mask) {
    if (depth.empty()) return;
    if (!backproject_) backproject_.emplace(camera_, depth.cols, depth.rows, settings_.dense_step);
    // People move, so they don't belong in the map: without --mask, segment this keyframe here,
    // enlarged as in run_vo (the model's edges are imprecise).
    cv::Mat mask = person_mask;
    if (mask.empty() && segmenter_) {
        static const cv::Mat kernel =
            cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(15, 15));
        cv::dilate(segmenter_->segment(color), mask, kernel);
    }
    std::vector<Eigen::Vector3f> points;
    std::vector<std::array<std::uint8_t, 3>> colors;
    for (const DensePoint& p : (*backproject_)(depth, color, kDenseMaxDepth, mask)) {
        points.push_back(p.position.cast<float>());   // keyframe's camera frame
        colors.push_back({p.bgr[2], p.bgr[1], p.bgr[0]});
    }
    viz_.logDensePatch(k, points, colors);
}

void LiveView::updateDensePoses(const std::vector<Pose>& shown) {
    for (const int k : movedPoses(dense_poses_, shown, kDenseMinMove, kDenseMinTurnDeg)) {
        viz_.logDensePose(k, shown[k]);
        if (k < static_cast<int>(dense_poses_.size())) {
            dense_poses_[k] = shown[k];
        } else {
            dense_poses_.push_back(shown[k]);
        }
    }
}

void LiveView::showFinalCorrection(const VisualOdometry& vo, const PoseGraph& before) {
    if (tracked_ == 0) return;
    ScopedTimer timer(seconds_);
    // One tick after the last frame: scrub between the two to see before and after.
    viz_.setFrame(last_index_ + 1, last_timestamp_ + 1.0 / 30.0);
    viz_.setStep(step_++);
    // Corrections relative to the graph before the final optimization; they replace the
    // earlier previews.
    snap(vo, vo.graph(), before, last_pose_, worldTruth(last_truth_), true);
    // The last tick shows every patch exactly at its final pose (not within the re-log limits).
    for (std::size_t k = 0; k < dense_poses_.size(); ++k) {
        dense_poses_[k] = shownKeyframe(before, static_cast<int>(k));
        viz_.logDensePose(static_cast<int>(k), dense_poses_[k]);
    }
}

}  // namespace rtvm
