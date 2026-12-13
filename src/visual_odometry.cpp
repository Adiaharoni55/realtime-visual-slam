#include "rtvm/visual_odometry.hpp"

#include <algorithm>
#include <chrono>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <unordered_map>
#include <vector>

#include <opencv2/calib3d.hpp>

#include "rtvm/motion.hpp"
#include "rtvm/bundle_adjustment.hpp"
#include "rtvm/timing.hpp"

namespace rtvm {

bool loopConsistentWithOdometry(const Pose& predicted, const Pose& measured,
                                double path_length_m, const VoParams& params) {
    // A real loop differs from odometry only by the drift since the old keyframe; a look-alike
    // place can be meters and tens of degrees off.
    const Pose disagreement = predicted.inverse() * measured;   // identity if they agree
    const double t_error = disagreement.translation().norm();
    const double r_error_deg = Eigen::AngleAxisd(disagreement.rotation()).angle() * 180.0 / EIGEN_PI;
    // Drift grows with the distance travelled, so the tolerances do too.
    const double t_tolerance =
        params.loop_max_disagreement + params.loop_disagreement_per_meter * path_length_m;
    const double r_tolerance_deg =
        params.loop_max_rotation_deg + params.loop_rotation_deg_per_meter * path_length_m;
    return t_error < t_tolerance && r_error_deg < r_tolerance_deg;
}

VisualOdometry::VisualOdometry(PinholeCamera camera, VoParams params)
    : camera_(std::move(camera)), params_(params) {
    if (!params_.local_ba || !params_.async_ba) return;

    // The back end: solves BA jobs, one at a time, as they come.
    // Job queue capacity 1, drop oldest: if a new keyframe's job arrives while an older one
    // still waits, only the new one matters (its window is newer). The job being solved isn't
    // in the queue, so it always finishes.
    ba_jobs_ = std::make_unique<BoundedQueue<LocalBaJob>>(1);
    ba_results_ = std::make_unique<BoundedQueue<LocalBaResult>>(1);
    // The thread gets copies of what it needs, and the two queues: nothing else is shared.
    // (Not `this`: every other member belongs to the tracking thread.)
    ba_thread_ = std::thread([jobs = ba_jobs_.get(), results = ba_results_.get(),
                              camera = camera_, noise = params_.ba_depth_noise,
                              threads = params_.ceres_threads] {
        try {
            while (std::optional<LocalBaJob> job = jobs->pop()) {   // until closed and drained
                // Waits while the previous result hasn't been taken yet (at most ~one frame).
                if (!results->push(solveLocalBa(*job, camera, noise, threads))) break;
            }
        } catch (...) {
            // An exception leaving a thread's function terminates the program: send it to the
            // tracking thread instead, which rethrows it in applyBaResult.
            LocalBaResult failed;
            failed.error = std::current_exception();
            results->push(std::move(failed));
        }
        results->close();   // finish(): no more results will come
    });
}

VisualOdometry::~VisualOdometry() {
    if (!ba_thread_.joinable()) return;   // sync, or finish() already ran
    // Wake the back end wherever it waits (pop on jobs, push on results), then wait for it.
    // A destructor must not throw, so a pending result or error is simply dropped.
    ba_jobs_->close();
    ba_results_->close();
    ba_thread_.join();
}

void VisualOdometry::finish() {
    if (!ba_thread_.joinable()) return;
    ba_jobs_->close();   // the back end solves the job still waiting (if any), then stops
    // Take results until the back end closes the result queue. Taking them is also what lets
    // it go on: it may be waiting to push into a full result queue.
    while (std::optional<LocalBaResult> result = ba_results_->pop()) {
        ba_delay_frames_ += static_cast<int>(anchors_.size()) - result->frame;
        applyBaResult(*result);   // throws a back-end error: the destructor still joins
    }
    ba_thread_.join();
}

void VisualOdometry::optimize() {
    finish();
    // Map reuse C: the points must move with their keyframes, so keep the poses from before.
    std::vector<Pose> before;
    if (params_.reuse_map_points && params_.fuse_after_loops) {
        for (int i = 0; i < graph_.numNodes(); ++i) before.push_back(graph_.pose(i));
    }
    graph_.refreshChainEdges();
    graph_.optimize(params_.ceres_threads);
    if (!before.empty()) fuseAndAdjustAll(before);
}

void VisualOdometry::enableLoopDetection(const std::string& vocabulary_path, LoopParams params) {
    loop_detector_ = std::make_unique<LoopDetector>(vocabulary_path, params);
}

std::vector<Pose> VisualOdometry::trajectory(const PoseGraph& graph) const {
    if (graph.numNodes() < graph_.numNodes()) {
        throw std::invalid_argument("VisualOdometry::trajectory: graph has too few nodes");
    }
    std::vector<Pose> poses;
    poses.reserve(anchors_.size());
    for (const FrameAnchor& anchor : anchors_) {
        const Pose frame_pose = graph.pose(anchor.keyframe_id) * anchor.relative;
        poses.push_back(frame_pose);
    }
    return poses;
}

void VisualOdometry::setKeyframe(FrameFeatures&& features, const cv::Mat& depth,
                                 const std::vector<std::pair<int, int>>& associations) {
    last_stats_.new_keyframe = true;   // every path that creates a keyframe goes through here

    // Add the new keyframe to the graph. The edge uses the OLD keyframe pose and id,
    // so this must happen before they are overwritten below.
    const int id = graph_.addNode(pose_);
    if (has_keyframe_) {
        graph_.addEdge(keyframe_id_, id, relativePose(keyframe_pose_, pose_));
    }
    // Distance travelled up to this keyframe (the loop check below needs it).
    const double path = has_keyframe_
        ? keyframes_.back().path_length + (pose_.translation() - keyframe_pose_.translation()).norm()
        : 0.0;

    // Ask for an older look-alike before adding this keyframe, so it can't find itself.
    if (loop_detector_) {
        std::optional<LoopCandidate> candidate;
        {
            ScopedTimer timer(last_stats_.ms_loop_detect);
            candidate = loop_detector_->query(features.descriptors);
        }
        if (candidate) {
            ScopedTimer timer(last_stats_.ms_loop_verify);
            const int c = candidate->keyframe_id;
            last_stats_.loop_candidate = c;
            last_stats_.loop_score     = candidate->score;
            std::vector<cv::DMatch> matches = matchFeatures(keyframes_[c].features, features);
            MotionEstimate est = estimateMotion(keyframes_[c].features, features, matches,
                                                keyframes_[c].depth, camera_);
            last_stats_.loop_inliers = static_cast<int>(est.inliers.size());
            // Verify geometrically: PnP from the old keyframe to this one. Only then trust it as a loop edge.
            if (est.success && last_stats_.loop_inliers >= params_.min_loop_inliers) {
                // Then check it against odometry: where does the chain of edges put this keyframe,
                // seen from c?
                const Pose predicted = relativePose(graph_.pose(c), pose_);
                if (loopConsistentWithOdometry(predicted, est.motion,
                                               path - keyframes_[c].path_length, params_)) {
                    graph_.addEdge(c, id, est.motion, /*loop=*/true);
                    loops_.push_back(LoopRecord{c, id, last_stats_.loop_inliers, est.motion});
                    ++loop_edges_;
                    last_stats_.loop_accepted = true;
                } else {
                    last_stats_.loop_inconsistent = true;
                }
            }
        }
        ScopedTimer timer(last_stats_.ms_loop_detect);   // adds to the query's time above
        loop_detector_->add(features.descriptors);
    }

    // Keyframe bookkeeping: store its data, continue and create map points.
    {
        ScopedTimer timer(last_stats_.ms_keyframe);
        const int prev_id = keyframe_id_;   // the keyframe the associations come from
        keyframe_id_ = id;
        if (params_.reuse_map_points) covisibility_.addKeyframe(id);

        // make kf and push
        Keyframe kf;
        kf.features = std::move(features);
        kf.depth = depth.clone();
        std::vector<cv::Point2f> points;
        cv::KeyPoint::convert(kf.features.keypoints, points);     // keypoints → plain (x, y) pixels
        kf.undistorted = undistortPixels(points, camera_);        // undistorted pixel per keypoint
        kf.map_point.assign(kf.features.keypoints.size(), -1);    // no map point yet for any keypoint
        kf.path_length = path;
        keyframes_.push_back(std::move(kf));
        keyframe_pose_ = pose_;
        has_keyframe_ = true;

        Keyframe& new_kf = keyframes_[id];

        // Continue existing points: a keypoint PnP matched to a previous-keyframe keypoint
        // that already has a map point is another observation of that same point.
        for (const auto& [old_kp, new_kp] : associations) {
            const int m = keyframes_[prev_id].map_point[old_kp];
            if (m == -1) continue;                         // the old keypoint has no map point
            if (new_kf.map_point[new_kp] != -1) continue;  // already linked (two old keypoints
                                                           // matched the same new one)
            if (params_.reuse_map_points) {
                addObservation(m, id, new_kp);             // same, plus covisibility
                continue;
            }
            map_points_[m].observations.emplace_back(id, new_kp);
            new_kf.map_point[new_kp] = m;
        }

        // Map reuse A: re-find the local map's points in this keyframe, so its still-free
        // keypoints observe existing points instead of creating new ones. Only after a good
        // track (associations): after a failure the pose is just the last one.
        if (params_.reuse_map_points && !associations.empty()) {
            ScopedTimer timer(last_stats_.ms_local_map);
            last_stats_.reused = reuseLocalMap(id, prev_id);
        }

        // Create new points: every keypoint that's still unlinked and has a depth reading
        // becomes a new map point, placed in the world with this keyframe's pose.
        for (int k = 0; k < static_cast<int>(new_kf.map_point.size()); ++k) {
            if (new_kf.map_point[k] != -1) continue;       // linked in ①
            const std::optional<double> d = depthAt(new_kf.depth, new_kf.features.keypoints[k].pt);
            if (!d) continue;                              // no depth here: can't place it in 3D
            const Eigen::Vector3d X_cam = camera_.backproject(new_kf.undistorted[k], *d);
            new_kf.map_point[k] = static_cast<int>(map_points_.size());   // the new point's id
            map_points_.push_back(MapPoint{pose_ * X_cam, {{id, k}}, cv::Mat(), false, {-1, -1}});
            if (params_.reuse_map_points) {
                map_points_.back().descriptor = new_kf.features.descriptors.row(k).clone();
                map_points_.back().origin = {id, k};
            }
        }

        // Everything stored per keyframe must have one entry per graph node, or an id would
        // point to the wrong keyframe's data.
        const int n = graph_.numNodes();
        if (static_cast<int>(keyframes_.size()) != n ||
            (loop_detector_ && loop_detector_->size() != n)) {
            throw std::logic_error("VisualOdometry: keyframe data and graph ids out of sync");
        }
    }

    if (params_.local_ba) {
        ScopedTimer timer(last_stats_.ms_ba);
        localBundleAdjust();
    }
}

Pose VisualOdometry::track(const cv::Mat& gray, const cv::Mat& depth, const cv::Mat& static_mask) {
    last_stats_ = TrackStats{};   // first: the timers below add to it
    if (ba_thread_.joinable()) {
        // Async BA: if a result is ready, apply it before this frame is tracked, so it's
        // tracked against the refined keyframe.
        ScopedTimer timer(last_stats_.ms_ba);
        applyReadyBaResult();
    }
    FrameFeatures current;
    {
        ScopedTimer timer(last_stats_.ms_orb);
        current = detectOrb(gray, static_mask);
    }

    // Record the keypoints (before `current` is moved into a keyframe); roles are filled in
    // once matching and PnP have run.
    last_keypoints_.pixels.clear();
    for (const cv::KeyPoint& kp : current.keypoints) last_keypoints_.pixels.push_back(kp.pt);
    last_keypoints_.roles.assign(current.keypoints.size(), KeypointRole::Unmatched);

    if (!has_keyframe_) {
        setKeyframe(std::move(current), depth);
        last_stats_.success = true;
    } else {
        // References into keyframes_: only valid until the next
        // setKeyframe() (push_back may reallocate). Don't use them after it.
        const Keyframe& kf = keyframes_[keyframe_id_];
        const FrameFeatures& kf_features = kf.features;
        const cv::Mat& kf_depth = kf.depth;

        std::vector<cv::DMatch> matches;
        {
            ScopedTimer timer(last_stats_.ms_match);
            matches = matchFeatures(kf_features, current);
        }
        MotionEstimate est;
        {
            ScopedTimer timer(last_stats_.ms_pnp);
            est = estimateMotion(kf_features, current, matches, kf_depth, camera_);
        }

        last_stats_.inliers = static_cast<int>(est.inliers.size());
        last_stats_.matches = static_cast<int>(matches.size());

        // trainIdx: the keypoint in `current` (matchFeatures(a = keyframe, b = current)).
        for (const cv::DMatch& m : matches) {
            last_keypoints_.roles[m.trainIdx] = KeypointRole::Outlier;
        }
        for (int i : est.inliers) {
            last_keypoints_.roles[matches[i].trainIdx] = KeypointRole::Inlier;
        }

        // Sanity check: PnP can "succeed" with a few wrong matches that happen to agree.
        // Accept only with enough inliers and a physically possible step since the last frame
        // (pose_ still holds the previous frame's pose here).
        bool accepted = false;
        Pose candidate = pose_;
        if (est.success) {
            candidate = keyframe_pose_ * est.motion;
            const double step = relativePose(pose_, candidate).translation().norm();
            accepted = last_stats_.inliers >= params_.min_track_inliers &&
                       step <= params_.max_frame_translation;
            last_stats_.rejected = !accepted;
        }

        if (accepted) {
            pose_ = candidate;
            last_stats_.success = true;
            // Map reuse B: refine the pose on the local map's points (BA-refined, seen by many
            // keyframes) instead of only on the keyframe's raw depth. The keyframe decision
            // then uses the refined motion and the local-map inliers.
            Pose motion = est.motion;
            int decision_inliers = last_stats_.inliers;
            if (params_.reuse_map_points && params_.track_local_map) {
                ScopedTimer timer(last_stats_.ms_local_map);
                Pose refined = pose_;
                int map_inliers = 0;
                if (refineOnLocalMap(current, gray.cols, gray.rows, refined, map_inliers)) {
                    pose_ = refined;
                    motion = relativePose(keyframe_pose_, pose_);
                    decision_inliers = map_inliers;
                }
            }
            // Decide whether this frame becomes the new keyframe
            const double movement = motion.translation().norm();
            const double rotation_deg =
                (Eigen::AngleAxisd(motion.rotation()).angle() * 180.0) / EIGEN_PI;
            if (movement > params_.max_translation ||
                rotation_deg > params_.max_rotation_deg ||
                decision_inliers < params_.min_inliers) {
                std::vector<std::pair<int, int>> associations;
                for (int i : est.inliers) {
                    associations.emplace_back(matches[i].queryIdx, matches[i].trainIdx);
                }
                setKeyframe(std::move(current), depth, associations);
            }
        } else {
            // PnP failed or the estimate is implausible: keep the last pose and restart
            // from this frame as a new keyframe.
            ++failures_;
            setKeyframe(std::move(current), depth);
        }
    }

    anchors_.push_back(FrameAnchor{keyframe_id_, relativePose(keyframe_pose_, pose_)});
    return pose_;
}

FrameKeypoints scaled(const FrameKeypoints& keypoints, double scale) {
    FrameKeypoints result = keypoints;
    for (cv::Point2f& p : result.pixels) p *= static_cast<float>(scale);
    return result;
}

std::vector<MapPointView> VisualOdometry::mapPoints() const {
    std::vector<MapPointView> view;
    view.reserve(map_points_.size());
    for (const MapPoint& mp : map_points_) {
        // A point is created by the keyframe that first saw it: its first observation (a point
        // fused into another one has none left: then its origin).
        const auto& [kf, kp] = mp.observations.empty() ? mp.origin : mp.observations.front();
        view.push_back({mp.position, kf, keyframes_[kf].features.keypoints[kp].pt,
                        static_cast<int>(mp.observations.size())});
    }
    return view;
}

MapStats VisualOdometry::mapStats() const {
    MapStats result;
    for (const MapPoint& mp : map_points_) {   // const&: read only, no copy of each point
        if (mp.bad) {
            ++result.bad;
            continue;
        }
        ++result.points;
        const int obs = static_cast<int>(mp.observations.size());
        result.observations += obs;
        if (obs >= 3) {
            ++result.points_3plus;
        }
    }

    return result;
}

void VisualOdometry::localBundleAdjust() {
    std::optional<LocalBaJob> job = makeBaJob();
    if (!job) return;
    if (!ba_thread_.joinable()) {
        // Sync: solve now; track() waits for it.
        applyBaResult(solveLocalBa(*job, camera_, params_.ba_depth_noise, params_.ceres_threads));
        return;
    }
    // Async: hand it over and go on tracking. Never waits: a job still waiting is replaced.
    const std::size_t dropped_before = ba_jobs_->dropped();
    ba_jobs_->pushDropOldest(std::move(*job));
    // Only this thread pushes, so the difference is exactly this push's drop.
    last_stats_.ba_job_dropped = ba_jobs_->dropped() > dropped_before;
    ba_jobs_dropped_ += last_stats_.ba_job_dropped ? 1 : 0;
}

void VisualOdometry::applyReadyBaResult() {
    std::optional<LocalBaResult> result = ba_results_->tryPop();
    if (!result) return;   // the back end is still working (or idle): go on
    // This frame's index is anchors_.size(): it gets its anchor at the end of track().
    last_stats_.ba_applied_delay = static_cast<int>(anchors_.size()) - result->frame;
    ba_delay_frames_ += last_stats_.ba_applied_delay;
    applyBaResult(*result);
}

std::optional<LocalBaJob> VisualOdometry::makeBaJob() const {
    // 1. Which keyframes are free: the newest ba_window ones (never 0 or 1).
    const int n = static_cast<int>(keyframes_.size());
    const int first_free = std::max(2, n - params_.ba_window);
    if (first_free >= n) return std::nullopt;                    // nothing to adjust yet

    // 2. The points seen by the free keyframes and observed at least twice in total
    //    (a point seen once gives BA nothing to compare).
    std::vector<int> point_ids;                       // map point ids in the problem (BA point order)
    std::unordered_map<int, int> point_to_ba;         // map point id -> BA point id
    for (int k = first_free; k < n; ++k) {
        for (int m : keyframes_[k].map_point) {
            if (m != -1 && !map_points_[m].bad && map_points_[m].observations.size() >= 2 &&
                !point_to_ba.count(m)) {
                point_to_ba[m] = static_cast<int>(point_ids.size());
                point_ids.push_back(m);
            }
        }
    }
    if (point_ids.empty()) return std::nullopt;

    // 3. Every keyframe that observes one of those points: the free ones, plus older
    //    (fixed) ones that add constraints. Sorted oldest first.
    std::vector<int> kf_ids;
    for (int m : point_ids) {
        for (const auto& [kf, kp] : map_points_[m].observations) {
            kf_ids.push_back(kf);
        }
    }
    std::sort(kf_ids.begin(), kf_ids.end());
    kf_ids.erase(std::unique(kf_ids.begin(), kf_ids.end()), kf_ids.end());
    std::unordered_map<int, int> kf_to_ba;            // keyframe id -> BA pose id
    for (int i = 0; i < static_cast<int>(kf_ids.size()); ++i) {
        kf_to_ba[kf_ids[i]] = i;
    }

    // 4. At least two fixed poses: pixels don't change if the whole scene is scaled, so one
    //    fixed pose can't pin down the scale. Points are continued only from the previous
    //    keyframe, so often only one keyframe outside the window sees them; then the oldest
    //    window keyframes in the problem are fixed too, until there are two.
    if (kf_ids.size() < 3) return std::nullopt;       // need two fixed and at least one free
    int fix_below = first_free;                       // keyframes with id < fix_below don't move
    if (kf_ids[1] >= fix_below) {
        fix_below = kf_ids[1] + 1;
    }

    //    A window keyframe with only a few observations in the problem (e.g. the one right after
    //    a rejected frame: no associations to its predecessor) is barely connected, so the
    //    problem would be degenerate along its pose. It's fixed instead: its observations still
    //    constrain the points, it just doesn't move.
    std::vector<int> observation_count(kf_ids.size(), 0);
    for (int m : point_ids) {
        for (const auto& [kf, kp] : map_points_[m].observations) {
            ++observation_count[kf_to_ba.at(kf)];
        }
    }
    std::vector<bool> fixed(kf_ids.size());
    bool any_free = false;
    for (std::size_t i = 0; i < kf_ids.size(); ++i) {
        fixed[i] = kf_ids[i] < fix_below || observation_count[i] < params_.ba_min_observations;
        any_free = any_free || !fixed[i];
    }
    if (!any_free) return std::nullopt;

    // 5. Copy it all out: from here on the job doesn't depend on the map.
    LocalBaJob job;
    job.frame = static_cast<int>(anchors_.size());    // this frame's index
    job.fixed = std::move(fixed);
    job.poses.reserve(kf_ids.size());
    for (int id : kf_ids) {
        job.poses.push_back(graph_.pose(id));
    }
    job.points.reserve(point_ids.size());
    for (int m : point_ids) {
        job.points.push_back(map_points_[m].position);
    }
    for (int j = 0; j < static_cast<int>(point_ids.size()); ++j) {
        for (const auto& [kf, kp] : map_points_[point_ids[j]].observations) {
            // RGB-D: the measured depth at this keypoint (raw pixel), 0 if there's no reading.
            // Read here, as a number: the depth image stays with the keyframe.
            const Keyframe& k = keyframes_[kf];
            const double depth = depthAt(k.depth, k.features.keypoints[kp].pt).value_or(0.0);
            job.observations.push_back({kf_to_ba.at(kf), j, k.undistorted[kp], depth});
        }
    }
    job.keyframe_ids = std::move(kf_ids);
    job.point_ids = std::move(point_ids);
    return job;
}

LocalBaResult solveLocalBa(const LocalBaJob& job, const PinholeCamera& camera,
                           double depth_noise, int num_threads) {
    const auto start = std::chrono::steady_clock::now();
    BundleAdjuster ba(camera, depth_noise);
    for (std::size_t i = 0; i < job.poses.size(); ++i) {
        ba.addPose(job.poses[i], job.fixed[i]);
    }
    for (const Eigen::Vector3d& p : job.points) {
        ba.addPoint(p);
    }
    for (const LocalBaJob::Observation& o : job.observations) {
        ba.addObservation(o.pose, o.point, o.pixel, o.depth);
    }
    ba.optimize(2.0, num_threads);

    LocalBaResult result;
    result.frame = job.frame;
    result.keyframe_ids = job.keyframe_ids;
    result.fixed = job.fixed;
    result.point_ids = job.point_ids;
    for (int i = 0; i < ba.numPoses(); ++i) result.poses.push_back(ba.pose(i));
    for (int j = 0; j < ba.numPoints(); ++j) result.points.push_back(ba.point(j));
    result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return result;
}

void VisualOdometry::applyBaResult(const LocalBaResult& result) {
    if (result.error) std::rethrow_exception(result.error);   // the back end failed

    // Free poses to the graph, points to the map. Keyframes and map points are never removed,
    // so every id still exists, even if tracking went on since the snapshot; checked anyway.
    // Known limitation (async): keyframes and points made after the snapshot stay where they
    // are, even if the keyframe they were tracked from moves; the next job includes them.
    // followKeyframe could move them along, as it does for the current pose below, but on fr2
    // ATE is unchanged without it (0.06113 m vs. 0.06112 sync), so it's left out.
    const int num_keyframes = graph_.numNodes();
    const int num_points = static_cast<int>(map_points_.size());
    for (std::size_t i = 0; i < result.keyframe_ids.size(); ++i) {
        const int id = result.keyframe_ids[i];
        if (id < 0 || id >= num_keyframes) throw std::logic_error("BA result: unknown keyframe");
        if (!result.fixed[i]) graph_.setPose(id, result.poses[i]);
    }
    for (std::size_t j = 0; j < result.point_ids.size(); ++j) {
        const int m = result.point_ids[j];
        if (m < 0 || m >= num_points) throw std::logic_error("BA result: unknown map point");
        map_points_[m].position = result.points[j];
    }

    // The current pose was tracked relative to its keyframe; if BA moved that keyframe, the
    // current pose moves with it. Sync: the current frame is that keyframe. Async: tracking
    // may have moved on, also to a newer keyframe that wasn't in the job (then nothing moves).
    // (trajectory() follows automatically: frames are stored relative to their keyframe.)
    const Pose keyframe_old = keyframe_pose_;
    keyframe_pose_ = graph_.pose(keyframe_id_);
    pose_ = followKeyframe(keyframe_old, keyframe_pose_, pose_);

    // Map reuse: a wrong projection match is worse than none, since BA trusts it. Drop the
    // observations BA still couldn't fit.
    if (params_.reuse_map_points) dropBadObservations(result.point_ids);

    ++ba_runs_;
    ba_seconds_ += result.seconds;
}

// ---- Map reuse: tracking against the local map ----

void VisualOdometry::addObservation(int m, int kf, int kp) {
    MapPoint& mp = map_points_[m];
    std::vector<int> others;
    others.reserve(mp.observations.size());
    for (const auto& [o, o_kp] : mp.observations) others.push_back(o);
    covisibility_.addObservation(kf, others);
    mp.observations.emplace_back(kf, kp);
    keyframes_[kf].map_point[kp] = m;
}

void VisualOdometry::removeObservation(int m, int kf) {
    MapPoint& mp = map_points_[m];
    auto it = std::find_if(mp.observations.begin(), mp.observations.end(),
                           [kf](const auto& o) { return o.first == kf; });
    if (it == mp.observations.end()) return;
    const int kp = it->second;
    mp.observations.erase(it);
    std::vector<int> others;
    for (const auto& [o, o_kp] : mp.observations) others.push_back(o);
    covisibility_.removeObservation(kf, others);
    if (keyframes_[kf].map_point[kp] == m) keyframes_[kf].map_point[kp] = -1;
}

std::vector<LocalMapPoint> VisualOdometry::localMap(int center, int num_recent,
                                                    const std::vector<int>& exclude) const {
    const std::vector<int> kfs =
        selectLocalKeyframes(covisibility_, center, params_.local_map_covisible, num_recent,
                             static_cast<int>(keyframes_.size()));
    std::vector<char> taken(map_points_.size(), 0);   // each point once
    for (int m : exclude) taken[m] = 1;
    std::vector<LocalMapPoint> points;
    for (int kf : kfs) {
        for (int m : keyframes_[kf].map_point) {
            if (m == -1 || taken[m] || map_points_[m].bad) continue;
            taken[m] = 1;
            points.push_back({m, map_points_[m].position, map_points_[m].descriptor});
            if (static_cast<int>(points.size()) >= params_.local_map_max_points) return points;
        }
    }
    return points;
}

int VisualOdometry::reuseLocalMap(int id, int center) {
    Keyframe& kf = keyframes_[id];
    // Points already linked through the associations are left out (one observation per
    // keyframe), and so are keypoints that already have a point (fusion is stage C's job).
    std::vector<int> linked;
    std::vector<bool> skip(kf.map_point.size(), false);
    for (std::size_t k = 0; k < kf.map_point.size(); ++k) {
        if (kf.map_point[k] != -1) {
            linked.push_back(kf.map_point[k]);
            skip[k] = true;
        }
    }
    const std::vector<LocalMapPoint> points = localMap(center, params_.local_map_recent, linked);
    const std::vector<ProjectedPoint> projected =
        projectMapPoints(points, pose_, camera_, kf.depth.cols, kf.depth.rows);
    const std::vector<ProjectionMatch> matches = matchByProjection(
        projected, points, kf.undistorted, kf.features.descriptors, params_.projection_match, skip);
    for (const ProjectionMatch& match : matches) {
        addObservation(points[match.point].id, id, match.keypoint);
    }
    reused_observations_ += static_cast<int>(matches.size());
    return static_cast<int>(matches.size());
}

bool VisualOdometry::refineOnLocalMap(const FrameFeatures& current, int width, int height,
                                      Pose& pose, int& inliers) {
    if (current.keypoints.empty()) return false;
    const std::vector<LocalMapPoint> points = localMap(keyframe_id_, params_.local_map_recent);
    const std::vector<ProjectedPoint> projected =
        projectMapPoints(points, pose, camera_, width, height);
    std::vector<cv::Point2f> raw;
    cv::KeyPoint::convert(current.keypoints, raw);
    const std::vector<Eigen::Vector2d> undistorted = undistortPixels(raw, camera_);
    const std::vector<ProjectionMatch> matches = matchByProjection(
        projected, points, undistorted, current.descriptors, params_.projection_match);
    last_stats_.map_matches = static_cast<int>(matches.size());
    if (static_cast<int>(matches.size()) < params_.min_local_map_inliers) return false;

    // PnP on the map points, starting from the keyframe PnP pose. Undistorted pixels: no
    // distortion coefficients.
    std::vector<cv::Point3f> object;
    std::vector<cv::Point2f> image;
    for (const ProjectionMatch& match : matches) {
        const Eigen::Vector3d& X = points[match.point].position;
        const Eigen::Vector2d& u = undistorted[match.keypoint];
        object.emplace_back(static_cast<float>(X.x()), static_cast<float>(X.y()),
                            static_cast<float>(X.z()));
        image.emplace_back(static_cast<float>(u.x()), static_cast<float>(u.y()));
    }
    const Pose world_to_camera = pose.inverse();
    cv::Mat R_cv(3, 3, CV_64F), rvec, tvec(3, 1, CV_64F);
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) R_cv.at<double>(r, c) = world_to_camera.linear()(r, c);
        tvec.at<double>(r) = world_to_camera.translation()(r);
    }
    cv::Rodrigues(R_cv, rvec);
    std::vector<int> inlier_ids;
    const bool ok = cv::solvePnPRansac(object, image, cameraMatrix(camera_), cv::noArray(), rvec,
                                       tvec, /*useExtrinsicGuess=*/true, 100, 2.0f, 0.99,
                                       inlier_ids);
    inliers = static_cast<int>(inlier_ids.size());
    last_stats_.map_inliers = inliers;
    if (!ok || inliers < params_.min_local_map_inliers) return false;

    cv::Rodrigues(rvec, R_cv);
    Pose refined_w2c = Pose::Identity();
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) refined_w2c.linear()(r, c) = R_cv.at<double>(r, c);
        refined_w2c.translation()(r) = tvec.at<double>(r);
    }
    const Pose refined = refined_w2c.inverse();
    // A refinement is a small correction; a big jump means wrong matches: keep the PnP pose.
    const Pose change = relativePose(pose, refined);
    const double rotation_deg = Eigen::AngleAxisd(change.rotation()).angle() * 180.0 / EIGEN_PI;
    if (change.translation().norm() > params_.max_refine_translation ||
        rotation_deg > params_.max_refine_rotation_deg) {
        return false;
    }
    pose = refined;
    last_stats_.map_refined = true;
    ++refined_frames_;
    return true;
}

void VisualOdometry::dropBadObservations(const std::vector<int>& point_ids) {
    const double max2 = params_.max_reprojection_px * params_.max_reprojection_px;
    for (int m : point_ids) {
        MapPoint& mp = map_points_[m];
        if (mp.bad || mp.observations.size() < 2) continue;
        std::vector<int> drop;   // keyframes whose observation doesn't fit
        for (std::size_t i = 1; i < mp.observations.size(); ++i) {   // never the creating one
            const auto& [kf, kp] = mp.observations[i];
            const Eigen::Vector3d X = graph_.pose(kf).inverse() * mp.position;
            if (X.z() <= 0.05 ||
                (camera_.project(X) - keyframes_[kf].undistorted[kp]).squaredNorm() > max2) {
                drop.push_back(kf);
            }
        }
        for (int kf : drop) removeObservation(m, kf);
        dropped_observations_ += static_cast<int>(drop.size());
    }
}

void VisualOdometry::fusePoints(int keep, int drop) {
    const std::vector<std::pair<int, int>> observations = map_points_[drop].observations;
    for (const auto& [kf, kp] : observations) {
        removeObservation(drop, kf);   // the keypoint is free now
        const auto& keep_obs = map_points_[keep].observations;
        const bool seen = std::any_of(keep_obs.begin(), keep_obs.end(),
                                      [kf = kf](const auto& o) { return o.first == kf; });
        // keep already seen in this keyframe (by another keypoint): this keypoint stays free,
        // so the point still has at most one observation per keyframe.
        if (!seen) addObservation(keep, kf, kp);
    }
    map_points_[drop].bad = true;
    ++fused_points_;
}

void VisualOdometry::fuseAndAdjustAll(const std::vector<Pose>& before) {
    // 1. The pose graph moved the keyframes, not the points: move each point with the keyframe
    //    that created it.
    for (MapPoint& mp : map_points_) {
        if (mp.bad || mp.observations.empty()) continue;
        const int kf = mp.observations.front().first;
        mp.position = graph_.pose(kf) * before[kf].inverse() * mp.position;
    }

    // 2. Around each loop: project the old keyframe's local map into the new loop keyframe and
    //    its most covisible keyframes. A keypoint that has another point: the same physical
    //    point seen twice -> fuse. A free keypoint: one more observation.
    for (const LoopRecord& loop : loops_) {
        std::vector<int> targets = {loop.to};
        const auto covisible = covisibility_.covisibleKeyframes(loop.to);
        for (std::size_t i = 0; i < covisible.size() && i < 5; ++i) {
            targets.push_back(covisible[i].first);
        }
        for (int t : targets) {
            const std::vector<LocalMapPoint> points = localMap(loop.from, 0);
            Keyframe& kf = keyframes_[t];
            const std::vector<ProjectedPoint> projected =
                projectMapPoints(points, graph_.pose(t), camera_, kf.depth.cols, kf.depth.rows);
            const std::vector<ProjectionMatch> matches = matchByProjection(
                projected, points, kf.undistorted, kf.features.descriptors,
                params_.projection_match);
            for (const ProjectionMatch& match : matches) {
                const int m = points[match.point].id;
                if (map_points_[m].bad) continue;          // fused away a moment ago
                const int existing = kf.map_point[match.keypoint];
                if (existing == m) continue;
                if (existing == -1) {
                    const auto& obs = map_points_[m].observations;
                    const bool seen = std::any_of(obs.begin(), obs.end(),
                                                  [t](const auto& o) { return o.first == t; });
                    if (!seen) addObservation(m, t, match.keypoint);
                    continue;
                }
                if (map_points_[existing].bad) continue;
                // Keep the point with more observations (ties: the older one).
                const std::size_t n_m = map_points_[m].observations.size();
                const std::size_t n_e = map_points_[existing].observations.size();
                const bool keep_m = n_m > n_e || (n_m == n_e && m < existing);
                if (keep_m) fusePoints(m, existing);
                else fusePoints(existing, m);
            }
        }
    }

    // 3. One BA over all keyframes and every point seen at least twice; keyframes 0 and 1 fixed.
    LocalBaJob job;
    std::vector<int> kf_to_ba(keyframes_.size(), -1);
    std::vector<int> count;   // observations per BA pose
    for (int m = 0; m < static_cast<int>(map_points_.size()); ++m) {
        const MapPoint& mp = map_points_[m];
        if (mp.bad || mp.observations.size() < 2) continue;
        for (const auto& [kf, kp] : mp.observations) {
            if (kf_to_ba[kf] == -1) kf_to_ba[kf] = 0;   // marks: in the problem
        }
    }
    for (int kf = 0; kf < static_cast<int>(keyframes_.size()); ++kf) {
        if (kf_to_ba[kf] == -1) continue;
        kf_to_ba[kf] = static_cast<int>(job.keyframe_ids.size());
        job.keyframe_ids.push_back(kf);
        job.poses.push_back(graph_.pose(kf));
    }
    if (job.keyframe_ids.size() < 3) return;
    count.assign(job.keyframe_ids.size(), 0);
    for (int m = 0; m < static_cast<int>(map_points_.size()); ++m) {
        const MapPoint& mp = map_points_[m];
        if (mp.bad || mp.observations.size() < 2) continue;
        const int j = static_cast<int>(job.point_ids.size());
        job.point_ids.push_back(m);
        job.points.push_back(mp.position);
        for (const auto& [kf, kp] : mp.observations) {
            const Keyframe& k = keyframes_[kf];
            const double depth = depthAt(k.depth, k.features.keypoints[kp].pt).value_or(0.0);
            job.observations.push_back({kf_to_ba[kf], j, k.undistorted[kp], depth});
            ++count[kf_to_ba[kf]];
        }
    }
    // Fixed: keyframes 0 and 1 (or the two oldest in the problem, if those aren't in it) and,
    // as in local BA, keyframes with too few observations to be well constrained.
    const int fix_below = std::max(2, job.keyframe_ids[1] + 1);
    for (std::size_t i = 0; i < job.keyframe_ids.size(); ++i) {
        job.fixed.push_back(job.keyframe_ids[i] < fix_below ||
                            count[i] < params_.ba_min_observations);
    }
    job.frame = static_cast<int>(anchors_.size());
    const LocalBaResult result =
        solveLocalBa(job, camera_, params_.ba_depth_noise, params_.ceres_threads);
    for (std::size_t i = 0; i < result.keyframe_ids.size(); ++i) {
        if (!result.fixed[i]) graph_.setPose(result.keyframe_ids[i], result.poses[i]);
    }
    for (std::size_t j = 0; j < result.point_ids.size(); ++j) {
        map_points_[result.point_ids[j]].position = result.points[j];
    }
    full_ba_seconds_ = result.seconds;
}

}  // namespace rtvm
