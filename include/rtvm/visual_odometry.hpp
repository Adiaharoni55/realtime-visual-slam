#pragma once

#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "rtvm/bounded_queue.hpp"
#include "rtvm/camera.hpp"
#include "rtvm/features.hpp"
#include "rtvm/local_map.hpp"
#include "rtvm/loop_detector.hpp"
#include "rtvm/pose.hpp"
#include "rtvm/pose_graph.hpp"

namespace rtvm {

// Tuning parameters for tracking, keyframe selection, loop verification and the sanity check.
struct VoParams {
    double max_translation = 0.05;                  // meters moved since the keyframe
    double max_rotation_deg = 5.0;                  // degrees rotated since the keyframe
    int min_inliers = 100;                          // fewer PnP inliers than this -> new keyframe
    int min_loop_inliers = 50;                      // PnP inliers needed to accept a loop candidate
    // Odometry consistency of a loop: PnP's loop motion may differ from the odometry's by at most
    // loop_max_disagreement + loop_disagreement_per_meter * (path between the two keyframes),
    // and likewise in rotation. Rejects look-alike places (perceptual aliasing).
    double loop_max_disagreement = 0.2;             // meters
    double loop_disagreement_per_meter = 0.1;       // allowed drift per meter travelled
    double loop_max_rotation_deg = 10.0;            // degrees
    double loop_rotation_deg_per_meter = 3.0;       // allowed rotation drift per meter travelled
    int min_track_inliers = 20;                     // fewer PnP inliers than this: don't trust the estimate
    double max_frame_translation = 0.15;            // meters the camera may move between two frames
    bool local_ba = false;                          // local bundle adjustment after each new keyframe
    int ba_window = 10;                             // how many of the newest keyframes BA may move
    int ba_min_observations = 20;                   // a window keyframe with fewer observations in
                                                    // the problem is fixed, not free (else degenerate)
    double ba_depth_noise = 0.01;                   // depth sigma = this * z^2 (see BundleAdjuster)
    int ceres_threads = 1;                          // CPU threads for local BA and the pose graph
    // Where local BA is solved. false (sync): inside track(), which waits for it.
    // true (async): on a back-end thread, on a copy of the window; track() goes on and applies
    // the result at the start of a later frame (results then depend on timing).
    bool async_ba = false;

    // Map-point reuse: tracking against the local map (see local_map.hpp). All off = the
    // v1.0.1 behavior, unchanged. The stages build on each other (B and C need A).
    // A: a new keyframe re-finds the points of the local map (guided matching) and adds them as
    //    observations of those points, instead of creating new ones.
    bool reuse_map_points = false;
    // B: every frame refines its PnP pose with a second PnP on the local map's points.
    bool track_local_map = false;
    // C: in optimize(), after the pose graph: fuse duplicated points around each loop, then one
    //    BA over all keyframes (0 and 1 fixed).
    bool fuse_after_loops = false;
    int local_map_covisible = 15;                   // most covisible keyframes in the local map
    int local_map_recent = 5;                       // plus the newest keyframes
    int local_map_max_points = 3000;                // at most this many points
    ProjectionMatchParams projection_match;         // guided matching window and thresholds
    double max_reprojection_px = 3.0;               // after BA: drop reused observations
                                                    // still farther off than this
    int min_local_map_inliers = 30;                 // B: fewer -> keep the keyframe PnP pose
    double max_refine_translation = 0.10;           // B: the refined pose may move at most this
    double max_refine_rotation_deg = 5.0;           //    far from the keyframe PnP pose
};

// One local BA problem, copied out of the map (a snapshot), so it can be solved anywhere,
// e.g. on another thread, while tracking goes on changing the map.
// Plain numbers only: no cv::Mat (a cv::Mat copy shares its pixels) and no references.
struct LocalBaJob {
    int frame = 0;                              // the frame it was made at (to measure delay)
    std::vector<int> keyframe_ids;              // graph ids, in BA pose order
    std::vector<Pose> poses;                    // their poses at snapshot time
    std::vector<bool> fixed;                    // per pose: may BA move it?
    std::vector<int> point_ids;                 // map point ids, in BA point order
    std::vector<Eigen::Vector3d> points;        // their positions at snapshot time
    struct Observation {
        int pose;                               // index into keyframe_ids
        int point;                              // index into point_ids
        Eigen::Vector2d pixel;                  // undistorted
        double depth;                           // measured depth (m), 0 = none
    };
    std::vector<Observation> observations;
};

// The solved job: refined poses and points, by the same ids.
struct LocalBaResult {
    int frame = 0;                              // the job's frame
    std::vector<int> keyframe_ids;
    std::vector<Pose> poses;
    std::vector<bool> fixed;                    // fixed poses come back unchanged
    std::vector<int> point_ids;
    std::vector<Eigen::Vector3d> points;
    double seconds = 0.0;                       // solve time
    std::exception_ptr error;                   // set if solving threw (back end only)
};

// Solves a job with Ceres. Touches nothing but its arguments: safe on any thread.
LocalBaResult solveLocalBa(const LocalBaJob& job, const PinholeCamera& camera,
                           double depth_noise, int num_threads);

// True if a loop's measured relative pose agrees with odometry's prediction within a tolerance
// that grows with the path length between the two keyframes (the loop_* fields of params).
bool loopConsistentWithOdometry(const Pose& predicted, const Pose& measured,
                                double path_length_m, const VoParams& params);

// What happened inside track() for the last frame.
struct TrackStats {
    int matches = 0;
    int inliers = 0;
    bool success = false;
    bool rejected = false;                          // PnP succeeded, but the sanity check refused the estimate
    bool new_keyframe = false;

    // Only filled for frames that become keyframes
    int loop_candidate = -1;                        // id of the best older keyframe, -1 if none
    double loop_score = 0.0;                        // its BoW similarity score
    int loop_inliers = 0;                           // PnP inliers when verifying the candidate
    bool loop_accepted = false;                     // true if the loop edge was added
    bool loop_inconsistent = false;                 // PnP verified it, but it disagrees with odometry

    // Where the time went inside track(), in milliseconds (0 for stages that didn't run).
    double ms_orb = 0.0;                            // ORB detection
    double ms_match = 0.0;                          // matching against the current keyframe
    double ms_pnp = 0.0;                            // PnP + RANSAC
    double ms_keyframe = 0.0;                       // keyframe bookkeeping (graph, map points)
    double ms_loop_detect = 0.0;                    // BoW query + adding to the database
    double ms_loop_verify = 0.0;                    // matching + PnP against the loop candidate
    double ms_ba = 0.0;                             // local bundle adjustment (async: only the
                                                    // snapshot and applying a result)
    double ms_local_map = 0.0;                      // map reuse: local map, projection, matching,
                                                    // refinement (0 when off)

    // Map reuse (0 when off)
    int map_matches = 0;                            // B: local-map points matched in this frame
    int map_inliers = 0;                            // B: of those, PnP inliers
    bool map_refined = false;                       // B: the pose was refined on the local map
    int reused = 0;                                 // A: observations added to existing points

    // Local BA (async only; sync applies every result at once)
    int ba_applied_delay = -1;                      // a result was applied this frame: how many
                                                    // frames after its job was made, else -1
    bool ba_job_dropped = false;                    // this frame's job replaced one still waiting
};

// What became of each keypoint of the last frame, matched against the current keyframe.
enum class KeypointRole : std::uint8_t {
    Unmatched,   // no match in the keyframe (or no keyframe to match: first frame)
    Outlier,     // matched, but RANSAC/PnP rejected the match
    Inlier       // matched and consistent with the PnP pose
};

// The last frame's keypoints, for visualization. Pixel coordinates are raw (distorted), as
// detected in the raw image.
struct FrameKeypoints {
    std::vector<cv::Point2f> pixels;
    std::vector<KeypointRole> roles;   // one per pixel
};

// The same keypoints in an image resized by `scale`: pixel coordinates multiplied by scale.
FrameKeypoints scaled(const FrameKeypoints& keypoints, double scale);

// A map point, for visualization: where it is and where it was first seen.
struct MapPointView {
    Eigen::Vector3d position;   // world coordinates (VO frame: first camera = origin)
    int first_keyframe;         // the keyframe that created it
    cv::Point2f first_pixel;    // raw keypoint pixel in that keyframe's image
    int observations;           // how many keyframes saw it
};

// Size and connectivity of the local map. A point seen by one keyframe only gives
// bundle adjustment nothing to work with, so the observations per point matter.
struct MapStats {
    int points = 0;
    int observations = 0;      // summed over all points
    int points_3plus = 0;      // points seen by at least 3 keyframes
    int bad = 0;               // map reuse: points fused into another one (not counted above)
};

// An accepted loop-closure edge, as measured by PnP.
struct LoopRecord {
    int from;         // the older keyframe
    int to;           // the new keyframe
    int inliers;
    Pose measured;    // keyframe `to` seen from keyframe `from`
};

// Frame-to-keyframe visual odometry: estimates the camera pose of each new frame
// by matching it against the current keyframe. A new keyframe is chosen when the
// camera moved or rotated enough, or when there are too few inliers.
// Every keyframe is also stored in a pose graph for later optimization.
class VisualOdometry {
public:
    explicit VisualOdometry(PinholeCamera camera, VoParams params = {});
    // Stops the back-end thread (async BA), without applying what it still has.
    ~VisualOdometry();

    // Not copyable or movable: owns a thread (async BA) and the queues it uses.
    VisualOdometry(const VisualOdometry&) = delete;
    VisualOdometry& operator=(const VisualOdometry&) = delete;

    // Process the next frame (grayscale image + 16-bit TUM depth image).
    // static_mask (CV_8U): features only where it's non-zero (255 = static background,
    // 0 = e.g. a person). Empty = everywhere.
    // Returns the camera pose of this frame, relative to the first frame.
    Pose track(const cv::Mat& gray, const cv::Mat& depth, const cv::Mat& static_mask = cv::Mat());

    // Turns on loop-closure candidate search and loads the vocabulary.
    // Throws if the file doesn't exist.
    void enableLoopDetection(const std::string& vocabulary_path, LoopParams params = {});

    // One pose per tracked frame, rebuilt from the keyframe poses in the graph.
    // Equal to the poses track() returned until the graph is optimized.
    std::vector<Pose> trajectory() const { return trajectory(graph_); }

    // The same, but with the keyframe poses of another graph: a copy of graph() that was
    // optimized separately (e.g. to preview a loop correction without changing tracking).
    // Throws if the graph has fewer nodes than graph().
    std::vector<Pose> trajectory(const PoseGraph& graph) const;

    // Optimizes the pose graph (uses the loop edges). Chain edges are first re-measured from the
    // current poses, so poses refined by local BA aren't pulled back to the old PnP values.
    // Afterwards trajectory() returns the corrected poses. Call once, at the end.
    // Tracking state isn't updated. Calls finish() first.
    // Map reuse stage C (fuse_after_loops): then fuses duplicated points around each loop and
    // runs one BA over all keyframes.
    void optimize();

    // Async BA: waits for the job still waiting or being solved, applies its result, and stops
    // the back-end thread. Call after the last track(): until then the newest keyframes may not
    // be refined yet. No-op in sync mode and when called again. Rethrows a back-end error.
    void finish();

    // Getters
    int failures() const { return failures_; }
    int loopEdges() const { return loop_edges_; }
    int baRuns() const { return ba_runs_; }              // how many local BAs were solved and applied
    double baSeconds() const { return ba_seconds_; }     // their total solve time (s)
    int baJobsDropped() const { return ba_jobs_dropped_; }   // async: replaced by a newer job
    int baDelayFrames() const { return ba_delay_frames_; }   // async: summed result delays (frames)
    // Map reuse counters (0 when off)
    int reusedObservations() const { return reused_observations_; }   // A: added by guided matching
    int droppedObservations() const { return dropped_observations_; } // removed after BA (> max px)
    int refinedFrames() const { return refined_frames_; }             // B: poses refined
    int fusedPoints() const { return fused_points_; }                 // C: points merged
    double fullBaSeconds() const { return full_ba_seconds_; }         // C: the final BA
    int keyframes() const { return graph_.numNodes(); }
    const TrackStats& lastStats() const { return last_stats_; }
    const FrameKeypoints& lastKeypoints() const { return last_keypoints_; }
    const PoseGraph& graph() const { return graph_; }
    MapStats mapStats() const;
    std::vector<MapPointView> mapPoints() const;   // a copy of the map, read-only
    const std::vector<LoopRecord>& loops() const { return loops_; }

private:
    // Where a frame was tracked from: its keyframe, and its pose relative to that keyframe.
    struct FrameAnchor {
        int keyframe_id = 0;
        Pose relative = Pose::Identity();
    };

    // Everything stored per keyframe (index = graph id).
    struct Keyframe {
        FrameFeatures features;
        cv::Mat depth;
        std::vector<Eigen::Vector2d> undistorted;   // undistorted keypoint pixels (for BA)
        std::vector<int> map_point;                 // per keypoint: its map point id, or -1
        double path_length = 0.0;                   // meters travelled from keyframe 0 to here
    };

    // A 3D point and the keyframes that saw it.
    struct MapPoint {
        Eigen::Vector3d position;                          // world coordinates
        std::vector<std::pair<int, int>> observations;     // (keyframe id, keypoint index)
        // Map reuse only:
        cv::Mat descriptor;                                // representative ORB descriptor (its
                                                           // first observation's)
        bool bad = false;                                  // fused into another point: unused,
                                                           // but kept, so ids stay stable
        std::pair<int, int> origin{-1, -1};                // the creating observation (kept for
                                                           // the viewer even if fused away)
    };

    // Configuration
    PinholeCamera camera_;
    VoParams params_;

    // Current state
    Pose pose_ = Pose::Identity();                  // current camera pose (first frame = origin)
    int failures_ = 0;

    // Keyframes
    PoseGraph graph_;                               // all keyframes (nodes) and the motions between them (edges)
    std::unique_ptr<LoopDetector> loop_detector_;   // empty = loop detection off
    Pose keyframe_pose_ = Pose::Identity();         // world pose of the current keyframe
    bool has_keyframe_ = false;                     // false until the first frame has been seen
    std::vector<Keyframe> keyframes_;               // every keyframe's data, by graph id
    std::vector<MapPoint> map_points_;              // the local map, id = index
    int keyframe_id_ = 0;                           // the graph id of the current keyframe
    int loop_edges_ = 0;
    std::vector<LoopRecord> loops_;   // every accepted loop edge
    int ba_runs_ = 0;
    double ba_seconds_ = 0.0;
    int ba_jobs_dropped_ = 0;
    int ba_delay_frames_ = 0;
    CovisibilityGraph covisibility_;                // map reuse: shared points between keyframes
    int reused_observations_ = 0;
    int dropped_observations_ = 0;
    int refined_frames_ = 0;
    int fused_points_ = 0;
    double full_ba_seconds_ = 0.0;

    // Per-frame records
    TrackStats last_stats_;
    FrameKeypoints last_keypoints_;                 // read-only record, doesn't affect tracking
    std::vector<FrameAnchor> anchors_;

    // associations: (keypoint in the current keyframe, keypoint in the new one) for matches
    // that PnP accepted. They continue existing map points into the new keyframe.
    void setKeyframe(FrameFeatures&& features, const cv::Mat& depth,
                    const std::vector<std::pair<int, int>>& associations = {});

    // Bundle adjustment over the newest ba_window keyframes and the map points they see:
    // sync: makeBaJob, solveLocalBa, applyBaResult, here and now.
    // async: makeBaJob, and hand the job to the back end.
    void localBundleAdjust();
    // The snapshot: the window, its points and observations, copied. Empty if there's nothing
    // to adjust.
    std::optional<LocalBaJob> makeBaJob() const;
    // Writes the refined poses and points back, and moves the current pose with its keyframe.
    void applyBaResult(const LocalBaResult& result);
    // Async: applies a result if the back end has one ready; never waits.
    void applyReadyBaResult();

    // ---- Map reuse (only called when params_.reuse_map_points) ----
    // Point m gets an observation (keyframe kf, keypoint kp); keeps covisibility up to date.
    void addObservation(int m, int kf, int kp);
    // Removes point m's observation in keyframe kf (the keypoint loses its point).
    void removeObservation(int m, int kf);
    // The local map of keyframe `center`: the points of selectLocalKeyframes, each once, not
    // bad, none of `exclude`, at most local_map_max_points.
    std::vector<LocalMapPoint> localMap(int center, int num_recent,
                                        const std::vector<int>& exclude = {}) const;
    // A: guided matching of the local map into the new keyframe id (center: the keyframe it
    // was tracked from). Matched free keypoints become observations. Returns how many.
    int reuseLocalMap(int id, int center);
    // B: refines pose (this frame's, from PnP against the keyframe) on the local map.
    // Returns true if it was refined; inliers = the local-map PnP inliers.
    bool refineOnLocalMap(const FrameFeatures& current, int width, int height, Pose& pose,
                          int& inliers);
    // After BA: drops observations of these points that BA couldn't fit (> max_reprojection_px),
    // never a point's creating observation.
    void dropBadObservations(const std::vector<int>& point_ids);
    // C: merges point drop into keep.
    void fusePoints(int keep, int drop);
    // C: moves points with their keyframes (before -> after the pose graph), fuses duplicates
    // around each loop, then BA over all keyframes.
    void fuseAndAdjustAll(const std::vector<Pose>& before);

    // Async BA. Tracking thread and back end share only the two queues (they lock inside);
    // everything else in this class is used by the tracking thread only. Pointers: the queues
    // stay at their address even if the thread starts before this object is fully built.
    std::unique_ptr<BoundedQueue<LocalBaJob>> ba_jobs_;          // capacity 1, drop oldest
    std::unique_ptr<BoundedQueue<LocalBaResult>> ba_results_;    // capacity 1
    std::thread ba_thread_;                                      // the back end
};

}  // namespace rtvm
