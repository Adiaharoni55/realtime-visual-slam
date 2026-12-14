#pragma once

#include <utility>
#include <vector>

#include <Eigen/Core>
#include <opencv2/core.hpp>

#include "rtvm/camera.hpp"
#include "rtvm/pose.hpp"

// Tracking against the local map (map-point reuse): which keyframes and points are "near" the
// current one, where those points land in a new image, and which keypoints they are.
namespace rtvm {

// Covisibility: two keyframes are covisible if they observe the same map points; the number of
// shared points is the weight of the edge between them.
class CovisibilityGraph {
public:
    // Makes room for keyframe ids up to id (keyframes are added in id order).
    void addKeyframe(int id);

    // A map point that is already seen by `others` got a new observation in keyframe kf:
    // the edge between kf and each of them gets one more shared point.
    void addObservation(int kf, const std::vector<int>& others);

    // The opposite: an observation in kf of a point also seen by `others` was removed.
    void removeObservation(int kf, const std::vector<int>& others);

    // Number of map points keyframes a and b share (0 if none).
    int weight(int a, int b) const;

    // The keyframes sharing at least min_shared points with kf: (id, weight), most shared
    // first (ties: lower id first, so the order is the same on every run).
    std::vector<std::pair<int, int>> covisibleKeyframes(int kf, int min_shared = 1) const;

    int numKeyframes() const { return static_cast<int>(weights_.size()); }

private:
    void change(int a, int b, int delta);
    // weights_[a]: (other keyframe, shared points), unsorted, one entry per neighbor.
    std::vector<std::vector<std::pair<int, int>>> weights_;
};

// The keyframes whose map points make up the local map of keyframe `current`: current first,
// then its num_covisible most covisible keyframes, then the num_recent newest keyframes
// (ids below num_keyframes), each id once.
std::vector<int> selectLocalKeyframes(const CovisibilityGraph& covisibility, int current,
                                      int num_covisible, int num_recent, int num_keyframes);

// The keyframes local BA may move: the newest one (num_keyframes - 1), its num_covisible most
// covisible keyframes, and the num_recent newest ones. Sorted ascending, each id once.
// Keyframes 0 and 1 are never in it: they hold the map's frame and scale.
std::vector<int> selectBaWindow(const CovisibilityGraph& covisibility, int num_covisible,
                                int num_recent, int num_keyframes);

// A map point offered for matching: position (world) and its representative ORB descriptor.
struct LocalMapPoint {
    int id;                      // map point id (returned in the matches)
    Eigen::Vector3d position;    // world coordinates
    cv::Mat descriptor;          // 1x32 CV_8U
};

// Where a local map point lands in an image.
struct ProjectedPoint {
    int index;                   // into the local map points given to projectMapPoints
    Eigen::Vector2d pixel;       // undistorted pixel
    double depth;                // z in the camera (m)
};

// Projects the points into a camera at camera_pose (camera -> world). Skips points behind the
// camera (z <= min_depth) and points outside the width x height image.
std::vector<ProjectedPoint> projectMapPoints(const std::vector<LocalMapPoint>& points,
                                             const Pose& camera_pose, const PinholeCamera& camera,
                                             int width, int height, double min_depth = 0.1);

// Guided matching tuning.
struct ProjectionMatchParams {
    double radius = 8.0;         // pixels around the projection to search
    int max_distance = 50;       // Hamming distance a match must be below
    double ratio = 0.8;          // best < ratio * second best (if there is a second)
    double cell_size = 32.0;     // keypoint grid cell (pixels)
};

// One projection match: local map point index -> keypoint index.
struct ProjectionMatch {
    int point;                   // index into the local map points
    int keypoint;                // index into the keypoints
    int distance;                // Hamming distance
};

// Matches projected map points to keypoints: each projection is compared only with keypoints
// within params.radius (found through a grid of cells), the best is kept if it's good enough and
// clearly better than the second best. Each keypoint gets at most one point (the one with the
// smallest distance; ties: the lower point index) and each point at most one keypoint.
// keypoints: undistorted pixels; descriptors: one row per keypoint.
// skip_keypoint (optional, one per keypoint): true = don't match this keypoint.
std::vector<ProjectionMatch> matchByProjection(const std::vector<ProjectedPoint>& projected,
                                               const std::vector<LocalMapPoint>& points,
                                               const std::vector<Eigen::Vector2d>& keypoints,
                                               const cv::Mat& descriptors,
                                               const ProjectionMatchParams& params = {},
                                               const std::vector<bool>& skip_keypoint = {});

}  // namespace rtvm
