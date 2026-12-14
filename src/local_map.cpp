#include "rtvm/local_map.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace rtvm {

void CovisibilityGraph::addKeyframe(int id) {
    if (id < 0) throw std::invalid_argument("CovisibilityGraph: negative keyframe id");
    if (id >= numKeyframes()) weights_.resize(static_cast<std::size_t>(id) + 1);
}

void CovisibilityGraph::change(int a, int b, int delta) {
    std::vector<std::pair<int, int>>& list = weights_.at(static_cast<std::size_t>(a));
    for (auto it = list.begin(); it != list.end(); ++it) {
        if (it->first == b) {
            it->second += delta;
            if (it->second <= 0) list.erase(it);   // no shared point left: no edge
            return;
        }
    }
    if (delta > 0) list.emplace_back(b, delta);
}

void CovisibilityGraph::addObservation(int kf, const std::vector<int>& others) {
    addKeyframe(kf);
    for (int o : others) {
        if (o == kf) continue;   // a point has at most one observation per keyframe
        addKeyframe(o);
        change(kf, o, +1);
        change(o, kf, +1);
    }
}

void CovisibilityGraph::removeObservation(int kf, const std::vector<int>& others) {
    for (int o : others) {
        if (o == kf || kf >= numKeyframes() || o >= numKeyframes()) continue;
        change(kf, o, -1);
        change(o, kf, -1);
    }
}

int CovisibilityGraph::weight(int a, int b) const {
    if (a < 0 || a >= numKeyframes()) return 0;
    for (const auto& [other, w] : weights_[static_cast<std::size_t>(a)]) {
        if (other == b) return w;
    }
    return 0;
}

std::vector<std::pair<int, int>> CovisibilityGraph::covisibleKeyframes(int kf,
                                                                       int min_shared) const {
    std::vector<std::pair<int, int>> result;
    if (kf < 0 || kf >= numKeyframes()) return result;
    for (const auto& [other, w] : weights_[static_cast<std::size_t>(kf)]) {
        if (w >= min_shared) result.emplace_back(other, w);
    }
    std::sort(result.begin(), result.end(), [](const auto& a, const auto& b) {
        return a.second != b.second ? a.second > b.second : a.first < b.first;
    });
    return result;
}

std::vector<int> selectLocalKeyframes(const CovisibilityGraph& covisibility, int current,
                                      int num_covisible, int num_recent, int num_keyframes) {
    std::vector<int> result;
    auto add = [&](int id) {
        if (id < 0 || id >= num_keyframes) return;
        if (std::find(result.begin(), result.end(), id) == result.end()) result.push_back(id);
    };
    add(current);
    const auto covisible = covisibility.covisibleKeyframes(current);
    for (int i = 0; i < num_covisible && i < static_cast<int>(covisible.size()); ++i) {
        add(covisible[static_cast<std::size_t>(i)].first);
    }
    for (int id = num_keyframes - 1; id >= 0 && id >= num_keyframes - num_recent; --id) add(id);
    return result;
}

std::vector<int> selectBaWindow(const CovisibilityGraph& covisibility, int num_covisible,
                                int num_recent, int num_keyframes) {
    std::vector<int> window = selectLocalKeyframes(covisibility, num_keyframes - 1, num_covisible,
                                                   num_recent, num_keyframes);
    window.erase(std::remove_if(window.begin(), window.end(), [](int id) { return id < 2; }),
                 window.end());
    std::sort(window.begin(), window.end());
    return window;
}

std::vector<ProjectedPoint> projectMapPoints(const std::vector<LocalMapPoint>& points,
                                             const Pose& camera_pose, const PinholeCamera& camera,
                                             int width, int height, double min_depth) {
    const Pose world_to_camera = camera_pose.inverse();
    std::vector<ProjectedPoint> result;
    result.reserve(points.size());
    for (int i = 0; i < static_cast<int>(points.size()); ++i) {
        const Eigen::Vector3d X = world_to_camera * points[static_cast<std::size_t>(i)].position;
        if (X.z() <= min_depth) continue;   // behind (or too close to) the camera
        const Eigen::Vector2d px = camera.project(X);
        if (px.x() < 0.0 || px.y() < 0.0 || px.x() >= width || px.y() >= height) continue;
        result.push_back({i, px, X.z()});
    }
    return result;
}

std::vector<ProjectionMatch> matchByProjection(const std::vector<ProjectedPoint>& projected,
                                               const std::vector<LocalMapPoint>& points,
                                               const std::vector<Eigen::Vector2d>& keypoints,
                                               const cv::Mat& descriptors,
                                               const ProjectionMatchParams& params,
                                               const std::vector<bool>& skip_keypoint) {
    std::vector<ProjectionMatch> result;
    if (keypoints.empty() || projected.empty()) return result;
    if (descriptors.rows != static_cast<int>(keypoints.size())) {
        throw std::invalid_argument("matchByProjection: one descriptor row per keypoint needed");
    }

    // Grid of keypoints: each cell lists the keypoints inside it, so a projection only looks at
    // the few cells its search window touches.
    double max_x = 0.0, max_y = 0.0;
    for (const Eigen::Vector2d& k : keypoints) {
        max_x = std::max(max_x, k.x());
        max_y = std::max(max_y, k.y());
    }
    const double cell = params.cell_size;
    const int cols = static_cast<int>(max_x / cell) + 1;
    const int rows = static_cast<int>(max_y / cell) + 1;
    std::vector<std::vector<int>> grid(static_cast<std::size_t>(cols * rows));
    for (int k = 0; k < static_cast<int>(keypoints.size()); ++k) {
        if (!skip_keypoint.empty() && skip_keypoint[static_cast<std::size_t>(k)]) continue;
        const Eigen::Vector2d& p = keypoints[static_cast<std::size_t>(k)];
        if (p.x() < 0.0 || p.y() < 0.0) continue;   // undistortion can push a corner outside
        const int cx = static_cast<int>(p.x() / cell);
        const int cy = static_cast<int>(p.y() / cell);
        grid[static_cast<std::size_t>(cy * cols + cx)].push_back(k);
    }

    // For each projection: the best and second-best keypoint inside the window.
    const double r2 = params.radius * params.radius;
    std::vector<ProjectionMatch> candidates;
    for (const ProjectedPoint& pp : projected) {
        const cv::Mat& d = points[static_cast<std::size_t>(pp.index)].descriptor;
        const int x0 = std::max(0, static_cast<int>((pp.pixel.x() - params.radius) / cell));
        const int x1 = std::min(cols - 1, static_cast<int>((pp.pixel.x() + params.radius) / cell));
        const int y0 = std::max(0, static_cast<int>((pp.pixel.y() - params.radius) / cell));
        const int y1 = std::min(rows - 1, static_cast<int>((pp.pixel.y() + params.radius) / cell));
        int best = std::numeric_limits<int>::max(), second = std::numeric_limits<int>::max();
        int best_k = -1;
        for (int cy = y0; cy <= y1; ++cy) {
            for (int cx = x0; cx <= x1; ++cx) {
                for (int k : grid[static_cast<std::size_t>(cy * cols + cx)]) {
                    if ((keypoints[static_cast<std::size_t>(k)] - pp.pixel).squaredNorm() > r2) {
                        continue;
                    }
                    const int dist =
                        static_cast<int>(cv::norm(d, descriptors.row(k), cv::NORM_HAMMING));
                    if (dist < best) {
                        second = best;
                        best = dist;
                        best_k = k;
                    } else if (dist < second) {
                        second = dist;
                    }
                }
            }
        }
        if (best_k < 0 || best >= params.max_distance) continue;
        if (second != std::numeric_limits<int>::max() && best >= params.ratio * second) continue;
        candidates.push_back({pp.index, best_k, best});
    }

    // A keypoint wanted by several points keeps only the closest (ties: lower point index).
    // Each point was already given at most one keypoint above.
    std::sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
        if (a.keypoint != b.keypoint) return a.keypoint < b.keypoint;
        if (a.distance != b.distance) return a.distance < b.distance;
        return a.point < b.point;
    });
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        if (i == 0 || candidates[i].keypoint != candidates[i - 1].keypoint) {
            result.push_back(candidates[i]);
        }
    }
    return result;
}

}  // namespace rtvm
