#include "rtvm/planning.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <queue>
#include <utility>

#include <opencv2/imgproc.hpp>

namespace rtvm {

namespace {

constexpr double kSqrt2 = 1.4142135623730951;

bool isOpen(const cv::Mat& blocked, int x, int y) {
    return x >= 0 && y >= 0 && x < blocked.cols && y < blocked.rows &&
           blocked.at<unsigned char>(y, x) == 0;
}

// The 8 moves, straight ones first.
constexpr int kDx[8] = {1, -1, 0, 0, 1, 1, -1, -1};
constexpr int kDy[8] = {0, 0, 1, -1, 1, -1, 1, -1};

// Best-first search from start over unblocked cells. heuristic(x, y) = 0 gives Dijkstra.
// Stops when goal is popped (if given). Fills g (cost from start) and parent (cell index).
void search(const cv::Mat& blocked, Cell start, const Cell* goal,
            const std::function<double(int, int)>& heuristic, std::vector<double>& g,
            std::vector<int>& parent) {
    const int w = blocked.cols;
    const auto n = static_cast<std::size_t>(blocked.rows) * static_cast<std::size_t>(w);
    g.assign(n, std::numeric_limits<double>::infinity());
    parent.assign(n, -1);
    std::vector<bool> closed(n, false);

    using Entry = std::pair<double, int>;   // (f, cell index); smallest f first
    std::priority_queue<Entry, std::vector<Entry>, std::greater<>> open;
    const int s = start.y * w + start.x;
    g[static_cast<std::size_t>(s)] = 0.0;
    open.push({heuristic(start.x, start.y), s});

    while (!open.empty()) {
        const int idx = open.top().second;
        open.pop();
        if (closed[static_cast<std::size_t>(idx)]) continue;   // an outdated, longer entry
        closed[static_cast<std::size_t>(idx)] = true;
        const int x = idx % w, y = idx / w;
        if (goal && x == goal->x && y == goal->y) return;

        for (int k = 0; k < 8; ++k) {
            const int nx = x + kDx[k], ny = y + kDy[k];
            if (!isOpen(blocked, nx, ny)) continue;
            const bool diagonal = kDx[k] != 0 && kDy[k] != 0;
            // No corner cutting: both cells beside a diagonal step must be open.
            if (diagonal && (!isOpen(blocked, nx, y) || !isOpen(blocked, x, ny))) continue;
            const int nidx = ny * w + nx;
            const double cand = g[static_cast<std::size_t>(idx)] + (diagonal ? kSqrt2 : 1.0);
            if (cand < g[static_cast<std::size_t>(nidx)]) {
                g[static_cast<std::size_t>(nidx)] = cand;
                parent[static_cast<std::size_t>(nidx)] = idx;
                open.push({cand + heuristic(nx, ny), nidx});
            }
        }
    }
}

}  // namespace

cv::Mat blockedCells(const OccupancyGrid& grid) {
    cv::Mat blocked(grid.height(), grid.width(), CV_8UC1);
    for (int y = 0; y < grid.height(); ++y) {
        for (int x = 0; x < grid.width(); ++x) {
            blocked.at<unsigned char>(y, x) = grid.logOdds({x, y}) <= -0.1f ? 0 : 255;
        }
    }
    return blocked;
}

cv::Mat clearance(const cv::Mat& blocked) {
    // distanceTransform measures, for every nonzero pixel, the distance to the nearest zero
    // pixel; so feed it "open" (nonzero = open) and get each open cell's distance to the
    // nearest blocked one.
    const cv::Mat open = blocked == 0;
    cv::Mat dist;
    cv::distanceTransform(open, dist, cv::DIST_L2, cv::DIST_MASK_PRECISE);
    return dist;
}

cv::Mat inflate(const cv::Mat& blocked, double radius_cells) {
    cv::Mat inflated = blocked.clone();
    inflated.setTo(255, clearance(blocked) < radius_cells);
    return inflated;
}

std::optional<Bottleneck> widestPath(const cv::Mat& blocked, Cell start, Cell goal) {
    if (!isOpen(blocked, start.x, start.y) || !isOpen(blocked, goal.x, goal.y)) {
        return std::nullopt;
    }
    const cv::Mat dist = clearance(blocked);
    auto at = [&](int x, int y) { return static_cast<double>(dist.at<float>(y, x)); };
    const int w = blocked.cols;
    const auto n = static_cast<std::size_t>(blocked.rows) * static_cast<std::size_t>(w);
    // width[i]: the widest narrowest-point of any route found so far from start to cell i.
    // limit[i]: the cell that sets it on the best route to i (for "where is it narrowest").
    std::vector<double> width(n, -1.0);
    std::vector<int> parent(n, -1), limit(n, -1);
    const int s = start.y * w + start.x;
    width[static_cast<std::size_t>(s)] = at(start.x, start.y);
    limit[static_cast<std::size_t>(s)] = s;

    std::priority_queue<std::pair<double, int>> open;   // largest width first
    open.push({width[static_cast<std::size_t>(s)], s});
    while (!open.empty()) {
        const auto [wd, idx] = open.top();
        open.pop();
        if (wd < width[static_cast<std::size_t>(idx)]) continue;   // outdated entry
        const int x = idx % w, y = idx / w;
        if (x == goal.x && y == goal.y) break;
        for (int k = 0; k < 8; ++k) {
            const int nx = x + kDx[k], ny = y + kDy[k];
            if (!isOpen(blocked, nx, ny)) continue;
            double step = at(nx, ny);
            int step_limit = ny * w + nx;
            if (kDx[k] != 0 && kDy[k] != 0) {   // diagonal: the side cells must fit too
                if (!isOpen(blocked, nx, y) || !isOpen(blocked, x, ny)) continue;
                if (at(nx, y) < step) { step = at(nx, y); step_limit = y * w + nx; }
                if (at(x, ny) < step) { step = at(x, ny); step_limit = ny * w + x; }
            }
            const int nidx = ny * w + nx;
            const bool narrower_here = step < wd;
            const double cand = narrower_here ? step : wd;
            if (cand > width[static_cast<std::size_t>(nidx)]) {
                width[static_cast<std::size_t>(nidx)] = cand;
                parent[static_cast<std::size_t>(nidx)] = idx;
                limit[static_cast<std::size_t>(nidx)] =
                    narrower_here ? step_limit : limit[static_cast<std::size_t>(idx)];
                open.push({cand, nidx});
            }
        }
    }

    const int g = goal.y * w + goal.x;
    if (width[static_cast<std::size_t>(g)] < 0.0) return std::nullopt;
    Bottleneck b;
    b.clearance = width[static_cast<std::size_t>(g)];
    const int l = limit[static_cast<std::size_t>(g)];
    b.where = {l % w, l / w};
    for (int idx = g; idx != -1; idx = parent[static_cast<std::size_t>(idx)]) {
        b.route.push_back({idx % w, idx / w});
    }
    std::reverse(b.route.begin(), b.route.end());
    return b;
}

std::optional<std::vector<Cell>> planPath(const cv::Mat& blocked, Cell start, Cell goal) {
    if (!isOpen(blocked, start.x, start.y) || !isOpen(blocked, goal.x, goal.y)) {
        return std::nullopt;
    }
    // Octile distance: the exact cost of 8-connected moves with nothing in the way.
    auto octile = [&](int x, int y) {
        const int dx = std::abs(x - goal.x), dy = std::abs(y - goal.y);
        return (dx + dy) + (kSqrt2 - 2.0) * std::min(dx, dy);
    };
    std::vector<double> g;
    std::vector<int> parent;
    search(blocked, start, &goal, octile, g, parent);

    const int w = blocked.cols;
    int idx = goal.y * w + goal.x;
    if (std::isinf(g[static_cast<std::size_t>(idx)])) return std::nullopt;
    std::vector<Cell> path;
    for (; idx != -1; idx = parent[static_cast<std::size_t>(idx)]) {
        path.push_back({idx % w, idx / w});
    }
    std::reverse(path.begin(), path.end());
    return path;
}

double pathLength(const std::vector<Cell>& path) {
    double length = 0.0;
    for (std::size_t i = 1; i < path.size(); ++i) {
        const bool diagonal = path[i].x != path[i - 1].x && path[i].y != path[i - 1].y;
        length += diagonal ? kSqrt2 : 1.0;
    }
    return length;
}

std::optional<Cell> farthestReachable(const cv::Mat& blocked, Cell start) {
    if (!isOpen(blocked, start.x, start.y)) return std::nullopt;
    std::vector<double> g;
    std::vector<int> parent;
    search(blocked, start, nullptr, [](int, int) { return 0.0; }, g, parent);
    int best = start.y * blocked.cols + start.x;
    for (std::size_t i = 0; i < g.size(); ++i) {
        if (!std::isinf(g[i]) && g[i] > g[static_cast<std::size_t>(best)]) {
            best = static_cast<int>(i);
        }
    }
    return Cell{best % blocked.cols, best / blocked.cols};
}

std::optional<Cell> nearestFree(const cv::Mat& blocked, Cell c, int max_cells) {
    std::optional<Cell> best;
    int best_d2 = std::numeric_limits<int>::max();
    for (int dy = -max_cells; dy <= max_cells; ++dy) {
        for (int dx = -max_cells; dx <= max_cells; ++dx) {
            const int d2 = dx * dx + dy * dy;
            if (d2 > max_cells * max_cells || d2 >= best_d2) continue;
            if (!isOpen(blocked, c.x + dx, c.y + dy)) continue;
            best = Cell{c.x + dx, c.y + dy};
            best_d2 = d2;
        }
    }
    return best;
}

}  // namespace rtvm
