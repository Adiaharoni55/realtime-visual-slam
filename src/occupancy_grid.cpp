#include "rtvm/occupancy_grid.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace rtvm {

std::vector<Cell> traceLine(Cell a, Cell b) {
    // Bresenham for all octants: step along x and/or y, keeping err = how far the line is from
    // the current cell, scaled so that only integers are needed.
    const int dx = std::abs(b.x - a.x);
    const int dy = -std::abs(b.y - a.y);
    const int sx = a.x < b.x ? 1 : -1;
    const int sy = a.y < b.y ? 1 : -1;
    int err = dx + dy;

    std::vector<Cell> cells;
    cells.reserve(static_cast<std::size_t>(std::max(dx, -dy)));
    Cell c = a;
    while (c != b) {
        cells.push_back(c);
        const int e2 = 2 * err;
        if (e2 >= dy) {   // step in x
            err += dy;
            c.x += sx;
        }
        if (e2 <= dx) {   // step in y
            err += dx;
            c.y += sy;
        }
    }
    return cells;
}

OccupancyGrid::OccupancyGrid(double resolution, Eigen::Vector2d origin, int width, int height)
    : resolution_(resolution), origin_(origin), width_(width), height_(height) {
    if (resolution <= 0.0 || width <= 0 || height <= 0) {
        throw std::invalid_argument("OccupancyGrid: resolution and size must be positive");
    }
    log_odds_.assign(static_cast<std::size_t>(width) * static_cast<std::size_t>(height), 0.0f);
}

OccupancyGrid OccupancyGrid::covering(const std::vector<Eigen::Vector3d>& points,
                                      double resolution, double margin) {
    if (points.empty()) throw std::invalid_argument("OccupancyGrid::covering: no points");
    Eigen::Vector2d lo = Eigen::Vector2d::Constant(std::numeric_limits<double>::max());
    Eigen::Vector2d hi = Eigen::Vector2d::Constant(std::numeric_limits<double>::lowest());
    for (const Eigen::Vector3d& p : points) {
        lo = lo.cwiseMin(p.head<2>());
        hi = hi.cwiseMax(p.head<2>());
    }
    const Eigen::Vector2d origin = lo - Eigen::Vector2d::Constant(margin);
    const Eigen::Vector2d size = hi - lo + Eigen::Vector2d::Constant(2.0 * margin);
    // +1: a point exactly on the far edge still gets a cell.
    const int width = static_cast<int>(std::ceil(size.x() / resolution)) + 1;
    const int height = static_cast<int>(std::ceil(size.y() / resolution)) + 1;
    return OccupancyGrid(resolution, origin, width, height);
}

std::optional<Cell> OccupancyGrid::worldToCell(double x, double y) const {
    const double fx = std::floor((x - origin_.x()) / resolution_);
    const double fy = std::floor((y - origin_.y()) / resolution_);
    // Compare as doubles first: casting a huge or NaN value to int is undefined behavior.
    if (!(fx >= 0.0 && fx < width_ && fy >= 0.0 && fy < height_)) return std::nullopt;
    return Cell{static_cast<int>(fx), static_cast<int>(fy)};
}

int OccupancyGrid::index(Cell cell) const {
    if (cell.x < 0 || cell.x >= width_ || cell.y < 0 || cell.y >= height_) {
        throw std::out_of_range("OccupancyGrid: cell (" + std::to_string(cell.x) + ", " +
                                std::to_string(cell.y) + ") is outside the grid");
    }
    return cell.y * width_ + cell.x;
}

void OccupancyGrid::update(Cell cell, float delta) {
    float& l = log_odds_[static_cast<std::size_t>(index(cell))];
    l = std::clamp(l + delta, -kMaxLogOdds, kMaxLogOdds);
}

float OccupancyGrid::logOdds(Cell cell) const {
    return log_odds_[static_cast<std::size_t>(index(cell))];
}

double OccupancyGrid::probability(Cell cell) const {
    return 1.0 - 1.0 / (1.0 + std::exp(static_cast<double>(logOdds(cell))));
}

void OccupancyGrid::integrate(const Eigen::Vector3d& camera,
                              const std::vector<Eigen::Vector3d>& points,
                              const GridParams& params) {
    const std::optional<Cell> start = worldToCell(camera.x(), camera.y());
    if (!start) return;

    // Collect this frame's verdict per cell first, then apply each once (as OctoMap does):
    // - many rays crossing one cell in one frame are one observation, not hundreds;
    // - a cell an obstacle point hit is occupied in this frame even if other rays pass over it.
    //   Rays are projected to 2D, so a ray to the wall behind a desk "crosses" the desk's cell
    //   at 1.5 m height; without this rule those rays would erase the desk.
    enum : unsigned char { kNone = 0, kFree = 1, kOccupied = 2 };
    std::vector<unsigned char> verdict(log_odds_.size(), kNone);
    auto mark = [&](Cell c, unsigned char v) {
        unsigned char& m = verdict[static_cast<std::size_t>(index(c))];
        m = std::max(m, v);   // occupied wins over free
    };

    for (const Eigen::Vector3d& p : points) {
        const double h = p.z();
        const bool obstacle = h >= params.h_min && h <= params.h_max;
        const bool on_floor = std::abs(h) < params.floor_band;
        if (!obstacle && !on_floor) continue;

        const std::optional<Cell> end = worldToCell(p.x(), p.y());
        if (!end) continue;

        for (const Cell& c : traceLine(*start, *end)) mark(c, kFree);   // seen through
        mark(*end, obstacle ? kOccupied : kFree);
    }

    for (std::size_t i = 0; i < verdict.size(); ++i) {
        if (verdict[i] == kNone) continue;
        const float delta = verdict[i] == kOccupied ? params.l_occ : params.l_free;
        log_odds_[i] = std::clamp(log_odds_[i] + delta, -kMaxLogOdds, kMaxLogOdds);
    }
}

cv::Mat OccupancyGrid::toImage() const {
    cv::Mat image(height_, width_, CV_8UC1);
    for (int y = 0; y < height_; ++y) {
        // Image rows grow downward, so flip: the grid's top row (largest y) is image row 0.
        auto* row = image.ptr<unsigned char>(height_ - 1 - y);
        for (int x = 0; x < width_; ++x) {
            const Cell c{x, y};
            if (std::abs(logOdds(c)) < 0.1f) {
                row[x] = 128;
            } else {
                row[x] = static_cast<unsigned char>(std::lround(255.0 * (1.0 - probability(c))));
            }
        }
    }
    return image;
}

}  // namespace rtvm
