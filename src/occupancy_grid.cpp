#include "rtvm/occupancy_grid.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

#include <opencv2/imgproc.hpp>

#include "rtvm/segmentation.hpp"   // Pascal VOC class ids

namespace rtvm {

CellLabel labelForVocClass(std::uint8_t voc_class) {
    switch (voc_class) {
        case voc::kChair: return CellLabel::kChair;
        case voc::kDiningTable: return CellLabel::kTable;
        case voc::kPottedPlant: return CellLabel::kPlant;
        case voc::kSofa: return CellLabel::kSofa;
        case voc::kTvMonitor: return CellLabel::kMonitor;
        default: return CellLabel::kObstacle;
    }
}

std::string labelName(CellLabel label) {
    switch (label) {
        case CellLabel::kChair: return "chair";
        case CellLabel::kTable: return "table";
        case CellLabel::kPlant: return "plant";
        case CellLabel::kSofa: return "sofa";
        case CellLabel::kMonitor: return "monitor";
        case CellLabel::kObstacle: break;
    }
    return "obstacle";
}

cv::Vec3b labelColor(CellLabel label) {   // BGR
    switch (label) {
        case CellLabel::kChair: return {40, 40, 220};      // red
        case CellLabel::kTable: return {220, 120, 30};     // blue
        case CellLabel::kPlant: return {40, 170, 40};      // green
        case CellLabel::kSofa: return {200, 50, 200};      // magenta
        case CellLabel::kMonitor: return {0, 190, 250};    // amber
        case CellLabel::kObstacle: break;
    }
    return {0, 0, 0};                                      // black
}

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
    const std::size_t cells = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    log_odds_.assign(cells, 0.0f);
    votes_.assign(cells, {});
    max_height_.assign(cells, std::numeric_limits<float>::quiet_NaN());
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
    integrate(camera, points, std::vector<std::uint8_t>(points.size(), voc::kBackground), params);
}

void OccupancyGrid::integrate(const Eigen::Vector3d& camera,
                              const std::vector<Eigen::Vector3d>& points,
                              const std::vector<std::uint8_t>& classes,
                              const GridParams& params) {
    if (classes.size() != points.size()) {
        throw std::invalid_argument("OccupancyGrid::integrate: one class per point needed");
    }
    const std::optional<Cell> start = worldToCell(camera.x(), camera.y());
    if (!start) return;

    // Collect this frame's verdict per cell first, then apply each once (as OctoMap does):
    // - many rays crossing one cell in one frame are one observation, not hundreds;
    // - a cell an obstacle point hit is occupied in this frame even if other rays pass over it.
    //   Rays are projected to 2D, so a ray to the wall behind a desk "crosses" the desk's cell
    //   at 1.5 m height; without this rule those rays would erase the desk.
    enum : unsigned char { kNone = 0, kFree = 1, kOccupied = 2 };
    std::vector<unsigned char> verdict(log_odds_.size(), kNone);
    // This frame's obstacle points per cell and label; each hit cell then casts one vote.
    std::vector<std::array<std::uint16_t, kNumCellLabels>> frame_counts(log_odds_.size());
    auto mark = [&](Cell c, unsigned char v) {
        unsigned char& m = verdict[static_cast<std::size_t>(index(c))];
        m = std::max(m, v);   // occupied wins over free
    };

    for (std::size_t i = 0; i < points.size(); ++i) {
        if (classes[i] == voc::kPerson) continue;   // people move: not part of the map
        const Eigen::Vector3d& p = points[i];
        const double h = p.z();
        const bool obstacle = h >= params.h_min && h <= params.h_max;
        const bool on_floor = std::abs(h) < params.floor_band;
        const bool in_height_band = h >= params.h_min && h <= params.height_max;
        if (!obstacle && !on_floor && !in_height_band) continue;

        const std::optional<Cell> end = worldToCell(p.x(), p.y());
        if (!end) continue;

        if (in_height_band) {   // the 2.5D layer: raw height, independent of the log-odds
            float& top = max_height_[static_cast<std::size_t>(index(*end))];
            const auto hf = static_cast<float>(h);
            if (std::isnan(top) || hf > top) top = hf;
        }
        if (!obstacle && !on_floor) continue;   // above h_max: height layer only

        for (const Cell& c : traceLine(*start, *end)) mark(c, kFree);   // seen through
        mark(*end, obstacle ? kOccupied : kFree);

        if (obstacle) {
            std::uint16_t& n = frame_counts[static_cast<std::size_t>(index(*end))]
                                           [static_cast<std::size_t>(labelForVocClass(classes[i]))];
            if (n < std::numeric_limits<std::uint16_t>::max()) ++n;
        }
    }

    for (std::size_t i = 0; i < verdict.size(); ++i) {
        if (verdict[i] == kNone) continue;
        const float delta = verdict[i] == kOccupied ? params.l_occ : params.l_free;
        log_odds_[i] = std::clamp(log_odds_[i] + delta, -kMaxLogOdds, kMaxLogOdds);

        // One label vote per cell per frame: for the label most of this frame's points in the
        // cell had (ties go to the lower index, so to "none" first). A blurry frame that
        // misreads a patch then counts once, not once per sampled pixel.
        const auto& counts = frame_counts[i];
        const auto top = std::max_element(counts.begin(), counts.end());
        if (*top == 0) continue;   // no obstacle point in this cell this frame
        std::uint16_t& v = votes_[i][static_cast<std::size_t>(top - counts.begin())];
        if (v < std::numeric_limits<std::uint16_t>::max()) ++v;
    }
}

const std::array<std::uint16_t, kNumCellLabels>& OccupancyGrid::votes(Cell cell) const {
    return votes_[static_cast<std::size_t>(index(cell))];
}

std::optional<CellLabel> OccupancyGrid::label(Cell cell, const GridParams& params) const {
    if (logOdds(cell) < 0.1f) return std::nullopt;   // not occupied

    const auto& v = votes(cell);
    // The furniture label with the most votes, and the most any other furniture label has.
    std::size_t best = 1;
    for (std::size_t k = 2; k < v.size(); ++k) {
        if (v[k] > v[best]) best = k;
    }
    int runner_up = 0;
    for (std::size_t k = 1; k < v.size(); ++k) {
        if (k != best) runner_up = std::max(runner_up, static_cast<int>(v[k]));
    }
    const long best_votes = v[best];
    const long all_votes = std::accumulate(v.begin(), v.end(), 0L);

    // Enough frames, a large enough share of all votes ("none" included, so a wall seen 40
    // times as background and 3 times as chair stays a wall), and no tie with another class.
    // best / all >= num / den, compared as best * den >= num * all: exact, no rounding.
    if (best_votes >= params.min_label_votes &&
        best_votes * params.label_share_den >= params.label_share_num * all_votes &&
        best_votes > runner_up) {
        return static_cast<CellLabel>(best);
    }
    return CellLabel::kObstacle;
}

cv::Mat OccupancyGrid::toLabelImage(const GridParams& params) const {
    cv::Mat image(height_, width_, CV_8UC3);
    for (int y = 0; y < height_; ++y) {
        auto* row = image.ptr<cv::Vec3b>(height_ - 1 - y);   // flip: +y up
        for (int x = 0; x < width_; ++x) {
            const Cell c{x, y};
            const float l = logOdds(c);
            if (std::abs(l) < 0.1f) {
                row[x] = {128, 128, 128};
            } else if (l < 0.0f) {
                row[x] = {255, 255, 255};
            } else {
                row[x] = labelColor(*label(c, params));
            }
        }
    }
    return image;
}

std::optional<float> OccupancyGrid::maxHeight(Cell cell) const {
    const float h = max_height_[static_cast<std::size_t>(index(cell))];
    if (std::isnan(h)) return std::nullopt;
    return h;
}

cv::Mat OccupancyGrid::toHeightImage(float max_display) const {
    // Heights as 0-255, then one colormap call; gray and white are painted over afterwards.
    cv::Mat scaled(height_, width_, CV_8UC1, cv::Scalar(0));
    cv::Mat has_color(height_, width_, CV_8UC1, cv::Scalar(0));
    cv::Mat is_free(height_, width_, CV_8UC1, cv::Scalar(0));
    for (int y = 0; y < height_; ++y) {
        const int row = height_ - 1 - y;   // flip: +y up
        for (int x = 0; x < width_; ++x) {
            const Cell c{x, y};
            const float l = logOdds(c);
            if (l <= -0.1f) {
                is_free.at<unsigned char>(row, x) = 255;
                continue;
            }
            if (l < 0.1f) continue;   // unknown stays gray even with a height (seen via a door)
            const std::optional<float> h = maxHeight(c);
            if (!h) continue;
            const float t = std::clamp(*h / max_display, 0.0f, 1.0f);
            scaled.at<unsigned char>(row, x) = static_cast<unsigned char>(std::lround(255.0f * t));
            has_color.at<unsigned char>(row, x) = 255;
        }
    }
    cv::Mat image;
    cv::applyColorMap(scaled, image, cv::COLORMAP_VIRIDIS);
    image.setTo(cv::Scalar(128, 128, 128), has_color == 0);
    image.setTo(cv::Scalar(255, 255, 255), is_free);
    return image;
}

cv::Mat OccupancyGrid::toHeightMillimeters() const {
    cv::Mat image(height_, width_, CV_16UC1, cv::Scalar(0));
    for (int y = 0; y < height_; ++y) {
        auto* row = image.ptr<std::uint16_t>(height_ - 1 - y);   // flip: +y up
        for (int x = 0; x < width_; ++x) {
            if (const std::optional<float> h = maxHeight({x, y})) {
                const long mm = std::lround(static_cast<double>(*h) * 1000.0);
                row[x] = static_cast<std::uint16_t>(std::clamp(mm, 1L, 65535L));   // 0 = none
            }
        }
    }
    return image;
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

namespace {

enum class CellState { kUnknown, kFree, kOccupied };

CellState stateOf(const OccupancyGrid& grid, Cell c) {
    const float l = grid.logOdds(c);
    if (l >= 0.1f) return CellState::kOccupied;
    if (l <= -0.1f) return CellState::kFree;
    return CellState::kUnknown;
}

void checkSameGrid(const OccupancyGrid& a, const OccupancyGrid& b) {
    if (a.width() != b.width() || a.height() != b.height() ||
        a.resolution() != b.resolution() || a.origin() != b.origin()) {
        throw std::invalid_argument("compareGrids: the grids differ in size, origin or resolution");
    }
}

double ratio(double num, double den) {
    return den > 0.0 ? num / den : std::numeric_limits<double>::quiet_NaN();
}

// Whether any cell within tol cells of c (Chebyshev distance) is occupied in grid.
bool occupiedNear(const OccupancyGrid& grid, Cell c, int tol) {
    for (int dy = -tol; dy <= tol; ++dy) {
        for (int dx = -tol; dx <= tol; ++dx) {
            const Cell n{c.x + dx, c.y + dy};
            if (n.x < 0 || n.y < 0 || n.x >= grid.width() || n.y >= grid.height()) continue;
            if (stateOf(grid, n) == CellState::kOccupied) return true;
        }
    }
    return false;
}

}  // namespace

GridComparison compareGrids(const OccupancyGrid& reference, const OccupancyGrid& other,
                            int tolerance_cells, const GridParams& params) {
    checkSameGrid(reference, other);
    GridComparison r;
    int matched_other = 0, matched_reference = 0;
    std::vector<double> height_diffs;

    for (int y = 0; y < reference.height(); ++y) {
        for (int x = 0; x < reference.width(); ++x) {
            const Cell c{x, y};
            const CellState a = stateOf(reference, c);
            const CellState b = stateOf(other, c);
            const bool occ_a = a == CellState::kOccupied, occ_b = b == CellState::kOccupied;
            const bool free_a = a == CellState::kFree, free_b = b == CellState::kFree;

            r.occupied_reference += occ_a;
            r.occupied_other += occ_b;
            r.occupied_both += occ_a && occ_b;
            r.free_both += free_a && free_b;
            r.free_either += free_a || free_b;
            if (occ_a && occupiedNear(other, c, tolerance_cells)) ++matched_reference;
            if (occ_b && occupiedNear(reference, c, tolerance_cells)) ++matched_other;

            if (occ_a && occ_b) {
                const auto la = reference.label(c, params), lb = other.label(c, params);
                if (la && lb && *la != CellLabel::kObstacle && *lb != CellLabel::kObstacle) {
                    ++r.labeled_both;
                    r.labels_agree += *la == *lb;
                }
                const auto ha = reference.maxHeight(c), hb = other.maxHeight(c);
                if (ha && hb) height_diffs.push_back(std::abs(static_cast<double>(*ha - *hb)));
            }
        }
    }

    r.occupied_iou =
        ratio(r.occupied_both, r.occupied_reference + r.occupied_other - r.occupied_both);
    r.free_iou = ratio(r.free_both, r.free_either);
    r.precision = ratio(matched_other, r.occupied_other);
    r.recall = ratio(matched_reference, r.occupied_reference);
    r.tolerant_iou =
        ratio(r.precision * r.recall, r.precision + r.recall - r.precision * r.recall);
    r.label_agreement = ratio(r.labels_agree, r.labeled_both);
    r.height_cells = static_cast<int>(height_diffs.size());
    if (!height_diffs.empty()) {
        auto mid = height_diffs.begin() + static_cast<std::ptrdiff_t>(height_diffs.size() / 2);
        std::nth_element(height_diffs.begin(), mid, height_diffs.end());
        r.median_height_diff = *mid;   // upper median for an even count: fine for a summary
    } else {
        r.median_height_diff = std::numeric_limits<double>::quiet_NaN();
    }
    return r;
}

cv::Mat comparisonImage(const OccupancyGrid& reference, const OccupancyGrid& other) {
    checkSameGrid(reference, other);
    cv::Mat image(reference.height(), reference.width(), CV_8UC3);
    for (int y = 0; y < reference.height(); ++y) {
        auto* row = image.ptr<cv::Vec3b>(reference.height() - 1 - y);   // flip: +y up
        for (int x = 0; x < reference.width(); ++x) {
            const CellState a = stateOf(reference, {x, y});
            const CellState b = stateOf(other, {x, y});
            if (a == CellState::kOccupied && b == CellState::kOccupied) row[x] = {0, 0, 0};
            else if (a == CellState::kOccupied) row[x] = {40, 40, 220};    // reference only: red
            else if (b == CellState::kOccupied) row[x] = {220, 120, 30};   // other only: blue
            else if (a == CellState::kFree && b == CellState::kFree) row[x] = {255, 255, 255};
            else row[x] = {128, 128, 128};
        }
    }
    return image;
}

}  // namespace rtvm
