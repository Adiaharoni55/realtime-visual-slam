#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <opencv2/core.hpp>

namespace rtvm {

// A grid cell: column x, row y (y grows with the floor's +y).
struct Cell {
    int x = 0;
    int y = 0;
};
inline bool operator==(const Cell& a, const Cell& b) { return a.x == b.x && a.y == b.y; }
inline bool operator!=(const Cell& a, const Cell& b) { return !(a == b); }

// The cells on the straight line from a to b (Bresenham), starting with a and without b.
// Neighboring cells touch at least at a corner (8-connected); a == b gives an empty list.
std::vector<Cell> traceLine(Cell a, Cell b);

// What an occupied cell is, from the segmentation votes of the points that hit it.
enum class CellLabel : std::uint8_t {
    kObstacle = 0,   // occupied, but no furniture class won ("unlabeled obstacle")
    kChair,
    kTable,          // VOC "dining table"; desks get it too
    kPlant,
    kSofa,
    kMonitor,        // VOC "tv/monitor"
};
constexpr int kNumCellLabels = 6;

// The furniture label for a Pascal VOC class; kObstacle for every other class.
CellLabel labelForVocClass(std::uint8_t voc_class);
// A short name ("chair", "table", ...) and the color used in label images (BGR).
std::string labelName(CellLabel label);
cv::Vec3b labelColor(CellLabel label);

// How one depth point changes the grid. Heights are above the floor, in meters.
struct GridParams {
    double h_min = 0.10;          // obstacle band: a point this high...
    double h_max = 1.80;          // ...up to this high blocks the robot (walking robot for now)
    double floor_band = 0.05;     // |height| below this: the point is on the floor
    float l_occ = 0.85f;          // log-odds added to the cell an obstacle point hits
    float l_free = -0.4f;         // log-odds added to each cell a ray passes (weaker on purpose:
                                  // one ray grazing an edge shouldn't erase a wall)
    // Height layer (2.5D): a point between h_min and height_max (not on a person) raises its
    // cell's max height. Higher than h_max so walls show their real height; points above h_max
    // still don't touch occupancy or votes. Only a separate layer: no occupancy decision uses it.
    double height_max = 3.0;
    // Labels. Votes count frames (one per cell per frame, see integrate). A furniture label
    // needs votes from min_label_votes frames, at least label_share_num / label_share_den of
    // all the cell's votes ("none" included), and strictly more votes than any other furniture
    // class. The share is an integer fraction so the comparison is exact.
    int min_label_votes = 3;
    int label_share_num = 1;      // 1/3, measured on fr1/room (failure analysis, section 10): a strict
    int label_share_den = 3;      // majority drops real monitors whose cells hold desk points
};

// A top-down occupancy grid in floor coordinates. Each cell holds the log-odds that it is
// occupied: 0 = unknown, > 0 = occupied, < 0 = free. Evidence adds up (binary Bayes filter).
class OccupancyGrid {
public:
    // Log-odds are clamped to [-kMaxLogOdds, kMaxLogOdds] so a cell can still change its mind.
    static constexpr float kMaxLogOdds = 5.0f;

    // A grid of width x height cells of resolution meters; origin = the (x, y) of cell (0, 0)'s
    // lower-left corner. All cells start unknown.
    OccupancyGrid(double resolution, Eigen::Vector2d origin, int width, int height);

    // The smallest grid that holds the (x, y) of all points, plus margin meters on every side.
    // Throws std::invalid_argument if points is empty.
    static OccupancyGrid covering(const std::vector<Eigen::Vector3d>& points,
                                  double resolution = 0.05, double margin = 0.5);

    // The cell containing floor position (x, y), or nothing if it lies outside the grid.
    std::optional<Cell> worldToCell(double x, double y) const;

    // Adds delta to the cell's log-odds, clamped to [-kMaxLogOdds, kMaxLogOdds].
    // Throws std::out_of_range for a cell outside the grid (also logOdds, probability).
    void update(Cell cell, float delta);
    float logOdds(Cell cell) const;
    // P(occupied) = 1 - 1 / (1 + e^l): 0.5 for unknown.
    double probability(Cell cell) const;

    // Adds one frame's evidence. camera and points are in floor coordinates (z = height).
    // Obstacle points (h_min <= z <= h_max): cells along the ray are seen free, the hit cell
    // occupied. Floor points (|z| < floor_band): the ray and the hit cell are seen free.
    // Other points (below the floor, above the band) and points outside the grid are skipped;
    // so is the whole frame if the camera is outside the grid.
    // Each cell is updated at most once per frame (l_occ or l_free), and occupied wins: rays are
    // projected to 2D, so a ray to the wall behind a desk crosses the desk's cell high above it.
    // Points from h_min to height_max also raise their cell's max height (see maxHeight).
    void integrate(const Eigen::Vector3d& camera, const std::vector<Eigen::Vector3d>& points,
                   const GridParams& params = {});

    // The same, with each point's Pascal VOC class (from the segmenter; classes[i] belongs to
    // points[i]). People are skipped entirely: no ray, no hit (a walking person isn't an
    // obstacle). Each cell an obstacle point hit gets one label vote per frame: for the label
    // most of this frame's points in it had (ties: "none" first), so votes count frames.
    // Throws std::invalid_argument if the sizes differ.
    void integrate(const Eigen::Vector3d& camera, const std::vector<Eigen::Vector3d>& points,
                   const std::vector<std::uint8_t>& classes, const GridParams& params = {});

    // The votes a cell has received (one per frame), indexed by CellLabel (kObstacle = none).
    const std::array<std::uint16_t, kNumCellLabels>& votes(Cell cell) const;

    // An occupied cell's label: the furniture class that passes the label rules in params
    // (min_label_votes, label_share_num / label_share_den, no tie), else kObstacle.
    // Nothing for a cell that isn't occupied (log-odds below 0.1).
    std::optional<CellLabel> label(Cell cell, const GridParams& params = {}) const;

    // The highest point seen in the cell (meters above the floor, see GridParams::height_max),
    // or nothing if no point in the height band landed in it.
    std::optional<float> maxHeight(Cell cell) const;

    // One pixel per cell (CV_8UC1), +y up: unknown (|l| < 0.1) is 128 gray, otherwise
    // 255 * (1 - probability): white = free, black = occupied.
    cv::Mat toImage() const;

    // CV_8UC3 (BGR), +y up: free white, unknown gray, unlabeled obstacle black, furniture in
    // its labelColor. Free / unknown / occupied as in toImage, with 0.1 as the threshold.
    cv::Mat toLabelImage(const GridParams& params = {}) const;

    // CV_8UC3 (BGR), +y up: occupied cells colored by max height (viridis: 0 m dark purple ...
    // max_display yellow); free white; unknown gray (even with a height, e.g. seen only above
    // h_max through a door).
    cv::Mat toHeightImage(float max_display = 2.5f) const;

    // CV_16UC1, +y up: max height in millimeters, 0 = none. The raw layer, for analysis or 3D.
    cv::Mat toHeightMillimeters() const;

    double resolution() const { return resolution_; }
    Eigen::Vector2d origin() const { return origin_; }
    int width() const { return width_; }
    int height() const { return height_; }

private:
    int index(Cell cell) const;   // throws std::out_of_range

    double resolution_;
    Eigen::Vector2d origin_;
    int width_;
    int height_;
    std::vector<float> log_odds_;   // row-major: index = y * width + x
    std::vector<std::array<std::uint16_t, kNumCellLabels>> votes_;   // same layout
    std::vector<float> max_height_;   // same layout; NaN = nothing seen yet
};

// How a map compares with a reference map built on the same grid (same origin, size and
// resolution), cell by cell. Occupied: log-odds >= 0.1; free: <= -0.1; else unknown.
struct GridComparison {
    int occupied_both = 0;
    int occupied_reference = 0;       // occupied in the reference (in both or not)
    int occupied_other = 0;           // occupied in the other map
    double occupied_iou = 0.0;        // both / either
    int free_both = 0;
    int free_either = 0;
    double free_iou = 0.0;
    // With a tolerance of tolerance_cells (any cell within that many cells, diagonals included):
    double precision = 0.0;           // the other map's occupied cells near a reference one
    double recall = 0.0;              // the reference's occupied cells near one in the other map
    double tolerant_iou = 0.0;        // P*R / (P + R - P*R): equals occupied_iou at tolerance 0
    int labeled_both = 0;             // furniture label in both maps
    int labels_agree = 0;
    double label_agreement = 0.0;     // labels_agree / labeled_both
    int height_cells = 0;             // occupied in both, with a max height in both
    double median_height_diff = 0.0;  // median |height difference| over those cells, meters
};

// Compares other with reference. Ratios with nothing to count (0 / 0) are NaN.
// Throws std::invalid_argument if the grids differ in size, origin or resolution.
GridComparison compareGrids(const OccupancyGrid& reference, const OccupancyGrid& other,
                            int tolerance_cells = 1, const GridParams& params = {});

// CV_8UC3 (BGR), +y up: occupied in both black, only in the reference red, only in the other
// map blue, free in both white, anything else gray. Throws as compareGrids.
cv::Mat comparisonImage(const OccupancyGrid& reference, const OccupancyGrid& other);

}  // namespace rtvm
