#include "rtvm/walls.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

#include <Eigen/Eigenvalues>

#include "rtvm/random.hpp"

namespace rtvm {

namespace {

constexpr double kDeg = EIGEN_PI / 180.0;

// An infinite line: points p with normal.dot(p) == offset (normal unit length).
struct Line {
    Eigen::Vector2d normal;
    double offset;
    Eigen::Vector2d direction() const { return {-normal.y(), normal.x()}; }
    double distance(const Eigen::Vector2d& p) const { return std::abs(normal.dot(p) - offset); }
};

// Angle of a direction in degrees, in [0, 180).
double angleOf(const Eigen::Vector2d& d) {
    double a = std::atan2(d.y(), d.x()) / kDeg;
    if (a < 0.0) a += 180.0;
    if (a >= 180.0) a -= 180.0;
    return a;
}

// Signed difference a - b between two line angles, folded into [-period/2, period/2).
double angleDiff(double a, double b, double period) {
    double d = std::fmod(a - b, period);
    if (d < -period / 2) d += period;
    if (d >= period / 2) d -= period;
    return d;
}

Eigen::Vector2d unitAt(double angle_deg) {
    return {std::cos(angle_deg * kDeg), std::sin(angle_deg * kDeg)};
}

// Least-squares line through the points: through their centroid, along the direction they
// spread most (the 2x2 scatter matrix's largest eigenvector).
Line fitLine(const std::vector<Eigen::Vector2d>& pts) {
    Eigen::Vector2d centroid = Eigen::Vector2d::Zero();
    for (const auto& p : pts) centroid += p;
    centroid /= static_cast<double>(pts.size());
    Eigen::Matrix2d scatter = Eigen::Matrix2d::Zero();
    for (const auto& p : pts) scatter += (p - centroid) * (p - centroid).transpose();
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig(scatter);
    const Eigen::Vector2d normal = eig.eigenvectors().col(0);   // smallest eigenvalue first
    return {normal, normal.dot(centroid)};
}

// A segment's own points, kept until snapping is done.
struct RawSegment {
    WallSegment wall;
    std::vector<Eigen::Vector2d> points;
};

// The segment on the line through `along` (unit) that covers the points' projections.
WallSegment segmentFrom(const std::vector<Eigen::Vector2d>& pts, const Eigen::Vector2d& along,
                        double offset_along_normal) {
    const Eigen::Vector2d normal(along.y(), -along.x());
    double lo = std::numeric_limits<double>::max(), hi = std::numeric_limits<double>::lowest();
    for (const auto& p : pts) {
        lo = std::min(lo, along.dot(p));
        hi = std::max(hi, along.dot(p));
    }
    WallSegment w;
    w.a = lo * along + offset_along_normal * normal;
    w.b = hi * along + offset_along_normal * normal;
    w.raw_angle_deg = w.angle_deg = angleOf(along);
    w.support = static_cast<int>(pts.size());
    return w;
}

}  // namespace

std::vector<Eigen::Vector2d> wallCandidates(const OccupancyGrid& grid, double min_height,
                                            bool boundary_only) {
    auto isFree = [&](int x, int y) {
        return x >= 0 && y >= 0 && x < grid.width() && y < grid.height() &&
               grid.logOdds({x, y}) <= -0.1f;
    };
    std::vector<Eigen::Vector2d> out;
    for (int y = 0; y < grid.height(); ++y) {
        for (int x = 0; x < grid.width(); ++x) {
            if (grid.logOdds({x, y}) < 0.1f) continue;
            const std::optional<float> h = grid.maxHeight({x, y});
            if (!h || *h < min_height) continue;
            if (boundary_only && !isFree(x - 1, y) && !isFree(x + 1, y) && !isFree(x, y - 1) &&
                !isFree(x, y + 1)) {
                continue;
            }
            out.push_back(grid.origin() + grid.resolution() * Eigen::Vector2d(x + 0.5, y + 0.5));
        }
    }
    return out;
}

std::optional<double> mainDirection(const std::vector<WallSegment>& walls) {
    // Average of angles modulo 90: multiply by 4 so that 0, 90, 180, 270 degrees all map to
    // the same direction, average the unit vectors weighted by length, divide by 4 again.
    Eigen::Vector2d sum = Eigen::Vector2d::Zero();
    for (const WallSegment& w : walls) sum += w.length() * unitAt(4.0 * w.raw_angle_deg);
    if (sum.norm() < 1e-12) return std::nullopt;
    double theta = std::atan2(sum.y(), sum.x()) / kDeg / 4.0;
    if (theta < 0.0) theta += 90.0;
    return theta;
}

std::vector<WallSegment> extractWalls(const std::vector<Eigen::Vector2d>& points,
                                      const WallParams& params) {
    std::mt19937 rng(params.seed);
    std::vector<Eigen::Vector2d> remaining = points;
    std::vector<RawSegment> raw;

    for (int round = 0; round < params.max_lines && remaining.size() >= 2; ++round) {
        // 1. RANSAC: the line through 2 random points with the most points near it.
        const auto n = static_cast<std::uint32_t>(remaining.size());
        std::optional<Line> best;
        int best_count = 0;
        for (int it = 0; it < params.iterations; ++it) {
            const Eigen::Vector2d& p = remaining[uniformIndex(rng, n)];
            const Eigen::Vector2d& q = remaining[uniformIndex(rng, n)];
            const Eigen::Vector2d d = q - p;
            if (d.norm() < 1e-6) continue;
            const Eigen::Vector2d normal = Eigen::Vector2d(-d.y(), d.x()).normalized();
            const Line line{normal, normal.dot(p)};
            int count = 0;
            for (const auto& r : remaining) count += line.distance(r) < params.inlier_distance;
            if (count > best_count) {
                best_count = count;
                best = line;
            }
        }
        if (!best || best_count < params.min_line_points) break;

        // Refit on the inliers (twice: the refit line may pick up a few more).
        Line line = *best;
        std::vector<Eigen::Vector2d> inliers;
        for (int refit = 0; refit < 2; ++refit) {
            inliers.clear();
            for (const auto& r : remaining) {
                if (line.distance(r) < params.inlier_distance) inliers.push_back(r);
            }
            if (inliers.size() < 2) break;
            line = fitLine(inliers);
        }
        // The segment uses the inliers; a wider band is removed, so a thick structure doesn't
        // come back as several parallel lines.
        inliers.clear();
        std::vector<Eigen::Vector2d> rest;
        for (const auto& r : remaining) {
            const double dist = line.distance(r);
            if (dist < params.inlier_distance) inliers.push_back(r);
            if (dist >= std::max(params.remove_distance, params.inlier_distance)) rest.push_back(r);
        }
        remaining = std::move(rest);
        if (inliers.empty()) continue;

        // 2. Split at gaps (doors) and keep long enough pieces.
        const Eigen::Vector2d along = line.direction();
        std::sort(inliers.begin(), inliers.end(), [&](const auto& u, const auto& v) {
            return along.dot(u) < along.dot(v);
        });
        std::size_t start = 0;
        for (std::size_t i = 1; i <= inliers.size(); ++i) {
            const bool end = i == inliers.size() ||
                             along.dot(inliers[i]) - along.dot(inliers[i - 1]) > params.max_gap;
            if (!end) continue;
            std::vector<Eigen::Vector2d> piece(inliers.begin() + static_cast<std::ptrdiff_t>(start),
                                               inliers.begin() + static_cast<std::ptrdiff_t>(i));
            start = i;
            const double length = along.dot(piece.back()) - along.dot(piece.front());
            if (length < params.min_length) continue;
            // Each piece gets its own least-squares line (a door can separate offset walls).
            const Line own = piece.size() >= 2 ? fitLine(piece) : line;
            Eigen::Vector2d dir = own.direction();
            if (dir.dot(along) < 0.0) dir = -dir;
            const Eigen::Vector2d normal(dir.y(), -dir.x());   // as segmentFrom uses it
            double offset = 0.0;
            for (const auto& p : piece) offset += normal.dot(p);
            offset /= static_cast<double>(piece.size());
            WallSegment wall = segmentFrom(piece, dir, offset);
            raw.push_back({wall, std::move(piece)});
        }
    }

    // 3. Manhattan snap.
    std::vector<WallSegment> walls;
    for (const auto& r : raw) walls.push_back(r.wall);
    const std::optional<double> theta = mainDirection(walls);
    for (std::size_t i = 0; i < raw.size() && theta; ++i) {
        WallSegment& w = walls[i];
        const double d = angleDiff(w.raw_angle_deg, *theta, 90.0);
        if (std::abs(d) > params.snap_deg) continue;
        double snapped = w.raw_angle_deg - d;   // theta or theta + 90 (mod 180)
        if (snapped < 0.0) snapped += 180.0;
        if (snapped >= 180.0) snapped -= 180.0;
        const Eigen::Vector2d along = unitAt(snapped);
        const Eigen::Vector2d normal(along.y(), -along.x());
        double offset = 0.0;   // refit only the offset: the mean along the fixed normal
        for (const auto& p : raw[i].points) offset += normal.dot(p);
        offset /= static_cast<double>(raw[i].points.size());
        const double raw_angle = w.raw_angle_deg;
        w = segmentFrom(raw[i].points, along, offset);
        w.raw_angle_deg = raw_angle;
        w.angle_deg = snapped;
        w.snapped = true;
    }

    std::sort(walls.begin(), walls.end(),
              [](const WallSegment& a, const WallSegment& b) { return a.length() > b.length(); });
    return walls;
}

RoomSize roomSize(const std::vector<WallSegment>& walls) {
    RoomSize size;
    // The axes: the snapped walls' own angle (all snapped walls share it exactly, or it + 90).
    // Recomputing mainDirection here would not do: snapping changes the walls' lengths, so the
    // weighted average moves by a hair and no wall would be exactly parallel any more.
    const WallSegment* longest = nullptr;
    for (const WallSegment& w : walls) {
        if (w.snapped && (!longest || w.length() > longest->length())) longest = &w;
    }
    if (!longest) return size;
    const double theta = std::fmod(longest->angle_deg, 90.0);
    for (int axis = 0; axis < 2; ++axis) {
        const double angle = theta + 90.0 * axis;
        const Eigen::Vector2d along = unitAt(angle);
        const Eigen::Vector2d normal(along.y(), -along.x());
        // The snapped walls in this direction, longest first (walls is sorted by length).
        std::vector<const WallSegment*> parallel;
        for (const WallSegment& w : walls) {
            if (w.snapped && std::abs(angleDiff(w.angle_deg, angle, 180.0)) < 0.01) {
                parallel.push_back(&w);
            }
        }
        if (parallel.empty()) continue;
        const double first = normal.dot(parallel.front()->middle());
        for (std::size_t k = 1; k < parallel.size(); ++k) {
            const double dist = std::abs(normal.dot(parallel[k]->middle()) - first);
            if (dist >= 1.0) {
                (axis == 0 ? size.along_main : size.across) = dist;
                break;
            }
        }
    }
    return size;
}

WallsAndOther splitManhattan(const std::vector<WallSegment>& segments) {
    WallsAndOther out;
    for (const WallSegment& s : segments) (s.snapped ? out.walls : out.other).push_back(s);
    return out;
}

std::vector<WallMatch> matchWalls(const std::vector<WallSegment>& reference,
                                  const std::vector<WallSegment>& other, double max_angle_deg,
                                  double max_distance) {
    std::vector<WallMatch> matches;
    for (std::size_t i = 0; i < other.size(); ++i) {
        const WallSegment& o = other[i];
        WallMatch m;
        m.other = static_cast<int>(i);
        double best = max_distance;
        for (std::size_t j = 0; j < reference.size(); ++j) {
            const WallSegment& r = reference[j];
            const double da = std::abs(angleDiff(o.raw_angle_deg, r.raw_angle_deg, 180.0));
            if (da > max_angle_deg) continue;
            // Distance from o's middle to the reference segment (not its infinite line), so a
            // wall isn't matched to a different wall further along the same line.
            const Eigen::Vector2d ab = r.b - r.a;
            const double t = std::clamp((o.middle() - r.a).dot(ab) / ab.squaredNorm(), 0.0, 1.0);
            const double dist = (o.middle() - (r.a + t * ab)).norm();
            if (dist >= best) continue;
            best = dist;
            const Eigen::Vector2d along = ab.normalized();
            const Eigen::Vector2d normal(along.y(), -along.x());
            m.reference = static_cast<int>(j);
            m.angle_diff_deg = da;
            m.offset = std::abs(normal.dot(o.middle() - r.a));
        }
        matches.push_back(m);
    }
    return matches;
}

}  // namespace rtvm
