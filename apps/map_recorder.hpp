#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <opencv2/core.hpp>

#include "rtvm/occupancy_grid.hpp"
#include "rtvm/walls.hpp"

namespace rtvm {

// Logs a finished room map (Step 6) to Rerun: one static snapshot, no timeline. Everything is
// in the floor frame (x, y on the floor, z = height above it), so the map lies on z = 0 and
// the furniture rises out of it. Rerun stays inside the .cpp.
//
// Entity tree:
//   world                  floor frame, Z up
//   world/cloud            the colored point cloud (toggle it against the map)
//   world/cameras          the camera path
//   world/floor_map        the seen floor cells (unknown cells left out): free, the robot's
//                          no-go zone, and labels
//   world/heights          one box per occupied cell, up to its max height (capped at 1.2 m),
//                          colored by label
//   world/walls            the walls, as vertical outlines
//   world/path             the A* path, just above the floor
//   world/bottleneck       the narrowest point of the path: a ring of the widest robot that fits
//   map                    the 2D map image: labels, walls, robot zone and path
class MapRecorder {
public:
    // rrd_path empty: open the viewer; otherwise save to that file.
    explicit MapRecorder(const std::string& rrd_path);
    ~MapRecorder();

    void logCloud(const std::vector<Eigen::Vector3d>& points,
                  const std::vector<std::array<std::uint8_t, 3>>& rgb);
    void logCameraPath(const std::vector<Eigen::Vector3d>& cameras);

    // The seen floor and the height boxes. zone (optional, CV_8U, row = y, one per cell):
    // free cells too close to obstacles for the robot, shown light orange.
    void logGrid(const OccupancyGrid& grid, const GridParams& params = {},
                 const cv::Mat& zone = cv::Mat());

    // Walls drawn as vertical rectangles from the floor to `height` meters.
    void logWalls(const std::vector<WallSegment>& walls, double height = 2.0);

    // The planned path (floor x, y in meters).
    void logPath(const std::vector<Eigen::Vector2d>& route);

    // The bottleneck: a ring of `radius` meters at `center` (floor x, y), with a label.
    void logBottleneck(const Eigen::Vector2d& center, double radius, const std::string& label);

    // The 2D map image (BGR, as rtvm_export_cloud draws <grid>_path.png).
    void logMapImage(const cv::Mat& bgr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rtvm
