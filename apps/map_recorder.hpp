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
//   world/floor_map        the label map as a texture on the floor
//   world/heights          one box per occupied cell, up to its max height (capped at 1.2 m),
//                          colored by label
//   world/walls            the walls, as vertical outlines
//   world/path             the A* path, just above the floor
//   map                    the 2D map image: labels, walls, robot zone and path
class MapRecorder {
public:
    // rrd_path empty: open the viewer; otherwise save to that file.
    explicit MapRecorder(const std::string& rrd_path);
    ~MapRecorder();

    void logCloud(const std::vector<Eigen::Vector3d>& points,
                  const std::vector<std::array<std::uint8_t, 3>>& rgb);
    void logCameraPath(const std::vector<Eigen::Vector3d>& cameras);

    // The label map on the floor and the height boxes.
    void logGrid(const OccupancyGrid& grid, const GridParams& params = {});

    // Walls drawn as vertical rectangles from the floor to `height` meters.
    void logWalls(const std::vector<WallSegment>& walls, double height = 2.0);

    // The planned path (floor x, y in meters).
    void logPath(const std::vector<Eigen::Vector2d>& route);

    // The 2D map image (BGR, as rtvm_export_cloud draws <grid>_path.png).
    void logMapImage(const cv::Mat& bgr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rtvm
