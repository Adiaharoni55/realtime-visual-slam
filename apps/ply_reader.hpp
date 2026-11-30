#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include <Eigen/Core>

namespace rtvm {

// A colored point cloud, as rtvm_export_cloud writes it.
struct ColoredCloud {
    std::vector<Eigen::Vector3f> points;               // world coordinates, meters
    std::vector<std::array<std::uint8_t, 3>> colors;   // r, g, b (same order as points)
};

// Reads an ASCII PLY whose vertices are "x y z r g b". Throws std::runtime_error if the file
// can't be opened or isn't in that format.
ColoredCloud readPly(const std::string& path);

}  // namespace rtvm
