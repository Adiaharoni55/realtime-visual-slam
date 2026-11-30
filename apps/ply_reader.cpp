#include "ply_reader.hpp"

#include <fstream>
#include <sstream>
#include <stdexcept>

namespace rtvm {

ColoredCloud readPly(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open " + path);

    // Header: find the point count, stop at end_header.
    std::string line;
    if (!std::getline(in, line) || line != "ply") {
        throw std::runtime_error(path + " is not a PLY file");
    }
    long count = -1;
    while (std::getline(in, line) && line != "end_header") {
        std::istringstream words(line);
        std::string word, element;
        words >> word;
        if (word == "format" && line.find("ascii") == std::string::npos) {
            throw std::runtime_error(path + ": only ASCII PLY is supported");
        }
        if (word == "element" && (words >> element) && element == "vertex") {
            words >> count;
        }
    }
    if (count < 0) throw std::runtime_error(path + ": no 'element vertex' line in the header");

    ColoredCloud cloud;
    cloud.points.reserve(count);
    cloud.colors.reserve(count);
    float x, y, z;
    int r, g, b;  // read as int: reading into uint8_t would take one character, not a number
    for (long i = 0; i < count && (in >> x >> y >> z >> r >> g >> b); ++i) {
        cloud.points.emplace_back(x, y, z);
        cloud.colors.push_back({static_cast<std::uint8_t>(r), static_cast<std::uint8_t>(g),
                                static_cast<std::uint8_t>(b)});
    }
    if (static_cast<long>(cloud.points.size()) != count) {
        throw std::runtime_error(path + ": header says " + std::to_string(count) +
                                 " points, read " + std::to_string(cloud.points.size()));
    }
    return cloud;
}

}  // namespace rtvm
