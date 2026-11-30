// Shows a colored point cloud (PLY from rtvm_export_cloud) in the Rerun viewer.
// Usage: rtvm_rerun_demo [<file.ply>] [--random N] [--save <file.rrd>]
// <file.ply>: ASCII PLY with x y z r g b per point (default output/cloud_gt.ply).
// --random:   log N random points instead of a PLY, to test the setup.
// --save:     write a recording file instead of opening the viewer; open it with `rerun <file.rrd>`.
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <rerun.hpp>

namespace {

struct Cloud {
    std::vector<rerun::Position3D> points;
    std::vector<rerun::Color> colors;
};

// N random points in a 2 m cube, with random colors.
Cloud random_cloud(int n) {
    std::mt19937 rng(42);  // fixed seed: the same cloud every run
    std::uniform_real_distribution<float> pos(-1.0f, 1.0f);
    std::uniform_int_distribution<int> color(0, 255);

    Cloud cloud;
    cloud.points.reserve(n);
    cloud.colors.reserve(n);
    for (int i = 0; i < n; ++i) {
        cloud.points.emplace_back(pos(rng), pos(rng), pos(rng));
        cloud.colors.emplace_back(static_cast<uint8_t>(color(rng)),
                                  static_cast<uint8_t>(color(rng)),
                                  static_cast<uint8_t>(color(rng)));
    }
    return cloud;
}

// Reads an ASCII PLY whose vertices are "x y z r g b" (what rtvm_export_cloud writes).
// Returns false if the file can't be opened or isn't in that format.
bool load_ply(const std::string& path, Cloud& cloud) {
    std::ifstream in(path);
    if (!in) {
        std::cerr << "Cannot open " << path << "\n";
        return false;
    }

    // Header: find the point count, stop at end_header.
    std::string line;
    long count = -1;
    if (!std::getline(in, line) || line != "ply") {
        std::cerr << path << " is not a PLY file\n";
        return false;
    }
    while (std::getline(in, line) && line != "end_header") {
        std::istringstream words(line);
        std::string word, element;
        words >> word;
        if (word == "format" && line.find("ascii") == std::string::npos) {
            std::cerr << path << ": only ASCII PLY is supported\n";
            return false;
        }
        if (word == "element" && (words >> element) && element == "vertex") {
            words >> count;
        }
    }
    if (count < 0) {
        std::cerr << path << ": no 'element vertex' line in the header\n";
        return false;
    }

    cloud.points.reserve(count);
    cloud.colors.reserve(count);
    float x, y, z;
    int r, g, b;  // read as int: reading into uint8_t would take one character, not a number
    for (long i = 0; i < count && (in >> x >> y >> z >> r >> g >> b); ++i) {
        cloud.points.emplace_back(x, y, z);
        cloud.colors.emplace_back(static_cast<uint8_t>(r), static_cast<uint8_t>(g),
                                  static_cast<uint8_t>(b));
    }
    if (static_cast<long>(cloud.points.size()) != count) {
        std::cerr << path << ": header says " << count << " points, read "
                  << cloud.points.size() << "\n";
        return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::string ply_path = "output/cloud_gt.ply";
    std::string save_path;
    int random_n = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--random" && i + 1 < argc) {
            random_n = std::stoi(argv[++i]);
        } else if (arg == "--save" && i + 1 < argc) {
            save_path = argv[++i];
        } else if (!arg.empty() && arg[0] != '-') {
            ply_path = arg;
        } else {
            std::cerr << "Usage: " << argv[0]
                      << " [<file.ply>] [--random N] [--save <file.rrd>]\n";
            return 1;
        }
    }

    Cloud cloud;
    if (random_n > 0) {
        cloud = random_cloud(random_n);
    } else if (!load_ply(ply_path, cloud)) {
        return 1;
    }

    const auto rec = rerun::RecordingStream("rtvm");
    if (save_path.empty()) {
        rec.spawn().exit_on_failure();  // starts the `rerun` viewer (must be on PATH)
    } else {
        rec.save(save_path).exit_on_failure();
    }

    // Points in meters; a 5 mm radius suits a room (random test points are bigger, 2 cm).
    const float radius = random_n > 0 ? 0.02f : 0.005f;
    rec.log("world/points",
            rerun::Points3D(cloud.points).with_colors(cloud.colors).with_radii({radius}));

    std::cout << "Logged " << cloud.points.size() << " points to "
              << (save_path.empty() ? "the viewer" : save_path) << "\n";
    return 0;
}
