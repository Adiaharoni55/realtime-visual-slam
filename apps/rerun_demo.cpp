// Shows a colored point cloud (PLY from rtvm_export_cloud) in the Rerun viewer.
// Usage: rtvm_rerun_demo [<file.ply>] [--random N] [--save <file.rrd>]
// <file.ply>: ASCII PLY with x y z r g b per point (default output/cloud_gt.ply).
// --random:   log N random points instead of a PLY, to test the setup.
// --save:     write a recording file instead of opening the viewer; open it with `rerun <file.rrd>`.
#include <cstdint>
#include <exception>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include <rerun.hpp>

#include "ply_reader.hpp"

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

// The PLY from rtvm_export_cloud, as Rerun points and colors.
Cloud ply_cloud(const std::string& path) {
    const rtvm::ColoredCloud ply = rtvm::readPly(path);
    Cloud cloud;
    cloud.points.reserve(ply.points.size());
    cloud.colors.reserve(ply.colors.size());
    for (const auto& p : ply.points) cloud.points.emplace_back(p.x(), p.y(), p.z());
    for (const auto& c : ply.colors) cloud.colors.emplace_back(c[0], c[1], c[2]);
    return cloud;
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
    } else {
        try {
            cloud = ply_cloud(ply_path);
        } catch (const std::exception& e) {
            std::cerr << e.what() << '\n';
            return 1;
        }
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
