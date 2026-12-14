#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "rtvm/camera.hpp"
#include "rtvm/pipeline.hpp"
#include "rtvm/tum_dataset.hpp"
#include "rtvm/visual_odometry.hpp"
#include "rtvm/segmentation.hpp"
#include "rtvm/timing.hpp"

#ifdef RTVM_WITH_RERUN
#include "live_view.hpp"
#endif

namespace {

void printUsage(const char* program) {
    std::cerr << "Usage: " << program
              << " <TUM folder> <camera yaml>"
              << " [max_translation_m] [max_rotation_deg] [min_inliers]"
              << " [--vocab <file>] [--ba] [--backend sync|async]"
              << " [--mask <model.onnx>] [--start <frame>] [--viz] [--rrd <file>] [--viz-light]"
              << " [--ceres-threads <n>] [--ort-threads <n>] [--cv-threads <n>]"
              << " [--pipeline] [--queue-size <n>] [--max-frames <n>] [--realtime]"
              << " [--map-reuse | --no-map-reuse] [--ba-covisible <n>] [--ba-recent <n>]"
              << " [--out <dir>]\n"
              << "  --oracle-loops  diagnostic: uses ground truth (loop edges replaced by the true\n"
              << "                  relative pose before the pose graph). Not a SLAM result.\n";
}

// One frame on its way through the stages: load -> segment -> track. In --pipeline mode the
// stages run on different threads, and the packet is moved from one to the next, never shared.
struct FramePacket {
    std::size_t index = 0;   // into the frame list
    cv::Mat gray;            // for tracking
    cv::Mat depth;           // 16-bit TUM depth
    cv::Mat color;           // only if masking or the viewer needs it, else empty
    cv::Mat person;          // 255 = masked person (dilated), empty without --mask
    cv::Mat static_mask;     // 255 = static background, empty = features everywhere
    double masked = 0.0;     // fraction of the image that is masked
    double ms_load = 0.0;
    double ms_segment = 0.0;
    std::chrono::steady_clock::time_point t_start;   // when loading began: for the latency
};

}  // namespace

int main(int argc, char** argv) {
    // Split the arguments: "--vocab <file>", "--mask <file>", "--start <frame>", "--rrd <file>",
    // "--ba", "--viz" and "--viz-light" are named (anywhere), all others are positional, in order.
    std::vector<std::string> positional;
    std::string vocab_path;   // empty = no loop detection
    std::string mask_path;    // empty = no masking
    bool local_ba = false;    // --ba: local bundle adjustment after each keyframe
    int start_frame = 0;      // --start: skip the frames before this one (for repeated runs)
    bool viz = false;         // --viz: show the run live in the Rerun viewer
    // --oracle-loops (diagnostics only): before the pose graph is optimized, every loop edge's
    // PnP measurement is replaced by the true relative pose from groundtruth.txt. Shows how much
    // loop-edge error limits the result. Not a SLAM result: it uses the ground truth.
    bool oracle_loops = false;
    bool viz_light = false;   // --viz-light: log less (smaller images, fewer map updates), for
                              // recordings to publish
    std::string rrd_path;     // --rrd: save the run as a Rerun recording instead
    // Threads inside the libraries (each task gets faster, but they still run one after another):
    int ceres_threads = 4;    // --ceres-threads: local BA and the pose graph (4: BA p95 111 -> 63 ms)
    int ort_threads = 0;      // --ort-threads: segmentation, 0 = ONNX Runtime's default
    int cv_threads = -1;      // --cv-threads: OpenCV's parallel loops, -1 = OpenCV's default
    bool pipeline = false;    // --pipeline: loading and segmentation on their own threads,
                              // overlapping with tracking. Without it: one frame after another
                              // (the reference: both must give identical results).
    int queue_size = 1;       // --queue-size: capacity of each pipeline queue. 1: same
                              // throughput as 4 on fr2 and fr3, half the latency.
    int max_frames = 0;       // --max-frames: only the first n frames (after --start), 0 = all
    bool realtime = false;    // --realtime: a simulated camera. Frames arrive at their dataset
                              // timestamps (30 FPS), and a frame that finds the next queue full
                              // replaces the one waiting there (drop oldest). Implies --pipeline.
    bool async_ba = false;    // --backend async: local BA on a back-end thread (with --ba);
                              // sync (default): inside track(), which waits for it
    // --map-reuse: new keyframes re-find the local map's points (more observations per point,
    // see docs/map-reuse.md); --no-map-reuse: off.
    bool map_reuse = rtvm::VoParams{}.reuse_map_points;   // the library default
    // --ba-covisible / --ba-recent: BA moves the newest keyframe, its n most covisible ones and
    // the m newest (needs map reuse). 0 (default): the newest ba_window keyframes in a row.
    int ba_covisible = rtvm::VoParams{}.ba_covisible;
    int ba_recent = rtvm::VoParams{}.ba_recent;
    std::string out_dir = "output";   // --out: where the trajectories and CSVs go
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--vocab") {
            if (i + 1 >= argc) {   // no file after --vocab
                printUsage(argv[0]);
                return 1;
            }
            vocab_path = argv[++i];   // ++i: the path is consumed here, not as a positional
        } else if (arg == "--mask") {
            if (i + 1 >= argc) {   // no file after --mask
                printUsage(argv[0]);
                return 1;
            }
            mask_path = argv[++i];
        } else if (arg == "--start") {
            if (i + 1 >= argc) {   // no frame after --start
                printUsage(argv[0]);
                return 1;
            }
            start_frame = std::stoi(argv[++i]);
        } else if (arg == "--rrd") {
            if (i + 1 >= argc) {   // no file after --rrd
                printUsage(argv[0]);
                return 1;
            }
            rrd_path = argv[++i];
        } else if (arg == "--ceres-threads" || arg == "--ort-threads" || arg == "--cv-threads") {
            if (i + 1 >= argc) {   // no number after the flag
                printUsage(argv[0]);
                return 1;
            }
            const int n = std::stoi(argv[++i]);
            if (arg == "--ceres-threads") ceres_threads = n;
            else if (arg == "--ort-threads") ort_threads = n;
            else cv_threads = n;
        } else if (arg == "--max-frames" || arg == "--queue-size" || arg == "--ba-covisible" ||
                   arg == "--ba-recent") {
            if (i + 1 >= argc) {   // no number after the flag
                printUsage(argv[0]);
                return 1;
            }
            const int n = std::stoi(argv[++i]);
            if (arg == "--max-frames") max_frames = n;
            else if (arg == "--queue-size") queue_size = n;
            else if (arg == "--ba-covisible") ba_covisible = n;
            else ba_recent = n;
        } else if (arg == "--backend") {
            if (i + 1 >= argc) {   // no mode after --backend
                printUsage(argv[0]);
                return 1;
            }
            const std::string mode = argv[++i];
            if (mode != "sync" && mode != "async") {
                std::cerr << "--backend must be sync or async, got " << mode << '\n';
                return 1;
            }
            async_ba = mode == "async";
        } else if (arg == "--map-reuse") {
            map_reuse = true;
        } else if (arg == "--no-map-reuse") {
            map_reuse = false;
        } else if (arg == "--out") {
            if (i + 1 >= argc) {   // no value after the flag
                printUsage(argv[0]);
                return 1;
            }
            out_dir = argv[++i];
        } else if (arg == "--pipeline") {
            pipeline = true;
        } else if (arg == "--realtime") {
            realtime = true;
            pipeline = true;
        } else if (arg == "--ba") {
            local_ba = true;          // a flag: no value follows
        } else if (arg == "--oracle-loops") {
            oracle_loops = true;
        } else if (arg == "--viz") {
            viz = true;
        } else if (arg == "--viz-light") {
            viz_light = true;
        } else {
            positional.push_back(arg);
        }
    }

    // 2 required arguments + up to 3 optional ones.
    if (positional.size() < 2 || positional.size() > 5) {
        printUsage(argv[0]);
        return 1;
    }
    if (!vocab_path.empty() && !std::filesystem::exists(vocab_path)) {
        std::cerr << "Vocabulary not found: " << vocab_path << '\n';
        return 1;
    }

    if (!mask_path.empty() && !std::filesystem::exists(mask_path)) {
        std::cerr << "Mask not found: " << mask_path << '\n';
        return 1;
    }
#ifndef RTVM_WITH_RERUN
    if (viz || viz_light || !rrd_path.empty()) {
        std::cerr << "--viz / --rrd / --viz-light: built without Rerun "
                     "(configure with -DRTVM_WITH_RERUN=ON)\n";
        return 1;
    }
#endif

    const std::filesystem::path output_dir = out_dir;
    std::filesystem::create_directories(output_dir);

    std::string dir = positional[0];
    rtvm::PinholeCamera camera = rtvm::loadCameraFromYaml(positional[1]);

    // Optional thresholds: use the given value if it's there, otherwise the default.
    rtvm::VoParams params;   // starts with the defaults from the struct
    if (positional.size() > 2) params.max_translation  = std::stod(positional[2]);
    if (positional.size() > 3) params.max_rotation_deg = std::stod(positional[3]);
    if (positional.size() > 4) params.min_inliers      = std::stoi(positional[4]);
    params.local_ba = local_ba;
    params.ceres_threads = ceres_threads;
    params.async_ba = async_ba;
    params.reuse_map_points = map_reuse;
    params.ba_covisible = ba_covisible;
    params.ba_recent = ba_recent;
    if (ba_covisible > 0 && !map_reuse) {
        std::cerr << "--ba-covisible needs map reuse (the covisibility graph)\n";
        return 1;
    }
    if (cv_threads >= 0) cv::setNumThreads(cv_threads);   // 0 or 1: OpenCV runs single-threaded

    std::cout << "Threads: Ceres " << ceres_threads << ", ONNX Runtime "
              << (ort_threads > 0 ? std::to_string(ort_threads) : "default") << ", OpenCV "
              << cv::getNumThreads() << '\n';
    std::cout << "Mode: "
              << (pipeline ? "pipeline (load | segment | track), queues of " +
                                 std::to_string(queue_size) +
                                 (realtime ? ", realtime: frames at their timestamps, drop oldest"
                                           : "")
                           : std::string("sequential"))
              << '\n';

    std::cout << "Keyframe thresholds: " << params.max_translation << " m, "
              << params.max_rotation_deg << " deg, " << params.min_inliers << " inliers\n";
    std::cout << "Local BA: "
              << (params.local_ba
                      ? "on (window " +
                            (ba_covisible > 0 ? "newest + " + std::to_string(ba_covisible) +
                                                    " covisible + " + std::to_string(ba_recent) +
                                                    " recent"
                                              : std::to_string(params.ba_window)) +
                            ", " + (async_ba ? "async" : "sync") + ")"
                      : std::string("off"))
              << '\n';
    std::cout << "Map reuse: "
              << (map_reuse ? "on" : "off")
              << '\n';

    auto frames = rtvm::associateTum(rtvm::readTumFileList(dir + "/rgb.txt"),
                                     rtvm::readTumFileList(dir + "/depth.txt"),
                                     rtvm::readTumGroundTruth(dir + "/groundtruth.txt"));
    // A later start gives different keyframes on almost the same data: repeated runs with
    // start 0..4 show how much the results vary by chance.
    if (start_frame < 0 || start_frame >= static_cast<int>(frames.size())) {
        std::cerr << "Start frame " << start_frame << " is outside the sequence (" << frames.size()
                  << " frames)\n";
        return 1;
    }
    frames.erase(frames.begin(), frames.begin() + start_frame);
    if (max_frames < 0) {
        std::cerr << "--max-frames must be >= 0\n";
        return 1;
    }
    if (queue_size < 1) {
        std::cerr << "--queue-size must be >= 1\n";
        return 1;
    }
    if (max_frames > 0 && frames.size() > static_cast<std::size_t>(max_frames)) {
        frames.resize(static_cast<std::size_t>(max_frames));
    }
    std::cout << "Start frame: " << start_frame << '\n';
    std::cout << "Frames: " << frames.size() << '\n';

    rtvm::VisualOdometry vo(camera, params);
    if (!vocab_path.empty()) {
        std::cout << "Loading vocabulary " << vocab_path << "...\n";
        vo.enableLoopDetection(vocab_path);
    }

    std::vector<rtvm::TimedPose> trajectory;
    std::vector<std::size_t> keyframe_frame;   // keyframe id -> index into frames
    std::ofstream csv(output_dir / "stats.csv");
    if (!csv) {
        std::cerr << "Could not open " << (output_dir / "stats.csv") << '\n';
        return 1;
    }
    // The person segmenter (optional) and the kernel that enlarges its mask: the model's edges
    // are imprecise, and keypoints right at a person's border are the most likely to be wrong.
    std::unique_ptr<rtvm::PersonSegmenter> segmenter;
    if (!mask_path.empty()) {
        std::cout << "Masking people with " << mask_path << '\n';
        segmenter = std::make_unique<rtvm::PersonSegmenter>(mask_path, /*use_coreml=*/false,
                                                            ort_threads);
    }
    const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(15, 15));

#ifdef RTVM_WITH_RERUN
    // The viewer (optional): see LiveView for what it shows and in which frame.
    std::unique_ptr<rtvm::LiveView> live_view;
    if (viz || !rrd_path.empty()) {
        if (!rrd_path.empty()) {
            std::cout << "Saving Rerun recording to " << rrd_path << '\n';
        }
        live_view = std::make_unique<rtvm::LiveView>(
            camera, rrd_path, frames,
            viz_light ? rtvm::VizSettings::light() : rtvm::VizSettings::full());
    }
#endif

    csv << std::fixed << std::setprecision(6);
    csv << "timestamp,matches,inliers,success,new_keyframe,loop_candidate,loop_score,loop_inliers,loop_accepted,rejected,masked,loop_inconsistent"
        // Where the frame's time went (ms). ms_track holds ms_orb ... ms_ba.
        // ms_total: the frame's latency, from the start of its loading to the end of its
        // tracking and logging. Sequential: the sum of the stages (plus anything untimed).
        // Pipeline: also the time it waited in the queues.
        // ms_done: when the frame was finished, since the first frame started loading
        // (throughput = frames / last ms_done; the gaps between frames are the stalls).
        // q1, q2: how many frames waited in each queue when this one reached tracking
        // (pipeline only, 0 otherwise).
        << ",ms_load,ms_segment,ms_track,ms_orb,ms_match,ms_pnp,ms_keyframe,ms_loop_detect"
           ",ms_loop_verify,ms_ba,ms_viz,ms_total,ms_done,q1,q2"
        // Async BA: ba_delay = a result was applied this frame, made this many frames ago
        // (-1 = none); ba_dropped = this frame's BA job replaced one that was still waiting.
        // frames_dropped (--realtime): camera frames dropped so far, before tracking saw them.
           ",ba_delay,ba_dropped,frames_dropped\n";

    // The color image is needed only for masking or the viewer.
    bool need_color = static_cast<bool>(segmenter);
#ifdef RTVM_WITH_RERUN
    need_color = need_color || live_view;
#endif

    // The three stages. In --pipeline mode each runs on its own thread, so each may use only
    // its own objects (plus read-only ones):
    //   load:    the image files                      (loader thread)
    //   segment: segmenter (the ONNX session), kernel (segmenter thread)
    //   track:   vo, csv, trajectory, live_view       (main thread)
    // frames, dir and need_color are only read, by all of them. The packet itself is moved
    // from stage to stage: after push(std::move(p)) the sending thread no longer has it.
    auto load = [&](std::size_t i) {
        FramePacket p;
        p.index = i;
        p.t_start = std::chrono::steady_clock::now();
        rtvm::ScopedTimer timer(p.ms_load);
        p.gray = cv::imread(dir + "/" + frames[i].rgb_path, cv::IMREAD_GRAYSCALE);
        p.depth = cv::imread(dir + "/" + frames[i].depth_path, cv::IMREAD_UNCHANGED);
        if (need_color) {
            p.color = cv::imread(dir + "/" + frames[i].rgb_path, cv::IMREAD_COLOR);
        }
        return p;
    };

    auto segment = [&](FramePacket& p) {
        if (!segmenter) return;   // no --mask: the packet passes through unchanged
        rtvm::ScopedTimer timer(p.ms_segment);
        p.person = segmenter->segment(p.color);           // 255 = person
        cv::dilate(p.person, p.person, kernel);           // cover the edges too
        p.static_mask = 255 - p.person;                   // 255 = static background
        p.masked = 1.0 - static_cast<double>(cv::countNonZero(p.static_mask)) /
                             static_cast<double>(p.static_mask.total());
    };

    const auto run_start = std::chrono::steady_clock::now();
    auto track = [&](FramePacket&& p, rtvm::PipelineFill fill) {
        const std::size_t i = p.index;
        double ms_track = 0.0, ms_viz = 0.0;
        rtvm::Pose pose;
        {
            rtvm::ScopedTimer timer(ms_track);
            pose = vo.track(p.gray, p.depth, p.static_mask);
        }

        const auto& s = vo.lastStats();
        trajectory.push_back({frames[i].timestamp, pose});
        if (s.new_keyframe) keyframe_frame.push_back(i);

#ifdef RTVM_WITH_RERUN
        if (live_view) {
            rtvm::ScopedTimer timer(ms_viz);
            // Processing time shown in the viewer: masking + tracking (not loading or the viewer).
            live_view->addFrame(static_cast<int>(i) + start_frame, frames[i], p.color, p.depth,
                                p.person, pose, vo, p.ms_segment + ms_track);
        }
#endif
        const auto now = std::chrono::steady_clock::now();
        const double ms_total = std::chrono::duration<double, std::milli>(now - p.t_start).count();
        const double ms_done = std::chrono::duration<double, std::milli>(now - run_start).count();

        csv << frames[i].timestamp << ','
            << s.matches        << ','
            << s.inliers        << ','
            << s.success        << ','
            << s.new_keyframe   << ','
            << s.loop_candidate << ','
            << s.loop_score     << ','
            << s.loop_inliers   << ','
            << s.loop_accepted  << ','
            << s.rejected       << ','
            << p.masked         << ','
            << s.loop_inconsistent << ','
            << p.ms_load        << ','
            << p.ms_segment     << ','
            << ms_track         << ','
            << s.ms_orb         << ','
            << s.ms_match       << ','
            << s.ms_pnp         << ','
            << s.ms_keyframe    << ','
            << s.ms_loop_detect << ','
            << s.ms_loop_verify << ','
            << s.ms_ba          << ','
            << ms_viz           << ','
            << ms_total         << ','
            << ms_done          << ','
            << fill.q1          << ','
            << fill.q2          << ','
            << s.ba_applied_delay << ','
            << s.ba_job_dropped << ','
            << fill.dropped     << '\n';

        if (i % 100 == 0) {
            std::cout << "Frame " << i << " / " << frames.size() << '\n';
        }
        return true;   // keep going (false would stop the pipeline early)
    };

    auto start = run_start;
    if (pipeline) {
        // Queue capacity: reading files, the loader is never slowed down by a camera, so the
        // queue before the slowest stage is always full, and every frame waits behind
        // queue_size others: latency ~ (frames in flight) / throughput. Smaller queues give
        // lower latency at the same throughput, as long as no stage varies much in speed.
        std::size_t next = 0;
        rtvm::runPipeline<FramePacket>(
            static_cast<std::size_t>(queue_size),
            [&]() -> std::optional<FramePacket> {   // loader thread
                if (next == frames.size()) return std::nullopt;
                if (realtime) {
                    // The simulated camera: frame i is ready at run_start + (its timestamp - the
                    // first one's), not as soon as the previous one is pushed.
                    const auto due = run_start + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                        std::chrono::duration<double>(frames[next].timestamp - frames[0].timestamp));
                    std::this_thread::sleep_until(due);
                }
                return load(next++);   // load() starts the frame's latency clock: from capture
            },
            segment,                                 // segmenter thread
            track,                                   // this thread
            /*drop_oldest=*/realtime);
    } else {
        for (std::size_t i = 0; i < frames.size(); ++i) {
            FramePacket p = load(i);
            segment(p);
            track(std::move(p), rtvm::PipelineFill{});
        }
    }
    // Async BA: wait for the last job and apply it (no-op in sync mode).
    vo.finish();
    auto end = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(end - start).count();
    const std::size_t processed = trajectory.size();   // < frames.size() if --realtime dropped some

    rtvm::writeTumTrajectory((output_dir / "trajectory_vo.txt").string(), trajectory);

    // Check: the poses rebuilt from the graph must match the ones track() returned
    // (nothing was optimized yet, so any difference means the bookkeeping is wrong).
    // With local BA, keyframes move after they were tracked, so the difference is BA's correction.
    const std::vector<rtvm::Pose> from_graph = vo.trajectory();
    if (from_graph.size() != trajectory.size()) {
        std::cerr << "Graph trajectory has " << from_graph.size() << " poses, expected "
                  << trajectory.size() << '\n';
        return 1;
    }
    double max_diff = 0.0;
    for (std::size_t i = 0; i < trajectory.size(); ++i) {
        const double diff =
            (from_graph[i].translation() - trajectory[i].pose.translation()).norm();
        max_diff = std::max(max_diff, diff);
    }

    // Optimize the pose graph: the loop edges pull the drifted poses back.
    const rtvm::PoseGraph before = vo.graph();   // for the viewer's before/after
    if (oracle_loops) {
        // Each loop edge's error against the truth, then the edge is replaced by the truth.
        std::ofstream oracle_csv(output_dir / "loop_errors.csv");
        oracle_csv << "from,to,inliers,trans_err_cm,rot_err_deg\n";
        auto truth = [&](int from, int to) -> std::optional<rtvm::Pose> {
            if (from >= static_cast<int>(keyframe_frame.size()) ||
                to >= static_cast<int>(keyframe_frame.size())) return std::nullopt;
            const auto& a = frames[keyframe_frame[from]].ground_truth;
            const auto& b = frames[keyframe_frame[to]].ground_truth;
            if (!a || !b) return std::nullopt;
            return rtvm::relativePose(*a, *b);
        };
        for (const rtvm::LoopRecord& loop : vo.loops()) {
            const std::optional<rtvm::Pose> t = truth(loop.from, loop.to);
            if (!t) continue;
            const rtvm::Pose err = t->inverse() * loop.measured;
            oracle_csv << loop.from << ',' << loop.to << ',' << loop.inliers << ','
                       << 100.0 * err.translation().norm() << ','
                       << Eigen::AngleAxisd(err.rotation()).angle() * 180.0 / M_PI << '\n';
        }
        const int replaced = vo.replaceLoopMeasurements(truth);
        std::cout << "Oracle: " << replaced << " of " << vo.loopEdges()
                  << " loop edges replaced by the ground truth\n";
    }
    if (vo.loopEdges() > 0) {
        std::cout << "Optimizing pose graph...\n";
        double ms_optimize = 0.0;
        {
            rtvm::ScopedTimer timer(ms_optimize);
            vo.optimize();
        }
        std::cout << "Pose graph optimization: " << ms_optimize << " ms (once, after the last frame)\n";
    }
#ifdef RTVM_WITH_RERUN
    // The final poses (the ones trajectory.txt is built from), with or without loops: the last
    // BA results and the pose graph move the path and the dense map one last time.
    if (live_view) live_view->showFinalCorrection(vo, before);
#endif
    static_cast<void>(before);   // unused without Rerun

    // The corrected trajectory: poses from the (optimized) graph, with the original timestamps.
    const std::vector<rtvm::Pose> optimized = vo.trajectory();
    std::vector<rtvm::TimedPose> optimized_trajectory;
    optimized_trajectory.reserve(trajectory.size());
    for (std::size_t i = 0; i < trajectory.size(); ++i) {
        optimized_trajectory.push_back({trajectory[i].timestamp, optimized[i]});
    }
    rtvm::writeTumTrajectory((output_dir / "trajectory.txt").string(), optimized_trajectory);

    // Every accepted loop edge, to compare with the ground truth (scripts/check_loops.py).
    std::ofstream loops_csv(output_dir / "loops.csv");
    loops_csv << std::fixed << std::setprecision(6);
    loops_csv << "from,to,inliers,tx,ty,tz,qx,qy,qz,qw\n";
    for (const rtvm::LoopRecord& loop : vo.loops()) {
        const Eigen::Vector3d t = loop.measured.translation();
        const Eigen::Quaterniond q(loop.measured.rotation());
        loops_csv << loop.from << ',' << loop.to << ',' << loop.inliers << ','
                  << t.x() << ',' << t.y() << ',' << t.z() << ','
                  << q.x() << ',' << q.y() << ',' << q.z() << ',' << q.w() << '\n';
    }

    // Every applied local BA: problem size and solve time.
    if (params.local_ba) {
        std::ofstream ba_csv(output_dir / "ba.csv");
        ba_csv << "frame,poses,free,oldest_free,newest_free,points,observations,ms\n";
        for (const rtvm::BaRunRecord& r : vo.baLog()) {
            ba_csv << r.frame << ',' << r.poses << ',' << r.free << ',' << r.oldest_free << ','
                   << r.newest_free << ',' << r.points << ',' << r.observations << ','
                   << 1000.0 * r.seconds << '\n';
        }
    }

    const rtvm::MapStats map = vo.mapStats();

    std::cout << "Graph: " << vo.graph().numNodes() << " nodes, " << vo.graph().numEdges() << " edges ("
              << vo.loopEdges() << " loops)\n"
              << (params.local_ba ? "Max BA correction (graph vs. tracked): "
                                  : "Max difference graph vs. tracked: ")
              << max_diff << " m\n"
              << "Failed frames: " << vo.failures() << '\n'
              // Per tracked frame: with --realtime, dropped frames were never tracked.
              << "Average time per frame: " << ms / processed << " ms ("
              << 1000.0 * processed / ms << " FPS)\n";
    if (realtime) {
        const std::size_t dropped = frames.size() - processed;
        std::cout << "Realtime: " << processed << " of " << frames.size() << " frames tracked, "
                  << dropped << " dropped (" << 100.0 * dropped / frames.size() << "%)\n";
    }
#ifdef RTVM_WITH_RERUN
    if (live_view) {
        std::cout << "  of which visualization: " << 1000.0 * live_view->seconds() / processed
                  << " ms\n";
    }
#endif
    if (params.local_ba) {
        // Sync: BA runs inside track(), so it's part of the time per frame above.
        // Async: it runs on the back end, next to tracking.
        std::cout << "Local BA: " << vo.baRuns() << " runs, " << vo.baSeconds() << " s total ("
                  << (vo.baRuns() > 0 ? 1000.0 * vo.baSeconds() / vo.baRuns() : 0.0)
                  << " ms per run, " << 1000.0 * vo.baSeconds() / processed
                  << " ms per frame on average)\n";
        if (async_ba) {
            std::cout << "  async: " << vo.baJobsDropped() << " jobs dropped (replaced by a newer one), "
                      << "results applied on average "
                      << (vo.baRuns() > 0 ? static_cast<double>(vo.baDelayFrames()) / vo.baRuns() : 0.0)
                      << " frames after their keyframe\n";
        }
    }
    std::cout
              << "Saved " << (output_dir / "trajectory_vo.txt").string() << ", "
              << (output_dir / "trajectory.txt").string() << " and "
              << (output_dir / "stats.csv").string() << '\n'
              << "Map: " << map.points << " points, " << map.observations << " observations ("
              << (map.points > 0 ? double(map.observations) / map.points : 0.0)
              << " per point), " << map.points_3plus << " seen by 3+ keyframes ("
              << (map.points > 0 ? 100.0 * map.points_3plus / map.points : 0.0) << "%)\n";

    return 0;
}
