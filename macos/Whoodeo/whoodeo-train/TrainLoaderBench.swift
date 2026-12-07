import Foundation
import MLX

/// `whoodeo-train loader-bench --degrade <file> [--workers n] [--seconds n] [--seed n] [--crop n]`:
/// runs reader threads like the training prefetcher and prints samples/s and per-sample latency.
enum LoaderBench {
    static func run(_ args: [String]) throws {
        var flags = FlagParser(args)
        let workers = flags.int("workers") ?? 8
        let seconds = Double(flags.int("seconds") ?? 60)
        let seed = flags.uint64("seed") ?? 1
        let crop = flags.int("crop") ?? 384
        let degrade = flags.string("degrade") ?? ""
        try flags.finish()
        guard !degrade.isEmpty else { throw CLIError("loader-bench braucht --degrade <datei>") }

        var config = TrainConfig(name: "loader-bench")
        config.arch = SimpleSR.arch
        config.qpMap = true
        config.inFrames = 3
        config.cropSize = crop == 0 ? nil : crop
        config.codecUnknown = 0
        try TrainParameterSpec.spec(key: "degrade")!.write(&config, degrade)
        config = try config.validated()

        let db = try WhoodeoDB.openDefault()
        let data = try TrainDataset(scanner: db.sourceScan(), split: "train", config: config, seed: seed)
        ValClock.reset()

        let lock = NSLock()
        var latencies: [Double] = []
        var count = 0
        let start = Date()
        let deadline = start.addingTimeInterval(seconds)
        let group = DispatchGroup()
        for index in 0..<max(workers, 1) {
            group.enter()
            let cursor = data.makeCursor(seed: seed &+ UInt64(index) &* 0x9E3779B97F4A7C15)
            let thread = Thread {
                while Date() < deadline {
                    let t = Date()
                    do {
                        _ = try cursor.batch(1)
                    } catch {
                        fputs("fehler: \(error)\n", stderr)
                        break
                    }
                    let dt = Date().timeIntervalSince(t)
                    lock.lock()
                    latencies.append(dt)
                    count += 1
                    lock.unlock()
                }
                group.leave()
            }
            thread.name = "whoodeo.loader-bench.\(index)"
            thread.qualityOfService = .userInitiated
            thread.stackSize = 16 << 20
            thread.start()
        }
        group.wait()

        let wall = Date().timeIntervalSince(start)
        let sorted = latencies.sorted()
        func q(_ p: Double) -> Double {
            sorted.isEmpty ? 0 : sorted[min(sorted.count - 1, Int(p * Double(sorted.count)))]
        }
        let w = Double(max(workers, 1))
        print(String(
            format: "BENCH workers=%d samples=%d wall=%.1fs samples/s=%.2f lat p50=%.2f p90=%.2f p99=%.2f max=%.2f | per worker busy: source=%.1fs degrade=%.1fs prep=%.1fs",
            workers, count, wall, Double(count) / wall, q(0.5), q(0.9), q(0.99), sorted.last ?? 0,
            ValClock.decodeSource / w, ValClock.degrade / w, ValClock.preprocess / w
        ))
    }
}
