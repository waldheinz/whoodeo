import Foundation
import MLX
import os

/// Process-wide MLX buffer cache. The cache holds freed GPU buffers for reuse;
/// it is not the working set of a loaded model. Two MLX processes share one Metal
/// working set (about three quarters of RAM), so each keeps the cache modest.
enum MLXCache {
    /// Enough for consecutive frames to reuse allocations, far below Metal's working set.
    static let appLimit = 12 << 30
    /// Default for the trainer; `--cache-gb` on whoodeo-train can raise or lower it.
    /// 32 GB reuses allocations in a GAN step and still leaves room for the app,
    /// which returns unused buffers when idle.
    static var trainLimit = 32 << 30

    static func useAppLimit() {
        Memory.cacheLimit = appLimit
    }

    static func useTrainLimit() {
        Memory.cacheLimit = trainLimit
    }

    private static let lock = NSLock()
    private static var busy = 0
    private static var generation = 0
    private static let idleDelay: TimeInterval = 1

    /// Call when a stretch of model work starts, paired with ``endWork()``.
    static func beginWork() {
        lock.lock()
        busy += 1
        generation += 1
        lock.unlock()
    }

    /// After the last stretch of work has been idle briefly, unused buffers go back to the system.
    static func endWork() {
        lock.lock()
        busy = max(0, busy - 1)
        generation += 1
        let token = generation
        let idle = busy == 0
        lock.unlock()
        guard idle else { return }
        DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + idleDelay) {
            lock.lock()
            let stale = token == generation && busy == 0
            lock.unlock()
            if stale { release() }
        }
    }

    /// Return unused buffers now, if no model work is running.
    static func releaseNow() {
        lock.lock()
        generation += 1
        let idle = busy == 0
        lock.unlock()
        if idle { release() }
    }

    private static func release() {
        let before = Memory.cacheMemory
        Memory.clearCache()
        if before > 0 {
            let gib = Double(1 << 30)
            let from = String(format: "%.2f", Double(before) / gib)
            let to = String(format: "%.2f", Double(Memory.cacheMemory) / gib)
            Log.model.info("MLX-Cache freigegeben: \(from, privacy: .public) → \(to, privacy: .public) GiB")
        }
    }
}
