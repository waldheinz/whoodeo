import Foundation

/// Tells macOS that the app is computing for the user, so App Nap leaves it alone. A window that is
/// hidden, covered or on another Space otherwise gets coalesced timers and a throttled CPU and disk,
/// and background fill slows to a fraction. Calls nest; the assertion is dropped a little after the
/// last stretch of work ended, so the short gaps between two frames do not release it.
nonisolated enum ComputeActivity {
    private static let lock = NSLock()
    private static var busy = 0
    private static var generation = 0
    private static var token: NSObjectProtocol?
    private static let graceSeconds: TimeInterval = 3

    static func begin() {
        lock.lock()
        busy += 1
        generation += 1
        if token == nil {
            token = ProcessInfo.processInfo.beginActivity(
                options: [.userInitiated, .idleSystemSleepDisabled],
                reason: "Bilder werden hochgerechnet"
            )
        }
        lock.unlock()
    }

    static func end() {
        lock.lock()
        busy = max(0, busy - 1)
        generation += 1
        let mark = generation
        let idle = busy == 0
        lock.unlock()
        guard idle else { return }
        DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + graceSeconds) {
            lock.lock()
            defer { lock.unlock() }
            guard mark == generation, busy == 0, let held = token else { return }
            ProcessInfo.processInfo.endActivity(held)
            token = nil
        }
    }
}
