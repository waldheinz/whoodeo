import Foundation

/// One original film, the source of on-the-fly training samples.
nonisolated struct TrainingSource: Equatable, Sendable {
    /// File name without extension, for logs and val captions.
    var name: String
    /// Relative to the dataset root.
    var path: String
    var split: String
    /// Pictures that samples may use: the container's count (no packets counted) minus its last second, since a header
    /// count is an estimate.
    var frames: Int
    var size: Int
    var modified: Date
}

/// The training data is every video file under the dataset root. A run scans it at its start and at every checkpoint:
/// new files join, vanished ones drop out. A file is opened once per version (size and modification time); an unchanged
/// file is not checked again, a changed one is checked anew. A file is left out (and logged once per version) while it
/// is empty, when it cannot be opened, or when it is too small or too short for the toolbox. A file that fails to
/// decode in the middle of a sample is blocked until its size or modification time changes. The val set of a run is the
/// list written at its start (`Models/<run>/val.txt`); later files are training data only.
nonisolated final class SourceScan: @unchecked Sendable {
    static let extensions: Set<String> = ["mp4", "m4v", "mov", "mkv", "avi", "webm", "ts", "m2ts", "mpg", "mpeg", "wmv", "flv"]

    private struct Key: Hashable {
        var path: String
        var size: Int
        var modified: Date
    }

    private struct Probe {
        var width: Int
        var height: Int
        var frames: Int
        var fps: Double
    }

    let root: URL
    private let lock = NSLock()
    /// Opened once per file version; a failure is kept too, so it is neither retried nor logged again.
    private var probes: [Key: Result<Probe, CLIError>] = [:]
    /// Path → version at the decode failure.
    private var blocked: [String: Key] = [:]
    private var logged: Set<String> = []
    /// Relative paths of the run's val files, once `bindVal` has read or written `val.txt`.
    private var valPaths: Set<String>?

    init(root: URL) {
        self.root = root
    }

    /// Path of `Models/<run>/val.txt`.
    static func valListURL(runName: String) -> URL {
        WhoodeoPaths.modelsDirectory.appendingPathComponent(runName, isDirectory: true).appendingPathComponent("val.txt")
    }

    /// Whether `path` is in the run's val list. Without a list every file is training data.
    func isVal(_ path: String) -> Bool {
        lock.withLock { valPaths?.contains(path) ?? false }
    }

    /// Reads the run's `val.txt`, or writes one when `write` is set and the file is missing: 10 % of `candidates`
    /// (at least one), drawn with `seed`. Called once per scanner; a second call does nothing.
    func bindVal(runName: String, seed: UInt64, write: Bool, from candidates: [String]) throws {
        if lock.withLock({ valPaths != nil }) { return }
        let url = Self.valListURL(runName: runName)
        if FileManager.default.fileExists(atPath: url.path) {
            let text = try String(contentsOf: url, encoding: .utf8)
            let paths = text.split(whereSeparator: \.isNewline).map { String($0).trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
            lock.withLock { valPaths = Set(paths) }
            return
        }
        guard write else {
            throw CLIError("keine Val-Liste unter Models/\(runName)/val.txt")
        }
        guard !candidates.isEmpty else {
            throw CLIError("keine Quellen, aus denen sich ein Val-Satz ziehen lässt")
        }
        let drawn = Self.drawVal(from: candidates, seed: seed)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try (drawn.joined(separator: "\n") + "\n").write(to: url, atomically: true, encoding: .utf8)
        lock.withLock { valPaths = Set(drawn) }
        fputs("val: \(drawn.count) von \(candidates.count) Quellen, Models/\(runName)/val.txt\n", stderr)
    }

    /// 10 % of `paths` (at least one), shuffled with `seed`, stored in sorted order.
    static func drawVal(from paths: [String], seed: UInt64) -> [String] {
        var rng = SplitMix64(seed: seed)
        var list = paths.sorted()
        if list.count > 1 {
            for i in stride(from: list.count - 1, through: 1, by: -1) {
                list.swapAt(i, Int(rng.next() % UInt64(i + 1)))
            }
        }
        let n = min(list.count, max(1, Int((Double(list.count) * 0.1).rounded())))
        return Array(list.prefix(n)).sorted()
    }

    /// Sets `split` from the bound val list (every file is train when there is no list). Logs listed val files that
    /// are gone; they are simply left out.
    func withSplit(_ sources: [TrainingSource]) -> [TrainingSource] {
        let tagged = sources.map { source -> TrainingSource in
            var source = source
            source.split = isVal(source.path) ? "val" : "train"
            return source
        }
        if let wanted = lock.withLock({ valPaths }) {
            let have = Set(tagged.map(\.path))
            for path in wanted.sorted() where !have.contains(path) {
                once("val-fehlt|\(path)", "Val-Quelle fehlt: \(path)")
            }
        }
        return tagged
    }

    /// The usable sources of both splits, by path. `minHeight` and `minFrames` are what one sample needs.
    func scan(minHeight: Int, minFrames: Int) -> [TrainingSource] {
        var found: [TrainingSource] = []
        for (path, key) in list().sorted(by: { $0.key < $1.key }) {
            let version = "\(path)|\(key.size)|\(key.modified.timeIntervalSince1970)"
            if key.size == 0 {
                once(version + "|leer", "übersprungen \(path): 0 Byte")
                continue
            }
            if isBlocked(key) { continue }
            let probe: Probe
            switch probed(key) {
            case .failure(let error):
                once(version + "|probe", "übersprungen \(path): \(error)")
                continue
            case .success(let value):
                probe = value
            }
            let frames = probe.frames - Int(probe.fps.rounded(.up))
            if probe.height < minHeight || frames < minFrames {
                once(version + "|klein", "übersprungen \(path): \(probe.width)x\(probe.height), \(probe.frames) Bilder (braucht \(minHeight) Zeilen und \(minFrames) Bilder)")
                continue
            }
            found.append(TrainingSource(
                name: ((path as NSString).lastPathComponent as NSString).deletingPathExtension, path: path,
                split: isVal(path) ? "val" : "train", frames: frames, size: key.size, modified: key.modified
            ))
        }
        return found
    }

    /// The video files under the root with size and modification time (of the target, for a symlink).
    private func list() -> [String: Key] {
        let keys: [URLResourceKey] = [.isRegularFileKey, .fileSizeKey, .contentModificationDateKey]
        guard let walk = FileManager.default.enumerator(at: root, includingPropertiesForKeys: keys, options: [.skipsHiddenFiles]) else {
            once("root", "Datenwurzel \(root.path) lässt sich nicht lesen")
            return [:]
        }
        let base = root.standardizedFileURL.path
        var files: [String: Key] = [:]
        for case let url as URL in walk {
            guard Self.extensions.contains(url.pathExtension.lowercased()),
                  let values = try? url.resolvingSymlinksInPath().resourceValues(forKeys: Set(keys)), values.isRegularFile == true
            else { continue }
            let full = url.standardizedFileURL.path
            let path = full.hasPrefix(base + "/") ? String(full.dropFirst(base.count + 1)) : full
            files[path] = Key(path: path, size: values.fileSize ?? 0, modified: values.contentModificationDate ?? .distantPast)
        }
        return files
    }

    /// A decode failure in a sample: the file stays out until it changes.
    func block(_ source: TrainingSource, _ error: Error) {
        lock.withLock { blocked[source.path] = Key(path: source.path, size: source.size, modified: source.modified) }
        fputs("gesperrt \(source.path) bis zur nächsten Änderung: \(error)\n", stderr)
    }

    func isBlocked(_ source: TrainingSource) -> Bool {
        lock.withLock { blocked[source.path] == Key(path: source.path, size: source.size, modified: source.modified) }
    }

    /// Still the version that failed; a changed file is unblocked and checked anew.
    private func isBlocked(_ key: Key) -> Bool {
        lock.withLock {
            guard let at = blocked[key.path] else { return false }
            if at == key { return true }
            blocked[key.path] = nil
            return false
        }
    }

    private func probed(_ key: Key) -> Result<Probe, CLIError> {
        if let hit = lock.withLock({ probes[key] }) { return hit }
        let result: Result<Probe, CLIError>
        do {
            let handle = try SourceHandle(url: root.appendingPathComponent(key.path), label: key.path)
            result = .success(Probe(width: handle.width, height: handle.height, frames: handle.count, fps: handle.fps))
            handle.close()
        } catch let error as CLIError {
            result = .failure(error)
        } catch {
            result = .failure(CLIError(error.localizedDescription))
        }
        lock.withLock {
            probes = probes.filter { $0.key.path != key.path }
            probes[key] = result
        }
        return result
    }

    private func once(_ key: String, _ line: String) {
        let fresh = lock.withLock { logged.insert(key).inserted }
        if fresh { fputs(line + "\n", stderr) }
    }
}
