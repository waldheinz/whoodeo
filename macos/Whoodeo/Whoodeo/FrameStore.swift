import AVFoundation
import CoreMedia
import Foundation
import os
import VideoToolbox

/// Which frames of one film and model are already encoded.
nonisolated struct Coverage: Equatable {
    private(set) var count: Int
    private var words: [UInt64]

    init(count: Int) {
        self.count = max(count, 0)
        words = Array(repeating: 0, count: (self.count + 63) / 64)
    }

    func contains(_ index: Int) -> Bool {
        guard index >= 0, index < count else { return false }
        return words[index / 64] & (UInt64(1) << (index % 64)) != 0
    }

    mutating func insert(_ index: Int) {
        guard index >= 0, index < count, !contains(index) else { return }
        words[index / 64] |= UInt64(1) << (index % 64)
    }

    /// Frames already marked present. Bits past `count` are never set.
    var filled: Int {
        words.reduce(0) { $0 + $1.nonzeroBitCount }
    }

    /// Frames still absent in `lower..<upper`.
    func missing(from lower: Int, until upper: Int) -> Int {
        let start = max(0, lower)
        let end = min(count, upper)
        guard start < end else { return 0 }
        var missing = 0
        var index = start
        while index < end {
            let bit = index % 64
            let span = min(64 - bit, end - index)
            let mask: UInt64 = span == 64 ? .max : (UInt64(1) << span) - 1
            let present = ((words[index / 64] >> bit) & mask).nonzeroBitCount
            missing += span - present
            index += span
        }
        return missing
    }

    /// Inside `lower..<upper`: the next hole after `index`, then anything up to and including it.
    /// Nil when every frame there is present.
    func nextMissing(after index: Int, from lower: Int, until upper: Int) -> Int? {
        let low = max(lower, 0)
        let high = min(upper, count)
        guard low < high else { return nil }
        if let hole = firstEmpty(from: min(max(index + 1, low), high), until: high) { return hole }
        return firstEmpty(from: low, until: min(max(index + 1, low), high))
    }

    /// The frames of `lower..<upper`, counted from `lower`.
    func slice(from lower: Int, until upper: Int) -> Coverage {
        let low = max(lower, 0)
        let high = min(upper, count)
        var part = Coverage(count: max(high - low, 0))
        var index = low
        while index < high {
            if contains(index) { part.insert(index - low) }
            index += 1
        }
        return part
    }

    /// True when any frame in `lower..<upper` is present. An empty span checks `lower`.
    /// The seek bar asks this once per column, and playback redraws the thumb every frame.
    /// A `for frame in` loop paid for a generic iterator on each frame and could not keep
    /// up with the film, so this walks the bit words directly.
    func any(from lower: Int, until upper: Int) -> Bool {
        let start = max(0, lower)
        guard start < count else { return false }
        let end = min(count, max(upper, start + 1))
        guard start < end else { return false }
        var index = start
        while index < end {
            let bit = index % 64
            let span = min(64 - bit, end - index)
            let mask: UInt64 = span == 64 ? .max : (UInt64(1) << span) - 1
            if (words[index / 64] >> bit) & mask != 0 { return true }
            index += span
        }
        return false
    }

    private func firstEmpty(from lower: Int, until upper: Int) -> Int? {
        var index = max(lower, 0)
        while index < upper {
            let bit = index % 64
            let wordEnd = min(upper, index + (64 - bit))
            var bits = words[index / 64] >> bit
            var cursor = index
            while cursor < wordEnd {
                if bits & 1 == 0 { return cursor }
                bits >>= 1
                cursor += 1
            }
            index = wordEnd
        }
        return nil
    }
}

/// Append-only ProRes frames, in the flavor recorded in `meta.json` (4444 for archives from before the setting). A slot table points at each frame, so a seek can fill one hole.
/// The table in RAM follows every stored frame. `slots` on disk is updated from a patch of the
/// runs that changed, about once a minute and again when the archive closes. Each picture is synchronized in `append`,
/// before that patch is renamed into place, so a published slot never points at bytes still in the cache.
/// Playback reads through its own handle and decoder, so an append can proceed.
/// `put` only encodes. The encoded picture waits in a short queue in RAM and counts as stored right away;
/// a writer queue per archive appends it to `frames` and does the periodic checkpoint, so a slow disk
/// holds up the model only when the queue is full. `lock` guards bookkeeping and never disk I/O.
nonisolated final class FrameStore: @unchecked Sendable {
    let count: Int
    private(set) var width: Int
    private(set) var height: Int

    /// Unpublished slots may sit in RAM for this long. A crash recomputes that stretch.
    private static let checkpointInterval: TimeInterval = 60

    /// Encoded pictures that may wait for the disk. The caller of `put` waits beyond this.
    private static let queueDepth = 16
    /// A wait or a write longer than this is logged.
    private static let slowSeconds: TimeInterval = 0.2
    /// Contiguous space reserved ahead of the written end of `frames`, in these steps.
    private static let reserveChunk: UInt64 = 1 << 30

    private let directory: URL
    /// A condition so a caller can wait for room in `pending`. Used as a plain lock elsewhere.
    private let lock = NSCondition()
    /// Appends and checkpoints, one at a time and in the order of `put`.
    private let writeQueue = DispatchQueue(label: "whoodeo.framestore.writer")
    /// Encoded pictures not yet in `frames`, and the order they were put in. Both under `lock`.
    private var pending: [Int: Data] = [:]
    private var order: [Int] = []
    /// `meta.json` and `format.plist` still to be written before the next append. Under `lock`.
    private var metaDirty = false
    private var extensionsDirty = false
    private let publishLock = NSLock()
    /// No more pictures are taken. Under `lock`.
    private var closed = false
    /// The files are closed and the index is final. Under `publishLock`, and `readLock` for the read handle.
    private var released = false
    private var readReleased = false
    private let readLock = NSLock()
    private let decodeLock = NSLock()
    private var slots: [Slot]
    /// Frame indexes stored since the last patch that reached disk.
    private var dirty: Set<Int> = []
    private var dirtySinceUptime: TimeInterval?
    /// After a failed checkpoint, wait before trying again so fill does not stall on every frame.
    private var holdUntilUptime: TimeInterval = 0
    private var dataHandle: FileHandle
    private var readHandle: FileHandle
    private var slotHandle: FileHandle
    /// Physical end of reserved space in `frames`. F_PREALLOCATE does not move the logical size.
    private var reservedEnd: UInt64 = 0
    private var extensionsData: Data?
    private var format: CMVideoFormatDescription?
    private var encoder: VTCompressionSession?
    private var decoder: VTDecompressionSession?
    private var transfer: ColorTransfer?
    private var stamp: CMTimeValue = 0
    /// The ProRes flavor of this archive. Fixed once the archive exists.
    private(set) var codec: CacheCodec

    /// Cache gate, taken after the film-list lock. Held only around directory claims, not while a large folder is deleted.
    private static let gate = NSLock()
    /// Archives that are open. Deleting a folder closes them first. Under `gate`.
    private static let live = NSHashTable<FrameStore>.weakObjects()
    /// Folders currently being deleted (standardized paths). `open` refuses archives under these. Under `gate`.
    private static var removing: Set<String> = []

    /// The configured cache folder (Einstellungen), the default under Application Support otherwise.
    static var cacheRoot: URL { CacheSettings.root }

    /// Digest of the file as it is now. Call this once, when the film is added, and store the result.
    static func filmDigest(of url: URL) -> String {
        ModelCacheKey.digest(ModelCacheKey.identity(url))
    }

    /// `filmID` is the digest stored on the film. Opening does not hash the file again.
    /// Suffix of a model's cache folder. It named the compute unit when the app had a choice;
    /// everything runs on the GPU now, and the suffix stays so the caches stay valid.
    static let unitSuffix = "gpu"

    /// Folder name of a model's archive, optionally plus the condition of a `-cond` package.
    /// The digest is of this package's path and weight.bin, so an align package
    /// does not share a cache with a model that has no alignment.
    static func folderName(model: URL, condition: String? = nil) -> String {
        ModelCacheKey.folderName(model: model, condition: condition)
    }

    /// Suffix of a model's archive: FiLM condition, then the preprocessing, then pictures per
    /// frame. Nil without any of those, so older caches keep their names.
    static func archiveTag(_ condition: String?, _ map: FrameMap?, fields: Int) -> String? {
        let parts = [condition, map?.cacheTag, fields > 1 ? "f\(fields)" : nil].compactMap { $0 }
        return parts.isEmpty ? nil : parts.joined(separator: "-")
    }

    private static func directory(filmID: String, model: URL, condition: String?) throws -> URL {
        try CacheSettings.availableRoot()
            .appendingPathComponent(filmID, isDirectory: true)
            .appendingPathComponent(folderName(model: model, condition: condition), isDirectory: true)
    }

    /// The archive when there is one for this key; never creates one. Only the fill (`open`) creates archives.
    static func openExisting(filmID: String, model: URL, count: Int, condition: String? = nil) -> FrameStore? {
        guard let root = try? directory(filmID: filmID, model: model, condition: condition),
              FileManager.default.fileExists(atPath: root.appendingPathComponent("meta.json").path)
        else { return nil }
        return try? open(filmID: filmID, model: model, count: count, condition: condition)
    }

    static func open(filmID: String, model: URL, count: Int, condition: String? = nil) throws -> FrameStore {
        guard count > 0 else { throw CLIError("der Film hat keine Bilder") }
        let root = try directory(filmID: filmID, model: model, condition: condition)
        gate.lock()
        defer { gate.unlock() }
        guard !isBlocked(root) else { throw CLIError("Dieser Cache wird gerade gelöscht") }
        // One archive, one object: the viewer, an export and the background fill share it, so no
        // second writer publishes an older index over the first one's.
        let path = root.standardizedFileURL.path
        if let shared = live.allObjects.first(where: { $0.directory.standardizedFileURL.path == path && $0.count == count && $0.isOpen }) {
            return shared
        }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let store = try FrameStore(directory: root, count: count)
        live.add(store)
        if let db = WhoodeoDB.shared {
            try? db.registerCache(forModel: model, filmID: filmID, condition: condition)
        }
        return store
    }

    /// Deletes one film directory and every model archive in it.
    /// The folder is marked first, so no archive under it can be opened meanwhile. Every open archive below it is
    /// closed: its queue is written, its index published, its files released. Only then the folder goes.
    static func removeCache(id: String) throws {
        guard CacheSettings.isAvailable else { return }
        let directory = cacheRoot.appendingPathComponent(id, isDirectory: true)
        try evict(directory) {
            var directoryFlag: ObjCBool = false
            guard FileManager.default.fileExists(atPath: directory.path, isDirectory: &directoryFlag),
                  directoryFlag.boolValue else { return }
            try FileManager.default.removeItem(at: directory)
        }
    }

    /// Deletes the model archives of one film except the folder named `keeping`. Other files of the film
    /// (the time measurement) stay. Every open archive in a deleted folder is closed first.
    static func removeArchives(filmID: String, keeping: String?) {
        guard CacheSettings.isAvailable else { return }
        let film = cacheRoot.appendingPathComponent(filmID, isDirectory: true)
        guard let archives = try? FileManager.default.contentsOfDirectory(
            at: film, includingPropertiesForKeys: [.isDirectoryKey], options: [.skipsHiddenFiles]
        ) else { return }
        var removed = 0
        for archive in archives {
            let name = archive.lastPathComponent
            guard name != keeping, !name.hasSuffix(".deleting"),
                  (try? archive.resourceValues(forKeys: [.isDirectoryKey]))?.isDirectory == true else { continue }
            if evictAndMoveAway(archive, to: film.appendingPathComponent(name + ".deleting")) { removed += 1 }
        }
        if removed > 0 { Log.fill.info("Alte Archive eines Films entfernt: \(removed, privacy: .public)") }
    }

    /// Whether `url` is inside a folder being deleted. Call this under `gate`.
    private static func isBlocked(_ url: URL) -> Bool {
        let path = url.standardizedFileURL.path
        return removing.contains { path == $0 || path.hasPrefix($0 + "/") }
    }

    /// Mark `folder` so `open` cannot create an archive under it, close every live archive below it, then run `body`.
    /// The mark is cleared afterwards. Call this without `gate`.
    private static func evict(_ folder: URL, then body: () throws -> Void) rethrows {
        let path = folder.standardizedFileURL.path
        let prefix = path + "/"
        gate.lock()
        removing.insert(path)
        let stores = live.allObjects.filter { store in
            let dir = store.directory.standardizedFileURL.path
            return dir == path || (dir + "/").hasPrefix(prefix)
        }
        gate.unlock()
        defer {
            gate.lock()
            removing.remove(path)
            gate.unlock()
        }
        for store in stores { store.close() }
        try body()
    }

    /// Close archives under `folder`, rename it aside under the gate, then delete the renamed folder.
    private static func evictAndMoveAway(_ folder: URL, to dest: URL) -> Bool {
        var claimed = false
        evict(folder) {
            gate.lock()
            try? FileManager.default.removeItem(at: dest)
            claimed = (try? FileManager.default.moveItem(at: folder, to: dest)) != nil
            gate.unlock()
        }
        if claimed { try? FileManager.default.removeItem(at: dest) }
        return claimed
    }

    /// Folders whose name is not a film id are renamed aside and then deleted.
    /// The rename is the claim. The delete happens without the gate, so opening another film does not wait on it.
    static func pruneCaches(isKept: @Sendable (String) -> Bool) {
        guard CacheSettings.isAvailable else { return }
        let root = cacheRoot
        guard let children = try? FileManager.default.contentsOfDirectory(
            at: root,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) else { return }
        for url in children {
            let values = try? url.resourceValues(forKeys: [.isDirectoryKey])
            guard values?.isDirectory != false else { continue }
            let name = url.lastPathComponent
            // A chosen folder may hold other files. Only folders named like a film digest are caches.
            guard CacheSettings.isFilmFolderName(name) else { continue }
            if name.hasSuffix(".deleting") {
                try? FileManager.default.removeItem(at: url)
                continue
            }
            if isKept(name) { continue }
            if evictAndMoveAway(url, to: root.appendingPathComponent(name + ".deleting")) {
                Log.fill.info("Cache ohne Film entfernt")
            }
        }
    }

    /// Key of a model's archives inside a film folder: the folder name up to "-<unit>".
    static func modelKey(of url: URL) -> String {
        ModelCacheKey.modelKey(of: url)
    }

    /// Deletes the model archives in every film folder whose model is gone or has changed.
    /// `keep` holds the `modelKey` of every package in the library.
    static func pruneModelCaches(keep: Set<String>) {
        guard CacheSettings.isAvailable else { return }
        let root = cacheRoot
        guard let films = try? FileManager.default.contentsOfDirectory(
            at: root,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) else { return }
        var removed = 0
        for film in films where !film.lastPathComponent.hasSuffix(".deleting") && CacheSettings.isFilmFolderName(film.lastPathComponent) {
            guard (try? film.resourceValues(forKeys: [.isDirectoryKey]))?.isDirectory == true,
                  let archives = try? FileManager.default.contentsOfDirectory(
                      at: film,
                      includingPropertiesForKeys: [.isDirectoryKey],
                      options: [.skipsHiddenFiles]
                  ) else { continue }
            for archive in archives {
                let name = archive.lastPathComponent
                if name.hasSuffix(".deleting") {
                    try? FileManager.default.removeItem(at: archive)
                    continue
                }
                guard (try? archive.resourceValues(forKeys: [.isDirectoryKey]))?.isDirectory == true else { continue }
                // `{digest}-gpu` or `{digest}-gpu-{codec}`: keep every archive of a library package.
                if keep.contains(where: { name.hasPrefix($0 + "-") }) { continue }
                if evictAndMoveAway(archive, to: film.appendingPathComponent(name + ".deleting")) {
                    removed += 1
                }
            }
        }
        if removed > 0 { Log.fill.info("Cache ohne Modell entfernt: \(removed)") }
    }

    func coverage() -> Coverage {
        lock.lock()
        defer { lock.unlock() }
        var marks = Coverage(count: count)
        for index in 0..<count where slots[index].present {
            marks.insert(index)
        }
        for index in pending.keys {
            marks.insert(index)
        }
        return marks
    }

    /// False once `close` ran.
    var isOpen: Bool {
        lock.lock()
        defer { lock.unlock() }
        return !closed
    }

    func dimensions() -> (width: Int, height: Int)? {
        lock.lock()
        defer { lock.unlock() }
        guard width > 0, height > 0 else { return nil }
        return (width, height)
    }

    func contains(_ index: Int) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard slots.indices.contains(index) else { return false }
        return slots[index].present || pending[index] != nil
    }

    /// Encode one finished frame and remember it. A frame that is already stored is left as it is.
    @discardableResult
    func put(rgb: [Float], width: Int, height: Int, index: Int) throws -> Data {
        guard slots.indices.contains(index) else { throw CLIError("Bild \(index) liegt außerhalb") }
        if let hit = try cached(index) { return hit }
        let encoded = try encode(rgb, width: width, height: height)
        return try enqueue(encoded, width: width, height: height, index: index)
    }

    /// Write everything in the queue, then publish the index. Quitting and dropping the archive both come through here.
    /// Not for the writer queue itself.
    func flush() {
        drain()
        publish(force: true)
    }

    /// The end of this archive: the queue is written, the index published, the files closed.
    /// A later `put` throws, and nothing of this archive touches the folder again.
    func close() {
        lock.lock()
        closed = true
        lock.broadcast()
        lock.unlock()
        drain()
        publish(force: true)
        publishLock.lock()
        defer { publishLock.unlock() }
        guard !released else { return }
        released = true
        // Logical size is already the written end; truncate releases unused preallocated space.
        if let end = try? dataHandle.seekToEnd() {
            try? dataHandle.truncate(atOffset: end)
        }
        try? dataHandle.close()
        try? slotHandle.close()
        readLock.lock()
        readReleased = true
        try? readHandle.close()
        readLock.unlock()
    }

    /// Returns when every picture put so far has been appended to `frames`.
    private func drain() {
        writeQueue.sync {}
    }

    func data(at index: Int) throws -> Data? {
        lock.lock()
        if let waiting = pending[index] {
            lock.unlock()
            return waiting
        }
        guard slots.indices.contains(index), slots[index].present else {
            lock.unlock()
            return nil
        }
        let slot = slots[index]
        lock.unlock()
        return try read(slot)
    }

    /// A sequential reader of stored picture bytes for a long pass such as export.
    /// It has its own handle, so a preview or fill read is not held behind a multi-megabyte pread.
    func cursor() throws -> Cursor {
        lock.lock()
        defer { lock.unlock() }
        if closed { throw CLIError("Der Cache ist geschlossen") }
        return try Cursor(store: self, url: directory.appendingPathComponent("frames"))
    }

    /// Reads upcoming frames in large contiguous preads so the disk stays busy.
    final class Cursor: @unchecked Sendable {
        private let store: FrameStore
        private let handle: FileHandle
        private let fd: Int32

        fileprivate init(store: FrameStore, url: URL) throws {
            self.store = store
            let handle = try FileHandle(forReadingFrom: url)
            self.handle = handle
            self.fd = handle.fileDescriptor
        }

        deinit {
            try? handle.close()
        }

        /// Frames from `start` up to `end`, at least one picture and at most about `limit` bytes.
        func fill(from start: Int, until end: Int, upToBytes limit: Int) throws -> [Int: Data] {
            struct Piece {
                let index: Int
                let offset: UInt64
                let length: Int
            }
            var pending: [Int: Data] = [:]
            var pieces: [Piece] = []
            var bytes = 0
            store.lock.lock()
            if store.closed {
                store.lock.unlock()
                throw CLIError("Der Cache ist geschlossen")
            }
            var index = start
            while index < end {
                let size: Int
                let piece: Piece?
                let waiting: Data?
                if let data = store.pending[index] {
                    size = data.count
                    piece = nil
                    waiting = data
                } else {
                    guard store.slots.indices.contains(index), store.slots[index].present else {
                        store.lock.unlock()
                        throw CLIError("Bild \(index + 1) fehlt im Cache")
                    }
                    let slot = store.slots[index]
                    size = Int(slot.length)
                    piece = Piece(index: index, offset: slot.offset, length: size)
                    waiting = nil
                }
                if bytes >= limit && (!pieces.isEmpty || !pending.isEmpty) { break }
                if let waiting { pending[index] = waiting }
                if let piece { pieces.append(piece) }
                bytes += size
                index += 1
            }
            store.lock.unlock()

            var result = pending
            guard !pieces.isEmpty else { return result }

            var runs: [(offset: UInt64, length: Int, frames: [(index: Int, offset: UInt64, length: Int)])] = []
            for piece in pieces.sorted(by: { $0.offset < $1.offset }) {
                let frame = (index: piece.index, offset: piece.offset, length: piece.length)
                if var last = runs.last, last.offset + UInt64(last.length) == piece.offset {
                    last.length += piece.length
                    last.frames.append(frame)
                    runs[runs.count - 1] = last
                } else {
                    runs.append((piece.offset, piece.length, [frame]))
                }
            }
            for run in runs {
                let data = try Self.read(fd: fd, offset: run.offset, count: run.length)
                var cursor = 0
                for frame in run.frames {
                    result[frame.index] = data.subdata(in: cursor ..< cursor + frame.length)
                    cursor += frame.length
                }
            }
            return result
        }

        private static func read(fd: Int32, offset: UInt64, count: Int) throws -> Data {
            var data = Data(count: count)
            let got = data.withUnsafeMutableBytes { raw -> Int in
                guard let base = raw.baseAddress else { return -1 }
                var done = 0
                while done < count {
                    let n = Darwin.pread(fd, base.advanced(by: done), count - done, off_t(offset) + off_t(done))
                    if n <= 0 { return n < 0 ? -1 : done }
                    done += n
                }
                return done
            }
            guard got == count else { throw CLIError("Cachebild ist abgeschnitten") }
            return data
        }
    }

    /// One stored ProRes access unit, timed on the film clock. The display layer decodes it.
    /// The file read stays outside `decodeLock`; only the format description needs that lock.
    func sample(at index: Int, time: CMTime, duration: CMTime) throws -> CMSampleBuffer {
        guard let data = try data(at: index) else { throw CLIError("Bild \(index) fehlt im Cache") }
        decodeLock.lock()
        defer { decodeLock.unlock() }
        return try sampleBuffer(data, time: time, duration: duration)
    }

    /// Decode one stored frame to 16-bit RGBA for the preview and for a transcode.
    func image(at index: Int) throws -> CVPixelBuffer {
        guard let data = try data(at: index) else { throw CLIError("Bild \(index) fehlt im Cache") }
        decodeLock.lock()
        defer { decodeLock.unlock() }
        let sample = try sampleBuffer(data, time: .zero, duration: .invalid)
        let session = try decoderSession()
        let decoded = DecodedImage()
        let gate = DispatchSemaphore(value: 0)
        let status = VTDecompressionSessionDecodeFrame(session, sampleBuffer: sample, flags: [], infoFlagsOut: nil) { result, _, buffer, _, _ in
            decoded.status = result
            decoded.image = buffer
            gate.signal()
        }
        guard status == noErr else { throw CLIError("Cache liest Bild \(index) nicht (\(status))") }
        guard gate.wait(timeout: .now() + 30) == .success else {
            throw CLIError("Cache liest Bild \(index) nicht")
        }
        guard decoded.status == noErr, let image = decoded.image else {
            throw CLIError("Cache liest Bild \(index) nicht (\(decoded.status))")
        }
        guard CVPixelBufferGetPixelFormatType(image) == kCVPixelFormatType_64RGBALE else {
            throw CLIError("Cache liefert ein unbekanntes Bildformat")
        }
        return image
    }

    func videoFormat() throws -> CMVideoFormatDescription {
        try formatDescription()
    }

    func sampleBuffer(_ data: Data, time: CMTime, duration: CMTime) throws -> CMSampleBuffer {
        let format = try formatDescription()
        var block: CMBlockBuffer?
        let created = CMBlockBufferCreateWithMemoryBlock(
            allocator: kCFAllocatorDefault,
            memoryBlock: nil,
            blockLength: data.count,
            blockAllocator: kCFAllocatorDefault,
            customBlockSource: nil,
            offsetToData: 0,
            dataLength: data.count,
            flags: 0,
            blockBufferOut: &block
        )
        guard created == kCMBlockBufferNoErr, let block else {
            throw CLIError("Cachepuffer (\(created))")
        }
        let copied = data.withUnsafeBytes { raw in
            CMBlockBufferReplaceDataBytes(
                with: raw.baseAddress!,
                blockBuffer: block,
                offsetIntoDestination: 0,
                dataLength: data.count
            )
        }
        guard copied == kCMBlockBufferNoErr else { throw CLIError("Cachepuffer (\(copied))") }
        var size = data.count
        var timing = CMSampleTimingInfo(duration: duration, presentationTimeStamp: time, decodeTimeStamp: .invalid)
        var sample: CMSampleBuffer?
        let status = CMSampleBufferCreateReady(
            allocator: kCFAllocatorDefault,
            dataBuffer: block,
            formatDescription: format,
            sampleCount: 1,
            sampleTimingEntryCount: 1,
            sampleTimingArray: &timing,
            sampleSizeEntryCount: 1,
            sampleSizeArray: &size,
            sampleBufferOut: &sample
        )
        guard status == noErr, let sample else { throw CLIError("Cachebild (\(status))") }
        return sample
    }

    private init(directory: URL, count: Int) throws {
        self.directory = directory
        self.count = count
        let metaURL = directory.appendingPathComponent("meta.json")
        let slotURL = directory.appendingPathComponent("slots")
        let dataURL = directory.appendingPathComponent("frames")
        if let stored = try Self.meta(at: metaURL), stored.version == 1, stored.count == count {
            width = stored.width
            height = stored.height
            // No frame yet: the archive takes the flavor chosen now.
            codec = stored.width == 0 ? CacheSettings.codec : stored.codec.flatMap(CacheCodec.init(rawValue:)) ?? CacheCodec.legacy
        } else {
            width = 0
            height = 0
            codec = CacheSettings.codec
            try? FileManager.default.removeItem(at: slotURL)
            try? FileManager.default.removeItem(at: dataURL)
            try? FileManager.default.removeItem(at: directory.appendingPathComponent("format.plist"))
            try? FileManager.default.removeItem(at: directory.appendingPathComponent("slots.patch"))
            try? FileManager.default.removeItem(at: directory.appendingPathComponent("slots.patch.tmp"))
            try Self.write(Meta(version: 1, count: count, width: 0, height: 0, codec: codec.rawValue), to: metaURL)
        }
        if !FileManager.default.fileExists(atPath: slotURL.path) {
            FileManager.default.createFile(atPath: slotURL.path, contents: Data(count: count * Slot.size))
        }
        if !FileManager.default.fileExists(atPath: dataURL.path) {
            FileManager.default.createFile(atPath: dataURL.path, contents: Data())
        }
        slotHandle = try FileHandle(forUpdating: slotURL)
        dataHandle = try FileHandle(forUpdating: dataURL)
        readHandle = try FileHandle(forReadingFrom: dataURL)
        let raw = try Data(contentsOf: slotURL)
        guard raw.count == count * Slot.size else {
            throw CLIError("Cache-Index passt nicht zum Film")
        }
        slots = (0..<count).map { Slot(raw, at: $0) }
        extensionsData = try? Data(contentsOf: directory.appendingPathComponent("format.plist"))
        try recoverIndex()
        reservedEnd = try dataHandle.seekToEnd()
    }

    deinit {
        // A queued write holds a reference, so none is left here. The last release may run on the writer queue.
        publish(force: true)
        if let encoder { VTCompressionSessionInvalidate(encoder) }
        decodeLock.lock()
        if let decoder { VTDecompressionSessionInvalidate(decoder) }
        decoder = nil
        decodeLock.unlock()
        if !released {
                try? dataHandle.close()
            try? readHandle.close()
            try? slotHandle.close()
        }
    }

    /// Playback and export. Frames are append-only, so the bytes at `slot.offset` stay put.
    /// This does not take `lock`. The slot itself was copied under the lock.
    private func read(_ slot: Slot) throws -> Data {
        readLock.lock()
        defer { readLock.unlock() }
        guard !readReleased else { throw CLIError("Der Cache ist geschlossen") }
        let data = try autoreleasepool {
            try readHandle.seek(toOffset: slot.offset)
            return try readHandle.read(upToCount: Int(slot.length))
        }
        guard let data, data.count == slot.length else {
            throw CLIError("Cachebild ist abgeschnitten")
        }
        return data
    }

    /// Writer queue only. The picture bytes are a normal write; the slot is bookkeeping for the caller.
    private func append(_ data: Data) throws -> Slot {
        guard data.count <= Int(UInt32.max) else {
            throw CLIError("Cachebild ist zu groß")
        }
        try dataHandle.seekToEnd()
        let offset = try dataHandle.offset()
        reserve(upTo: offset + UInt64(data.count))
        try dataHandle.write(contentsOf: data)
        // Every picture goes to the disk now. Left to the kernel, dirty data piles up and its flush
        // every 30 s holds `frames` for seconds: appends and reads of the archive wait together.
        // A slot is only in the table after this, so a published slot never points at unwritten bytes.
        try dataHandle.synchronize()
        CacheBudget.add(data.count)
        return Slot(offset: offset, length: UInt32(data.count), flags: 1)
    }

    /// Reserve disk space past the logical end of `frames`, in 1 GB steps. The logical size stays
    /// put, so slot offsets and `recoverIndex` keep using the written end. If a contiguous
    /// allocation is not possible, the same request is tried without that flag; if that fails too,
    /// writes continue without a reservation.
    private func reserve(upTo needed: UInt64) {
        guard needed > reservedEnd else { return }
        var length = Self.reserveChunk
        while reservedEnd + length < needed {
            length += Self.reserveChunk
        }
        var store = fstore_t(
            fst_flags: UInt32(F_ALLOCATECONTIG | F_ALLOCATEALL),
            fst_posmode: F_PEOFPOSMODE,
            fst_offset: 0,
            fst_length: off_t(length),
            fst_bytesalloc: 0
        )
        let fd = dataHandle.fileDescriptor
        if fcntl(fd, F_PREALLOCATE, &store) == -1 {
            store.fst_flags = UInt32(F_ALLOCATEALL)
            store.fst_bytesalloc = 0
            if fcntl(fd, F_PREALLOCATE, &store) == -1 {
                reservedEnd = max(reservedEnd + length, needed)
                return
            }
        }
        if store.fst_bytesalloc > 0 {
            reservedEnd += UInt64(store.fst_bytesalloc)
        } else {
            reservedEnd = max(reservedEnd + length, needed)
        }
    }

    /// A picture that is stored or still waiting for the disk. Nil when neither.
    private func cached(_ index: Int) throws -> Data? {
        lock.lock()
        if let waiting = pending[index] {
            lock.unlock()
            return waiting
        }
        let slot = slots[index]
        lock.unlock()
        return slot.present ? try read(slot) : nil
    }

    /// Put one encoded picture in the queue and start its write. Waits only while the queue is full.
    private func enqueue(_ encoded: Encoded, width: Int, height: Int, index: Int) throws -> Data {
        let waitStarted = ProcessInfo.processInfo.systemUptime
        lock.lock()
        while true {
            if closed {
                lock.unlock()
                throw CLIError("Der Cache ist geschlossen")
            }
            if let waiting = pending[index] {
                lock.unlock()
                return waiting
            }
            if slots[index].present {
                let slot = slots[index]
                lock.unlock()
                return try read(slot)
            }
            if pending.count < Self.queueDepth { break }
            lock.wait()
        }
        defer { lock.unlock() }
        let waited = ProcessInfo.processInfo.systemUptime - waitStarted
        if waited >= Self.slowSeconds {
            Log.fill.info("Cache-Warteschlange voll, Modell wartete \(Int(waited * 1000), privacy: .public) ms")
        }
        if self.width == 0 {
            self.width = width
            self.height = height
            metaDirty = true
        } else if self.width != width || self.height != height {
            throw CLIError("Cache erwartet \(self.width)×\(self.height), Bild \(index) ist \(width)×\(height)")
        }
        if extensionsData == nil {
            extensionsData = encoded.extensions
            extensionsDirty = true
            decodeLock.lock()
            format = nil
            if let decoder {
                VTDecompressionSessionInvalidate(decoder)
                self.decoder = nil
            }
            decodeLock.unlock()
        }
        pending[index] = encoded.data
        order.append(index)
        writeQueue.async { self.writeNext() }
        return encoded.data
    }

    /// Writer queue: store the oldest waiting picture, then run the checkpoint when it is due.
    /// A picture stays in `pending` until its slot is in the table, so it is never missing in between.
    /// A failed write is logged and the picture is dropped; a later `put` encodes it again.
    private func writeNext() {
        lock.lock()
        guard let index = order.first, let data = pending[index] else {
            lock.unlock()
            return
        }
        let meta = metaDirty ? (width: width, height: height) : nil
        let plist = extensionsDirty ? extensionsData : nil
        lock.unlock()

        let started = ProcessInfo.processInfo.systemUptime
        var wroteMeta = false
        var wrotePlist = false
        var slot: Slot?
        do {
            if let meta {
                try Self.write(Meta(version: 1, count: count, width: meta.width, height: meta.height, codec: codec.rawValue), to: directory.appendingPathComponent("meta.json"))
                wroteMeta = true
            }
            if let plist {
                try plist.write(to: directory.appendingPathComponent("format.plist"), options: .atomic)
                wrotePlist = true
            }
            slot = try append(data)
        } catch {
            Log.fill.error("Cache schreibt Bild \(index, privacy: .public) nicht: \(error.localizedDescription, privacy: .public)")
        }
        let spent = ProcessInfo.processInfo.systemUptime - started
        if spent >= Self.slowSeconds {
            Log.fill.info("Cache schreibt langsam: \(Int(spent * 1000), privacy: .public) ms")
        }

        lock.lock()
        if wroteMeta { metaDirty = false }
        if wrotePlist { extensionsDirty = false }
        pending[index] = nil
        order.removeFirst()
        var due = false
        if let slot {
            slots[index] = slot
            dirty.insert(index)
            let now = ProcessInfo.processInfo.systemUptime
            if dirtySinceUptime == nil { dirtySinceUptime = now }
            due = dirtySinceUptime.map { now - $0 >= Self.checkpointInterval && now >= holdUntilUptime } ?? false
        }
        lock.broadcast()
        lock.unlock()
        if due { publish(force: false) }
    }

    /// Fold a leftover patch, then publish every slot that is already in RAM.
    /// Every picture in `frames` is already synchronized (see `append`), and the patch is only the runs
    /// frozen at that moment. Frames that arrive while this is in progress stay dirty.
    private func publish(force: Bool) {
        publishLock.lock()
        defer { publishLock.unlock() }
        guard !released else { return }
        do {
            try foldOrDiscard()
            let runs = copySnapshot(force: force)
            guard !runs.isEmpty else { return }
            let started = ProcessInfo.processInfo.systemUptime
            try writePatchAtomically(runs)
            try foldExistingPatch()
            let published = runs.reduce(0) { $0 + $1.slots.count }
            let spent = ProcessInfo.processInfo.systemUptime - started
            if spent >= Self.slowSeconds {
                Log.fill.info("Cache-Index veröffentlichen dauerte \(Int(spent * 1000), privacy: .public) ms")
            }
            Log.fill.debug("Cache-Index veröffentlicht, \(published, privacy: .public) Bilder")
        } catch {
            lock.lock()
            holdUntilUptime = ProcessInfo.processInfo.systemUptime + Self.checkpointInterval
            lock.unlock()
            Log.fill.error("Cache-Index bleibt unveröffentlicht: \(error.localizedDescription, privacy: .public)")
        }
    }

    /// Drop an unfinished temp patch, fold a published one, then drop frame bytes no slot names.
    private func recoverIndex() throws {
        if FileManager.default.fileExists(atPath: patchTempURL.path) {
            try? FileManager.default.removeItem(at: patchTempURL)
        }
        try foldOrDiscard()
        guard let end = publishedEnd() else { return }
        let fileEnd = try dataHandle.seekToEnd()
        if fileEnd > end {
            try dataHandle.truncate(atOffset: end)
            Log.fill.info("Cache kürzt \(fileEnd - end, privacy: .public) Bytes nach dem letzten veröffentlichten Bild")
        }
    }

    private var patchURL: URL { directory.appendingPathComponent("slots.patch") }
    private var patchTempURL: URL { directory.appendingPathComponent("slots.patch.tmp") }

    /// The highest end offset named by a present slot. Nil when a slot's range overflows.
    private func publishedEnd() -> UInt64? {
        var end: UInt64 = 0
        for slot in slots where slot.present {
            let (next, overflow) = slot.offset.addingReportingOverflow(UInt64(slot.length))
            if overflow { return nil }
            if next > end { end = next }
        }
        return end
    }

    /// Copy the dirty runs. Frames appended after this returns are not in the result.
    private func copySnapshot(force: Bool) -> [SlotRun] {
        lock.lock()
        defer { lock.unlock() }
        let now = ProcessInfo.processInfo.systemUptime
        if !force {
            if now < holdUntilUptime { return [] }
            guard let dirtySinceUptime, now - dirtySinceUptime >= Self.checkpointInterval else { return [] }
        }
        guard !dirty.isEmpty else { return [] }
        var runs: [SlotRun] = []
        for index in dirty.sorted() {
            let slot = slots[index]
            if var last = runs.last, last.first + last.slots.count == index {
                last.slots.append(slot)
                runs[runs.count - 1] = last
            } else {
                runs.append(SlotRun(first: index, slots: [slot]))
            }
        }
        return runs
    }

    /// A damaged patch is removed. An I/O error leaves it in place so the next open can try again.
    private func foldOrDiscard() throws {
        do {
            try foldExistingPatch()
        } catch is PatchRejected {
            Log.fill.error("Cache-Index-Patch wird verworfen")
            try? FileManager.default.removeItem(at: patchURL)
            try? synchronizeDirectory()
        }
    }

    /// Apply `slots.patch` onto the slot file. A format error is `PatchRejected` and writes nothing.
    /// Applying the same patch twice writes the same bytes.
    private func foldExistingPatch() throws {
        guard FileManager.default.fileExists(atPath: patchURL.path) else { return }
        let data = try Data(contentsOf: patchURL)
        let runs: [SlotRun]
        do {
            runs = try SlotPatch.decode(data, count: count)
        } catch {
            throw PatchRejected()
        }
        try writeRuns(runs)
        try slotHandle.synchronize()
        install(runs)
        try FileManager.default.removeItem(at: patchURL)
        try synchronizeDirectory()
        forget(runs)
    }

    private func writePatchAtomically(_ runs: [SlotRun]) throws {
        if FileManager.default.fileExists(atPath: patchTempURL.path) {
            try FileManager.default.removeItem(at: patchTempURL)
        }
        FileManager.default.createFile(atPath: patchTempURL.path, contents: nil)
        do {
            let handle = try FileHandle(forWritingTo: patchTempURL)
            defer { try? handle.close() }
            try handle.write(contentsOf: SlotPatch.encode(runs))
            try handle.synchronize()
        } catch {
            try? FileManager.default.removeItem(at: patchTempURL)
            throw error
        }
        guard !FileManager.default.fileExists(atPath: patchURL.path) else {
            try? FileManager.default.removeItem(at: patchTempURL)
            throw CLIError("Cache-Index-Patch liegt schon vor")
        }
        try FileManager.default.moveItem(at: patchTempURL, to: patchURL)
        try synchronizeDirectory()
    }

    private func writeRuns(_ runs: [SlotRun]) throws {
        for run in runs {
            guard run.first >= 0, run.slots.count <= count, run.first <= count - run.slots.count else {
                throw CLIError("Cache-Index-Patch ist beschädigt")
            }
            var bytes = Data()
            bytes.reserveCapacity(run.slots.count * Slot.size)
            for slot in run.slots {
                bytes.append(slot.bytes)
            }
            try slotHandle.seek(toOffset: UInt64(run.first * Slot.size))
            try slotHandle.write(contentsOf: bytes)
        }
    }

    private func install(_ runs: [SlotRun]) {
        lock.lock()
        defer { lock.unlock() }
        for run in runs {
            for (offset, slot) in run.slots.enumerated() {
                slots[run.first + offset] = slot
            }
        }
    }

    /// Drop published indexes from the dirty set. A slot that no longer matches stays dirty.
    private func forget(_ runs: [SlotRun]) {
        guard !runs.isEmpty else { return }
        lock.lock()
        defer { lock.unlock() }
        for run in runs {
            for (offset, slot) in run.slots.enumerated() {
                let index = run.first + offset
                if slots.indices.contains(index), slots[index] == slot {
                    dirty.remove(index)
                }
            }
        }
        if dirty.isEmpty { dirtySinceUptime = nil }
        holdUntilUptime = 0
    }

    private func synchronizeDirectory() throws {
        let fd = Darwin.open(directory.path, O_RDONLY)
        guard fd >= 0 else {
            throw CLIError("Cache-Ordner lässt sich nicht öffnen (\(Darwin.errno))")
        }
        defer { Darwin.close(fd) }
        guard Darwin.fsync(fd) == 0 else {
            throw CLIError("Cache-Ordner bleibt unveröffentlicht (\(Darwin.errno))")
        }
    }

    private struct Encoded {
        var data: Data
        var extensions: Data
    }

    /// ProRes wants a rising timestamp inside one session. The number is not the film time.
    private func encode(_ rgb: [Float], width: Int, height: Int) throws -> Encoded {
        let session = try encoderSession(width: width, height: height)
        let buffer = try colorTransfer().convert(
            rgb,
            width: width,
            height: height,
            format: codec.pixelFormat,
            pool: nil
        )
        stamp += 1
        let time = CMTime(value: stamp, timescale: 600)
        var encoded: Data?
        var extensions: Data?
        var encodeStatus: OSStatus = noErr
        let gate = DispatchSemaphore(value: 0)
        let status = VTCompressionSessionEncodeFrame(session, imageBuffer: buffer, presentationTimeStamp: time, duration: .invalid, frameProperties: nil, infoFlagsOut: nil) { result, _, sample in
            encodeStatus = result
            if result == noErr, let sample {
                encoded = Self.bytes(of: sample)
                if let format = CMSampleBufferGetFormatDescription(sample),
                   let raw = CMFormatDescriptionGetExtensions(format),
                   PropertyListSerialization.propertyList(raw, isValidFor: .binary),
                   let data = try? PropertyListSerialization.data(fromPropertyList: raw, format: .binary, options: 0) {
                    extensions = data
                }
            }
            gate.signal()
        }
        guard status == noErr else { throw CLIError("ProRes startet nicht (\(status))") }
        guard gate.wait(timeout: .now() + 30) == .success else { throw CLIError("ProRes antwortet nicht") }
        guard encodeStatus == noErr, let encoded, !encoded.isEmpty else {
            throw CLIError("ProRes schreibt Bild nicht (\(encodeStatus))")
        }
        let described: Data
        if let extensions {
            described = extensions
        } else if let extensionsData {
            described = extensionsData
        } else {
            throw CLIError("ProRes ohne Formatbeschreibung")
        }
        return Encoded(data: encoded, extensions: described)
    }

    private func encoderSession(width: Int, height: Int) throws -> VTCompressionSession {
        if let encoder { return encoder }
        let attributes: [CFString: Any] = [
            kCVPixelBufferPixelFormatTypeKey: NSNumber(value: codec.pixelFormat),
            kCVPixelBufferWidthKey: width,
            kCVPixelBufferHeightKey: height,
            kCVPixelBufferIOSurfacePropertiesKey: [:] as [String: Any],
        ]
        var session: VTCompressionSession?
        let status = VTCompressionSessionCreate(
            allocator: kCFAllocatorDefault,
            width: Int32(width),
            height: Int32(height),
            codecType: codec.codecType,
            encoderSpecification: nil,
            imageBufferAttributes: attributes as CFDictionary,
            compressedDataAllocator: nil,
            outputCallback: nil,
            refcon: nil,
            compressionSessionOut: &session
        )
        guard status == noErr, let session else { throw CLIError("ProRes startet nicht (\(status))") }
        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_RealTime, value: kCFBooleanFalse)
        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_AllowFrameReordering, value: kCFBooleanFalse)
        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_ColorPrimaries, value: kCVImageBufferColorPrimaries_ITU_R_709_2)
        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_TransferFunction, value: kCVImageBufferTransferFunction_ITU_R_709_2)
        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_YCbCrMatrix, value: kCVImageBufferYCbCrMatrix_ITU_R_709_2)
        let prepared = VTCompressionSessionPrepareToEncodeFrames(session)
        guard prepared == noErr else { throw CLIError("ProRes startet nicht (\(prepared))") }
        encoder = session
        return session
    }

    private func decoderSession() throws -> VTDecompressionSession {
        if let decoder { return decoder }
        let format = try formatDescription()
        let attributes: [CFString: Any] = [
            kCVPixelBufferPixelFormatTypeKey: NSNumber(value: kCVPixelFormatType_64RGBALE),
            kCVPixelBufferIOSurfacePropertiesKey: [:] as [String: Any],
        ]
        var session: VTDecompressionSession?
        let status = VTDecompressionSessionCreate(
            allocator: kCFAllocatorDefault,
            formatDescription: format,
            decoderSpecification: nil,
            imageBufferAttributes: attributes as CFDictionary,
            outputCallback: nil,
            decompressionSessionOut: &session
        )
        guard status == noErr, let session else { throw CLIError("Decoder startet nicht (\(status))") }
        decoder = session
        return session
    }

    private func formatDescription() throws -> CMVideoFormatDescription {
        if let format { return format }
        guard let extensionsData else { throw CLIError("Cache hat noch kein Bildformat") }
        let object = try PropertyListSerialization.propertyList(from: extensionsData, options: [], format: nil)
        guard let extensions = object as? NSDictionary else {
            throw CLIError("Bildformat lässt sich nicht lesen")
        }
        var created: CMVideoFormatDescription?
        let status = CMVideoFormatDescriptionCreate(
            allocator: kCFAllocatorDefault,
            codecType: codec.codecType,
            width: Int32(width),
            height: Int32(height),
            extensions: extensions,
            formatDescriptionOut: &created
        )
        guard status == noErr, let created else { throw CLIError("Bildformat (\(status))") }
        format = created
        return created
    }

    private func colorTransfer() throws -> ColorTransfer {
        if let transfer { return transfer }
        let created = try ColorTransfer()
        transfer = created
        return created
    }

    private static func bytes(of sample: CMSampleBuffer) -> Data? {
        guard let block = CMSampleBufferGetDataBuffer(sample) else { return nil }
        let length = CMBlockBufferGetDataLength(block)
        guard length > 0 else { return nil }
        var data = Data(count: length)
        let status = data.withUnsafeMutableBytes { raw in
            CMBlockBufferCopyDataBytes(block, atOffset: 0, dataLength: length, destination: raw.baseAddress!)
        }
        return status == kCMBlockBufferNoErr ? data : nil
    }

    private struct Meta: Codable {
        var version: Int
        var count: Int
        var width: Int
        var height: Int
        /// `CacheCodec` raw value. Missing in archives from before the setting, which are ProRes 4444.
        var codec: String?
    }

    private static func meta(at url: URL) throws -> Meta? {
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        return try JSONDecoder().decode(Meta.self, from: Data(contentsOf: url))
    }

    private static func write(_ meta: Meta, to url: URL) throws {
        try JSONEncoder().encode(meta).write(to: url, options: .atomic)
    }

    /// The decode callback writes here. The caller waits on a semaphore, so the buffer is not used concurrently.
    private final class DecodedImage: @unchecked Sendable {
        var image: CVPixelBuffer?
        var status: OSStatus = noErr
    }

    /// A published patch that is not a well-formed run list. The slot file has not been touched.
    private struct PatchRejected: Error {}

    private struct SlotRun {
        var first: Int
        var slots: [Slot]
    }

    private enum SlotPatch {
        static func encode(_ runs: [SlotRun]) -> Data {
            var data = Data("WSP1".utf8)
            append(UInt32(runs.count), to: &data)
            for run in runs {
                append(UInt32(run.first), to: &data)
                append(UInt32(run.slots.count), to: &data)
                for slot in run.slots {
                    data.append(slot.bytes)
                }
            }
            return data
        }

        static func decode(_ data: Data, count: Int) throws -> [SlotRun] {
            guard data.count >= 8, data.prefix(4) == Data("WSP1".utf8) else { throw PatchRejected() }
            let runCount = Int(readUInt32(data, 4))
            var cursor = 8
            var runs: [SlotRun] = []
            var previousEnd = 0
            for _ in 0..<runCount {
                guard data.count >= 8, cursor <= data.count - 8 else { throw PatchRejected() }
                let first = Int(readUInt32(data, cursor))
                let n = Int(readUInt32(data, cursor + 4))
                cursor += 8
                guard n > 0, first >= previousEnd, first <= count, n <= count - first else { throw PatchRejected() }
                let bytes = n * Slot.size
                guard cursor <= data.count - bytes else { throw PatchRejected() }
                let slice = data.subdata(in: cursor..<(cursor + bytes))
                var decoded: [Slot] = []
                decoded.reserveCapacity(n)
                for index in 0..<n {
                    let slot = Slot(slice, at: index)
                    guard slot.present else { throw PatchRejected() }
                    decoded.append(slot)
                }
                runs.append(SlotRun(first: first, slots: decoded))
                previousEnd = first + n
                cursor += bytes
            }
            guard cursor == data.count else { throw PatchRejected() }
            return runs
        }

        private static func append(_ value: UInt32, to data: inout Data) {
            var little = value.littleEndian
            withUnsafeBytes(of: &little) { data.append(contentsOf: $0) }
        }

        private static func readUInt32(_ data: Data, _ offset: Int) -> UInt32 {
            var value: UInt32 = 0
            for step in 0..<4 {
                value |= UInt32(data[offset + step]) << (8 * step)
            }
            return value
        }
    }

    private struct Slot: Equatable {
        static let size = 16

        var offset: UInt64
        var length: UInt32
        var flags: UInt32

        var present: Bool { flags & 1 != 0 && length > 0 }

        init(offset: UInt64, length: UInt32, flags: UInt32) {
            self.offset = offset
            self.length = length
            self.flags = flags
        }

        init(_ data: Data, at index: Int) {
            let base = index * Slot.size
            offset = Self.integer(data, base, 8)
            length = UInt32(Self.integer(data, base + 8, 4))
            flags = UInt32(Self.integer(data, base + 12, 4))
        }

        var bytes: Data {
            var data = Data(count: Slot.size)
            Self.write(offset, into: &data, at: 0, count: 8)
            Self.write(UInt64(length), into: &data, at: 8, count: 4)
            Self.write(UInt64(flags), into: &data, at: 12, count: 4)
            return data
        }

        private static func integer(_ data: Data, _ offset: Int, _ count: Int) -> UInt64 {
            guard data.count >= offset + count else { return 0 }
            var value: UInt64 = 0
            for step in 0..<count {
                value |= UInt64(data[offset + step]) << (8 * step)
            }
            return value
        }

        private static func write(_ value: UInt64, into data: inout Data, at offset: Int, count: Int) {
            for step in 0..<count {
                data[offset + step] = UInt8((value >> (8 * step)) & 0xff)
            }
        }
    }
}
