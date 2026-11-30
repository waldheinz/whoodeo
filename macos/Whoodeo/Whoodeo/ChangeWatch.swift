import Foundation

/// Watches files and folders and calls `handler` on the main queue at most once per `interval`.
/// A training writes the database several times per step; without the pause every write
/// reloaded the model list and the training view.
final class ChangeWatch {
    private var sources: [DispatchSourceFileSystemObject] = []
    private let interval: TimeInterval
    private let handler: () -> Void
    private var pending = false

    init(_ urls: [URL], interval: TimeInterval = 1, handler: @escaping () -> Void) {
        self.interval = interval
        self.handler = handler
        for url in urls {
            let fd = Darwin.open(url.path, O_EVTONLY)
            guard fd >= 0 else { continue }
            let source = DispatchSource.makeFileSystemObjectSource(
                fileDescriptor: fd,
                eventMask: [.write, .extend, .rename, .delete, .attrib],
                queue: .main
            )
            source.setEventHandler { [weak self] in self?.changed() }
            source.setCancelHandler { Darwin.close(fd) }
            source.resume()
            sources.append(source)
        }
    }

    /// The model folder and the database with its WAL files.
    static var databaseFiles: [URL] {
        let db = WhoodeoPaths.databaseURL
        return [
            WhoodeoPaths.supportDirectory, db,
            URL(fileURLWithPath: db.path + "-wal"), URL(fileURLWithPath: db.path + "-shm"),
        ]
    }

    private func changed() {
        if pending { return }
        pending = true
        DispatchQueue.main.asyncAfter(deadline: .now() + interval) { [weak self] in
            guard let self else { return }
            self.pending = false
            self.handler()
        }
    }

    func cancel() {
        for source in sources { source.cancel() }
        sources.removeAll()
    }

    deinit { cancel() }
}
