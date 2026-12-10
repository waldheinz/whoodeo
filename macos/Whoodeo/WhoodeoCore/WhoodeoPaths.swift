import Foundation

/// Application Support folder, the SQLite database, and the model packages.
nonisolated enum WhoodeoPaths {
    static let appDefaultsSuite = "meins.whoodeo.Whoodeo"
    static let cacheDirectoryKey = "cacheDirectory"
    /// The originals the trainer reads; `sources.path` is relative to it.
    static let defaultDatasetRootPath = "/Volumes/Black Element/Whoodeo Train"

    private static let supportDirectoryURL: URL = {
        // `$WHOODEO_SUPPORT` replaces Application Support/Whoodeo (Models, Train, Cache, lr-find, default DB), e.g. for a
        // test. macOS finds Application Support from the user account, not from `$HOME`.
        let url: URL
        if let path = ProcessInfo.processInfo.environment["WHOODEO_SUPPORT"], !path.isEmpty {
            url = URL(fileURLWithPath: (path as NSString).expandingTildeInPath, isDirectory: true)
        } else {
            let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            url = base.appendingPathComponent("Whoodeo", isDirectory: true)
        }
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }()

    static var supportDirectory: URL { supportDirectoryURL }

    /// `$WHOODEO_DB` points the app and the trainer at another file, e.g. a copy for a test.
    static var databaseURL: URL {
        if let path = ProcessInfo.processInfo.environment["WHOODEO_DB"], !path.isEmpty {
            return URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
        }
        return supportDirectory.appendingPathComponent("whoodeo.sqlite")
    }

    private static let modelsDirectoryURL: URL = {
        let url = supportDirectory.appendingPathComponent("Models", isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }()

    static var modelsDirectory: URL { modelsDirectoryURL }

    static var defaultCacheRoot: URL {
        supportDirectory.appendingPathComponent("Cache", isDirectory: true)
    }

    /// Frozen VAE, VGG19, and SPyNet assets for the Swift trainer.
    static var trainDirectory: URL {
        let url = supportDirectory.appendingPathComponent("Train", isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    /// CSV and optional PNG of `whoodeo-train lr-find`.
    static var lrFindDirectory: URL {
        let url = supportDirectory.appendingPathComponent("lr-find", isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    /// The app's cache folder from its defaults, otherwise the default under Application Support.
    static func resolvedCacheRoot() -> URL {
        if let path = UserDefaults.standard.string(forKey: cacheDirectoryKey), !path.isEmpty {
            return URL(fileURLWithPath: path)
        }
        if let path = UserDefaults(suiteName: appDefaultsSuite)?.string(forKey: cacheDirectoryKey), !path.isEmpty {
            return URL(fileURLWithPath: path)
        }
        return defaultCacheRoot
    }
}
