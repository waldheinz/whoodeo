import Foundation
import os

/// One film the user has opened and not removed. `id` is the digest from the moment it was added.
nonisolated struct OpenFilm: Codable, Identifiable, Hashable, Sendable {
    var id: String
    var path: String
    var width: Int
    var height: Int
    var frames: Int
    /// Preprocessing and color of this film. Nil in lists from before the pipeline panel, which means off and neutral.
    var preprocess: PreprocessConfig?
    var grade: ColorGrade?
    /// Relative path of this film's upscale model under Models/. Empty means no upscaler.
    /// Nil in lists from before the per-film model means not yet chosen.
    var upscaler: String?
    /// Relative path of this film's reference model under Models/. Empty or nil means none.
    var reference: String?
    /// The codec the reference was set with, see `InferenceSettings`. Nil for a package without FiLM or from before it was stored.
    var referenceCodec: String?
    /// The control values (`FilmControl` name to value) the reference was set with. Nil for a package without controls.
    var referenceControls: [String: Float]?
    /// The current FiLM control values of this film, same form as `referenceControls`. Nil means all 0.
    var controls: [String: Float]?
    /// The part of the film to compute and export. Nil means the whole film.
    var range: FilmRange?
    /// Share of the range (or the whole film) already in the archive, 0…1. Nil until it was known once.
    var progress: Double?
    /// Codec condition of a FiLM package (`CodecChoice` raw value). Nil means automatic.
    var codec: String?
    /// The settings the user applied with „Anwenden“. Only these reach the archive, on screen and in the queue.
    /// Nil until they were applied once; the film is a draft until then.
    var applied: FilmSettings?
    /// What the last finished automatic export wrote, see `Session.exportMark`. A finished range with another mark exports again.
    var exported: ExportMark?
    /// Why the last automatic export failed. It is not tried again by itself; „Erneut exportieren“ clears it.
    var exportError: String?
    /// True when the file is not there. Set when the list is loaded or a drive is mounted, never from a view.
    var fileMissing = false

    /// The settings as they are now, applied or not.
    var settings: FilmSettings {
        FilmSettings(upscaler: upscaler, codec: codec, controls: controls, preprocess: preprocess, range: range)
    }

    /// The settings differ from the applied ones, or were never applied. Nothing of a draft goes to the archive.
    var isDraft: Bool { applied != settings }

    var name: String { URL(fileURLWithPath: path).lastPathComponent }

    private enum CodingKeys: String, CodingKey {
        case id, path, width, height, frames, preprocess, grade, upscaler, reference
        case referenceCodec, referenceControls, controls, range, progress, codec
        case applied, exported, exportError
    }

    var subtitle: String {
        if fileMissing { return "Datei fehlt" }
        guard frames > 0 else { return "Film" }
        let pictures = frames == 1 ? "1 Bild" : "\(frames) Bilder"
        return "\(width)×\(height) · \(pictures)"
    }

    init(id: String, path: String, width: Int, height: Int, frames: Int) {
        self.id = id
        self.path = path
        self.width = width
        self.height = height
        self.frames = frames
    }
}

/// Everything that decides which pictures a film's archive holds: model, codec, FiLM controls, preprocessing
/// and range. Grade and reference are not part of it; they never change the archive.
nonisolated struct FilmSettings: Codable, Hashable, Sendable {
    var upscaler: String?
    var codec: String?
    var controls: [String: Float]?
    var preprocess: PreprocessConfig?
    var range: FilmRange?
}

/// What an automatic export wrote: the applied settings and the export codec.
nonisolated struct ExportMark: Codable, Hashable, Sendable {
    var settings: FilmSettings
    var codec: String
}

/// A stretch of the film on its clock, in seconds from the first picture to the end of the last one.
/// Seconds, not picture numbers, so it stays put when the time plan or the pictures per frame change.
nonisolated struct FilmRange: Codable, Hashable, Sendable {
    var start: Double
    var end: Double
}

nonisolated struct FilmList: Codable, Sendable {
    var current: String
    var films: [OpenFilm]

    static let empty = FilmList(current: "", films: [])
}

/// The opened-film list in Application Support. The cache directories use the same ids.
/// Do not take the cache gate while this lock is held. Prune holds the gate and then reads the list.
nonisolated enum FilmLibrary {
    private static let lock = NSLock()

    static var file: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Whoodeo/films.json")
    }

    static func load() -> FilmList {
        lock.lock()
        defer { lock.unlock() }
        do {
            return try read()
        } catch {
            Log.fill.error("films.json nicht lesbar: \(error.localizedDescription, privacy: .public)")
            return .empty
        }
    }

    static func mutate<T>(_ body: (inout FilmList) throws -> T) throws -> T {
        lock.lock()
        defer { lock.unlock() }
        var list = try read()
        let value = try body(&list)
        try write(list)
        return value
    }

    /// The same path keeps the id it got the first time. A new path gets a new digest.
    static func insert(_ url: URL, into list: inout FilmList) throws -> String {
        let file = url.standardizedFileURL
        guard FileManager.default.fileExists(atPath: file.path) else {
            throw CLIError("Die Datei fehlt.")
        }
        guard FilmDrop.isFilm(file) else { throw CLIError("Das ist kein Film.") }
        if let existing = list.films.first(where: { $0.path == file.path }) {
            return existing.id
        }
        let id = FrameStore.filmDigest(of: file)
        if list.films.contains(where: { $0.id == id }) {
            throw CLIError("Diese ID gehört schon zu einem anderen Film.")
        }
        list.films.append(OpenFilm(id: id, path: file.path, width: 0, height: 0, frames: 0))
        return id
    }

    static func remember(_ id: String, width: Int, height: Int, frames: Int, in list: inout FilmList) {
        guard let index = list.films.firstIndex(where: { $0.id == id }) else { return }
        list.films[index].width = width
        list.films[index].height = height
        list.films[index].frames = frames
    }

    static func remember(_ id: String, preprocess: PreprocessConfig, in list: inout FilmList) {
        guard let index = list.films.firstIndex(where: { $0.id == id }) else { return }
        list.films[index].preprocess = preprocess == .none ? nil : preprocess
    }

    static func remember(_ id: String, grade: ColorGrade, in list: inout FilmList) {
        guard let index = list.films.firstIndex(where: { $0.id == id }) else { return }
        list.films[index].grade = grade.isNeutral ? nil : grade
    }

    static func remember(_ id: String, upscaler: String, in list: inout FilmList) {
        guard let index = list.films.firstIndex(where: { $0.id == id }) else { return }
        list.films[index].upscaler = upscaler
    }

    static func remember(_ id: String, reference: String, codec: String?, controls: [String: Float]?, in list: inout FilmList) {
        guard let index = list.films.firstIndex(where: { $0.id == id }) else { return }
        list.films[index].reference = reference
        list.films[index].referenceCodec = codec
        list.films[index].referenceControls = controls
    }

    static func remember(_ id: String, controls: [String: Float]?, in list: inout FilmList) {
        guard let index = list.films.firstIndex(where: { $0.id == id }) else { return }
        list.films[index].controls = controls
    }

    static func remember(_ id: String, range: FilmRange?, in list: inout FilmList) {
        guard let index = list.films.firstIndex(where: { $0.id == id }) else { return }
        list.films[index].range = range
    }

    static func remember(_ id: String, progress: Double?, in list: inout FilmList) {
        guard let index = list.films.firstIndex(where: { $0.id == id }) else { return }
        list.films[index].progress = progress
    }

    static func remember(_ id: String, exported: ExportMark, in list: inout FilmList) {
        guard let index = list.films.firstIndex(where: { $0.id == id }) else { return }
        list.films[index].exported = exported
        list.films[index].exportError = nil
    }

    static func remember(_ id: String, exportError: String?, in list: inout FilmList) {
        guard let index = list.films.firstIndex(where: { $0.id == id }) else { return }
        list.films[index].exportError = exportError
    }

    static func remember(_ id: String, codec: CodecChoice, in list: inout FilmList) {
        guard let index = list.films.firstIndex(where: { $0.id == id }) else { return }
        list.films[index].codec = codec == .auto ? nil : codec.rawValue
    }

    /// „Anwenden“: the settings as they are become the applied ones. A failed export of the old ones is forgotten.
    static func apply(_ id: String, in list: inout FilmList) {
        guard let index = list.films.firstIndex(where: { $0.id == id }) else { return }
        list.films[index].applied = list.films[index].settings
        list.films[index].exportError = nil
    }

    /// „Verwerfen“: back to the applied settings. Without any, nothing changes.
    static func discard(_ id: String, in list: inout FilmList) {
        guard let index = list.films.firstIndex(where: { $0.id == id }), let applied = list.films[index].applied else { return }
        list.films[index].upscaler = applied.upscaler
        list.films[index].codec = applied.codec
        list.films[index].controls = applied.controls
        list.films[index].preprocess = applied.preprocess
        list.films[index].range = applied.range
    }

    /// Drag and drop in the list: the films at `source` go before the film that was at `destination`.
    static func move(_ source: IndexSet, to destination: Int, in list: inout FilmList) {
        let moving = source.sorted().filter { list.films.indices.contains($0) }.map { list.films[$0] }
        var rest = list.films.enumerated().filter { !source.contains($0.offset) }.map(\.element)
        let at = min(max(destination - source.filter { $0 < destination }.count, 0), rest.count)
        rest.insert(contentsOf: moving, at: at)
        list.films = rest
    }

    /// A missing file is an empty list. A file that does not decode throws, so `mutate` will not overwrite it.
    private static func read() throws -> FilmList {
        let url = file
        guard FileManager.default.fileExists(atPath: url.path) else { return .empty }
        return try JSONDecoder().decode(FilmList.self, from: Data(contentsOf: url))
    }

    private static func write(_ list: FilmList) throws {
        let url = file
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(list).write(to: url, options: .atomic)
    }
}
