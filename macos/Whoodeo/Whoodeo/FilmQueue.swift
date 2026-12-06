import Foundation
import os

/// A film that is not on screen, opened for the background fill: its own reader, model and archive.
struct QueuedFilm {
    var id: String
    var source: URL
    var map: FrameMap?
    var fields: Int
    var store: FrameStore
    var known: Coverage
    /// The pictures of the film's range, or of the whole film.
    var range: Range<Int>
    /// The FiLM inputs this archive was opened with; passed with every request.
    var condition: RequestCondition?
}

/// Fills the films that are not on screen, one after another in list order, each with its stored
/// model. It runs only while the film on screen needs no model work, so the viewer keeps the GPU.
/// Films without a model, or with a time plan that was never measured, are skipped.
@MainActor
final class FilmQueue {
    /// Its own engine: the film and package of the viewer stay loaded.
    let engine = Engine()
    private unowned let session: Session
    private(set) var target: QueuedFilm?
    private var loading: String?
    private var inFlight: [Int] = []
    /// Films left out until the next reset, with the reason.
    private var skipped: [String: String] = [:]
    private var token = 0
    private static let depth = 2

    init(session: Session) {
        self.session = session
    }

    /// The film the queue works on or opens. Nil when it is idle.
    var activeFilmID: String? { target?.id ?? loading }

    /// Why films were left out, for scripts.
    var skipNotes: [String: String] { skipped }

    /// Try every film again: after a change of range, model, folder or the fill switch.
    func reset() {
        skipped.removeAll()
        pump()
    }

    /// Forget the open film, for example before its cache goes. Call `engine.settle` after it.
    func stop() {
        token += 1
        target = nil
        loading = nil
        inFlight.removeAll()
        announce()
    }

    /// The sidebar shows which film the queue works on.
    private func announce() {
        let working = loading != nil || !inFlight.isEmpty ? activeFilmID : nil
        if session.queueFilmID != working { session.queueFilmID = working }
    }

    /// Hand the engine more work if the viewer leaves it free.
    func pump() {
        defer { announce() }
        if let target, target.id == session.scriptCurrentFilmID {
            stop()
        }
        guard session.queueMayRun, loading == nil else { return }
        if let target {
            while inFlight.count < Self.depth, let next = nextMissing(target) {
                request(next, in: target)
            }
            guard inFlight.isEmpty, nextMissing(target) == nil else { return }
            session.queuedFilmFinished(target)
            self.target = nil
        }
        guard let film = session.films.first(where: { needsWork($0) }) else { return }
        open(film)
    }

    private func needsWork(_ film: OpenFilm) -> Bool {
        guard film.id != session.scriptCurrentFilmID, skipped[film.id] == nil, film.fill else { return false }
        guard let path = film.upscaler, !path.isEmpty, session.libraryModel(path: path) != nil else { return false }
        if session.exports[film.id] != nil, session.exports[film.id]?.isDone != true { return false }
        if (session.progress[film.id] ?? 0) < 1 { return true }
        return session.wantsAutoExport(film)
    }

    private func nextMissing(_ target: QueuedFilm) -> Int? {
        var index = target.range.lowerBound
        while let hole = target.known.nextMissing(after: index - 1, from: index, until: target.range.upperBound) {
            if !inFlight.contains(where: { $0 / target.fields == hole / target.fields }) { return hole }
            index = hole + 1
        }
        return nil
    }

    private func skip(_ id: String, _ reason: String) {
        skipped[id] = reason
        Log.fill.info("Warteschlange überspringt einen Film: \(reason, privacy: .public)")
    }

    /// Model first: it says how many pictures a frame has, and the film opens with that.
    private func open(_ film: OpenFilm) {
        guard let path = film.upscaler, let model = session.libraryModel(path: path) else { return }
        let source = URL(fileURLWithPath: film.path)
        guard FileManager.default.fileExists(atPath: source.path) else {
            skip(film.id, "Datei fehlt")
            pump()
            return
        }
        token += 1
        let mine = token
        loading = film.id
        let preprocess = film.preprocess ?? .none
        let choice = session.codecChoice
        Log.fill.info("Warteschlange öffnet einen Film")
        engine.openModel(model.url) { [weak self] result in
            Task { @MainActor in
                guard let self, self.token == mine else { return }
                switch result {
                case .failure(let error):
                    self.fail(film.id, error.localizedDescription)
                case .success(let info):
                    self.resolveMap(film, source: source, preprocess: preprocess) { map in
                        guard self.token == mine else { return }
                        self.engine.openFilm(source, filmID: film.id, map: map, fields: info.outFrames) { result in
                            Task { @MainActor in
                                guard self.token == mine else { return }
                                switch result {
                                case .failure(let error):
                                    self.fail(film.id, error.localizedDescription)
                                case .success(let facts):
                                    var tag: String?
                                    var condition: RequestCondition?
                                    if info.takesCondition {
                                        let codec = CLI.wantedCodec(choice, film: facts.codec)
                                        let stored = InferenceSettings.controls(from: film.controls)
                                        let controls = Dictionary(uniqueKeysWithValues: info.controls.map { ($0, stored[$0] ?? 0) })
                                        condition = RequestCondition(codec: codec, controls: controls)
                                        self.engine.setCondition(codec, controls: controls)
                                        tag = InferenceSettings.cacheTag(codec: codec, controls: controls)
                                    }
                                    let used = facts.cycle == nil ? nil : map
                                    self.adopt(film, model: model.url, source: source, facts: facts, map: used, fields: info.outFrames, tag: tag, condition: condition)
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// The time plan the viewer would use. A plan that is on but was never measured skips the film:
    /// the measurement runs when the film is shown.
    private func resolveMap(_ film: OpenFilm, source: URL, preprocess: PreprocessConfig, done: @escaping @MainActor (FrameMap?) -> Void) {
        guard preprocess.plansTime else {
            done(nil)
            return
        }
        let id = film.id
        DispatchQueue.global(qos: .utility).async {
            let result = Result { try FrameExport.resolve(url: source, filmID: id, preprocess: preprocess) }
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    switch result {
                    case .success(let planned) where planned.plan != nil:
                        done(planned.film.map)
                    case .success:
                        self.fail(id, "Zeitstruktur noch nicht gemessen")
                    case .failure(let error):
                        self.fail(id, error.localizedDescription)
                    }
                }
            }
        }
    }

    private func adopt(_ film: OpenFilm, model: URL, source: URL, facts: FilmFacts, map: FrameMap?, fields: Int, tag: String?, condition: RequestCondition?) {
        let archive = FrameStore.archiveTag(tag, map, fields: fields)
        do {
            let store = try FrameStore.open(filmID: film.id, model: model, count: facts.count, condition: archive)
            let span = Session.span(film.range, starts: facts.starts, count: facts.count)
            target = QueuedFilm(
                id: film.id, source: source, map: map, fields: fields, store: store,
                known: store.coverage(), range: span.lowerBound..<(span.upperBound + 1),
                condition: condition
            )
            loading = nil
            noteProgress()
            pump()
        } catch {
            fail(film.id, error.localizedDescription)
        }
    }

    private func fail(_ id: String, _ reason: String) {
        if loading == id { loading = nil }
        if target?.id == id { target = nil }
        inFlight.removeAll()
        skip(id, reason)
        pump()
    }

    /// Every film in the queue has its fill on, so what it computes goes to its archive.
    private static let writing = FillGate(on: true)

    private func request(_ index: Int, in target: QueuedFilm) {
        inFlight.append(index)
        let mine = token
        let pictures = Pictures(key: target.id, archive: target.store, ram: nil, gate: Self.writing)
        engine.request(index, pictures: pictures, condition: target.condition, qos: .utility) { [weak self] result in
            Task { @MainActor in
                guard let self, self.token == mine else { return }
                self.inFlight.removeAll { $0 == index }
                switch result {
                case .success(let shown):
                    guard var current = self.target, current.id == target.id else { return }
                    let first = shown.index - shown.index % current.fields
                    for picture in first ..< first + current.fields where current.store.contains(picture) {
                        current.known.insert(picture)
                    }
                    self.target = current
                    if !shown.fromCache { self.session.noteScaled(1) }
                    self.noteProgress()
                    self.pump()
                case .failure(let error):
                    if error is CancellationError {
                        self.pump()
                        return
                    }
                    self.fail(target.id, error.localizedDescription)
                }
            }
        }
    }

    private func noteProgress() {
        guard let target else { return }
        let missing = target.known.missing(from: target.range.lowerBound, until: target.range.upperBound)
        session.noteProgress(id: target.id, missing: missing, total: target.range.count)
    }
}
