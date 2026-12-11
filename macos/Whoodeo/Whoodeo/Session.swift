import AppKit
import Combine
import CoreMedia
import CoreGraphics
import Darwin
import Foundation
import os
import UniformTypeIdentifiers

enum DisplayZoom: Hashable {
    case fit, full, double, percent(Int)
}

/// Logarithmic zoom. 100% sits in the middle, between 12.5% and 800%.
enum ZoomScale {
    static let minimum: CGFloat = 0.125
    static let maximum: CGFloat = 8

    static func position(for magnification: CGFloat) -> Double {
        let clamped = min(max(magnification, minimum), maximum)
        let span = log2(maximum / minimum)
        return Double(log2(clamped / minimum) / span)
    }

    static func magnification(for position: Double) -> CGFloat {
        let span = log2(maximum / minimum)
        let value = log2(minimum) + CGFloat(position) * span
        return min(max(pow(2, value), minimum), maximum)
    }

    /// Slider position of 100%. The system tick uses the same track as the thumb.
    static let hundred = position(for: 1)
}

enum MainPane: String, CaseIterable {
    case films, models
}

/// The playhead. Changes about ten times a second during playback, so only the views that show it observe this
/// object; `Session` itself does not publish it. Every `Session` publish re-evaluates every view that observes it.
@MainActor
final class PlayheadState: ObservableObject {
    @Published var index = 0
}

/// The zoom of the picture. Changes with every step of the slider or a pinch.
@MainActor
final class ZoomState: ObservableObject {
    @Published var zoomToFit = true
    @Published var magnification: CGFloat = 1
    @Published var placement = 0
}

/// The cache bar and the speed gauge, which follow the fill while it runs.
@MainActor
final class CacheGaugeState: ObservableObject {
    @Published var coverage = Coverage(count: 0)
    @Published var scaleRate: Double = 0
}

/// The film list and each row's status, kept apart from the playhead and the zoom.
/// Those change often; rebuilding the list then made zooming during playback stutter.
@MainActor
final class FilmListModel: ObservableObject {
    @Published var films: [OpenFilm] = []
    @Published var rows: [String: FilmState] = [:]
}

@MainActor
final class Session: ObservableObject {
    let filmListModel = FilmListModel()
    let playhead = PlayheadState()
    let zoomState = ZoomState()
    let cacheGauge = CacheGaugeState()
    var index: Int {
        get { playhead.index }
        set { playhead.index = newValue }
    }
    var zoomToFit: Bool {
        get { zoomState.zoomToFit }
        set { zoomState.zoomToFit = newValue }
    }
    var magnification: CGFloat {
        get { zoomState.magnification }
        set { zoomState.magnification = newValue }
    }
    private(set) var zoomPlacement: Int {
        get { zoomState.placement }
        set { zoomState.placement = newValue }
    }
    /// What the cache bar shows. It follows `known` at most twice a second while fill stores frame after frame.
    private(set) var coverage: Coverage {
        get { cacheGauge.coverage }
        set { cacheGauge.coverage = newValue }
    }
    /// Newly scaled frames per second. Zero when nothing is computing.
    /// Slow film stays visible: the pace follows the gap between frames, not a two-second window.
    private(set) var scaleRate: Double {
        get { cacheGauge.scaleRate }
        set { cacheGauge.scaleRate = newValue }
    }
    private var filmListWatch: AnyCancellable?
    /// Model packages by relative path and by file name, built when the library is scanned.
    private var modelsByPath: [String: LibraryModel] = [:]
    @Published var mainPane: MainPane {
        didSet {
            UserDefaults.standard.set(mainPane.rawValue, forKey: Self.mainPaneKey)
            // The film view goes away; stop the clock so the playhead stays exact and the GPU is free.
            if oldValue == .films, mainPane != .films, playing { finishPlay() }
        }
    }
    @Published var codec: Codec = .hevc
    /// Codec condition of a latent_up with FiLM. Automatic follows the open film.
    @Published private(set) var codecChoice: CodecChoice = .auto
    /// The slider values of the FiLM controls; a control that is not in the dictionary is 0. Only those the selected package was trained with are fed.
    @Published private(set) var controls: [FilmControl: Float] = [:]
    /// The codec of the open film, from its picture stream. Nil without a film.
    @Published private(set) var filmCodec: SourceCodec?
    /// The codec the loaded package was exported for. Nil for a package without FiLM.
    @Published private(set) var activeCodec: SourceCodec?
    @Published var frameCount = 0
    /// First and last picture of the film's range, or of the whole film without one.
    @Published private(set) var inPoint = 0
    @Published private(set) var outPoint = 0
    /// The film has a range: the timeline shows only that part.
    @Published private(set) var hasRange = false
    @Published var playing = false {
        // Playback of an applied film writes its archive also while „Cache füllen“ is off.
        didSet { if playing != oldValue { syncFillGate() } }
    }
    @Published var busy = false
    /// Export per film: running with its fraction, done with the file name, or failed.
    @Published private(set) var exports: [String: ExportState] = [:]
    /// Some export is running.
    var exporting: Bool { exports.values.contains { $0.isRunning } }
    /// Share of each film's range (or whole film) in the archive, 0…1. Published in whole percents.
    @Published private(set) var progress: [String: Double] = [:]
    /// The film the background queue works on. Set by the queue.
    @Published var queueFilmID: String?
    /// A frame of this film and model is on screen.
    @Published private(set) var hasPicture = false
    @Published var pixelWidth = 0
    @Published var pixelHeight = 0
    /// Shown in the status line only; no view observes it.
    var milliseconds: Double?
    @Published var modelLabel = ""
    /// The line AppleScript reads as the window subtitle. No view observes it.
    var status = "Film öffnen"
    @Published var failure: String?
    @Published var library: [LibraryModel] = []
    @Published var selection: URL?
    /// The reference of the film on screen: a frozen copy of the settings (model and codec) that a click into a still shows
    /// instead of the original. Set with Als Referenz, independent of the main view afterwards.
    @Published private(set) var reference: InferenceSettings?
    var comparison: URL? { reference?.model }
    /// What the mouse button or a script asks for. The upscale when nothing is pressed.
    @Published private(set) var wantedSource = ScreenSource.upscale
    /// What the picture shows right now. A comparison frame that is still computing leaves the upscale.
    @Published private(set) var screenSource = ScreenSource.upscale
    /// Frame the comparison model is computing, nil when it is idle.
    @Published private(set) var comparisonComputing: Int?
    /// The comparison model package is loading.
    @Published private(set) var comparisonLoading = false
    @Published private(set) var comparisonError: String?
    @Published var confirmDelete = false
    @Published var deleteName = ""
    @Published var confirmRemove = false
    @Published var removeName = ""
    @Published private(set) var films: [OpenFilm] = []
    @Published var filmSelection: String?
    @Published var loadingModel = false
    /// Which frames the archive holds, always current. Scheduling reads this one.
    private var known = Coverage(count: 0) {
        didSet { scheduleCoverage() }
    }
    private var coverageFlush: Task<Void, Never>?
    /// Preprocessing of the open film, as chosen in the pipeline panel.
    @Published private(set) var preprocess = PreprocessConfig.none
    /// The time-structure measurement: 0…1 while it runs, nil otherwise.
    @Published private(set) var decimateProgress: Double?
    /// What the planner found, or why the measurement stopped. Empty when there is nothing to say.
    @Published private(set) var decimateNote = ""
    /// The time plan of the open film, also when it is switched off. Nil without a measurement.
    @Published private(set) var timePlan: TimePlan?
    /// Light and color after the upscaler, per film. The screen shows it at once; an export renders it in.
    @Published var grade = ColorGrade.neutral {
        didSet {
            guard grade != oldValue else { return }
            stage?.screenIfCreated()?.setGrade(grade)
            saveGradeSoon()
        }
    }
    /// The auto button is analyzing the frame on screen.
    @Published private(set) var estimatingGrade = false
    /// Why the background fill waits for the cache: limit reached or folder not reachable. Nil otherwise.
    @Published private(set) var cacheNote: String?
    /// „Cache füllen“, one switch for all films, stored. On: the applied film on screen is computed into its archive,
    /// then the queue goes down the list. Off: nothing in the background; only playback of an applied film writes.
    /// Drafts never reach the archive.
    /// Backing store for the global fill switch. A Toggle bound to a `@Published` property
    /// writes the current value back while the view updates; that would send `objectWillChange`
    /// even when nothing changed and lock the main thread in a SwiftUI render loop.
    @Published private var fillCacheStored = UserDefaults.standard.bool(forKey: Session.fillCacheKey)
    var fillCache: Bool {
        get { fillCacheStored }
        set {
            guard newValue != fillCacheStored else { return }
            fillCacheStored = newValue
            UserDefaults.standard.set(newValue, forKey: Self.fillCacheKey)
            fillCacheChanged()
        }
    }
    private static let fillCacheKey = "fillCache"
    /// Films the queue left out until its next reset, with the reason. Set by the queue.
    @Published var queueSkips: [String: String] = [:]
    /// What the engine may write to the archive. Follows `archiveWrites`; see `syncFillGate`.
    private let fillGate = FillGate()
    private var mountObservers: [NSObjectProtocol] = []
    /// The last pictures computed without an archive, for every film and setting.
    private let ram = RamPictures()

    private let engine = Engine()
    /// Writes exports from the archives, beside the engines.
    private let exporter = Exporter()
    /// Fills the other films while this one needs no model work.
    private(set) lazy var queue = FilmQueue(session: self)
    private var modelURL: URL?
    /// Length of the loaded package's condition input, 0 without one.
    private var conditionSize = 0
    private var deleteTarget: URL?
    private var libraryWatch: ChangeWatch?
    /// The open film after preprocessing: `count` and `fps` as shown, `sourceCount` and `sourceFps` of the file.
    @Published private(set) var facts: FilmFacts?
    /// Which source frames the open film keeps. Nil when it keeps all of them.
    private var frameMap: FrameMap?
    /// Pictures per frame of the film: 2 while a model that splits a blend into both fields is
    /// loaded. Then the film runs at twice the rate and index `i` shows field `i % 2` of frame `i / 2`.
    private var fields = 1
    private var decimateToken = 0
    private var decimateCancel: OSAllocatedUnfairLock<Bool>?
    private var gradeSave: Task<Void, Never>?
    /// The app is quitting; nothing new goes to the engines.
    private var quitting = false
    /// The cache folder is being moved or switched; no archive opens until it is done.
    private var cacheSuspended = false
    private var cacheObserver: NSObjectProtocol?
    private var exportObserver: NSObjectProtocol?
    private var store: FrameStore?
    /// `store` was looked up (it may be nil: no archive yet) for the settings with `openedTag`.
    private var archiveOpen = false
    private var openedTag: String?
    /// The open film's originals for the screen. Nil without a film.
    private var originals: Originals?
    /// The comparison model's pictures for the open film and codec. Its archive is read when there is one, never written.
    private var comparisonPictures: Pictures?
    private var comparisonOpened = false
    /// Runs the comparison model, one frame on request. Created on the first missing frame.
    private var comparisonEngine: Engine?
    private var comparisonPackage: URL?
    /// Counts comparison resets. A result from before the last reset is dropped.
    private var comparisonEpoch = 0
    private var playGeneration = 0
    private var epoch = 0
    private var scrubbing = false
    /// Frames handed to the engine for fill, oldest first. The running one and one queued behind it,
    /// so the model never waits for the main actor to hand it the next frame.
    private var fillInFlight: [Int] = []
    private static let fillDepth = 2
    private var filling: Int? { fillInFlight.first }
    /// Holes that failed once. One bad frame is skipped. Two failures in a row stop
    /// the walk until the next seek or until the switch is turned on again.
    private var fillSkipped: Set<Int> = []
    private var fillStrikes = 0
    private var fillHalted = false
    private var fillError: String?
    private var fillReportedDone = false
    private var fillAnnounced = false
    private var scalePace = ScalePace()
    private var scaleOrigin: ContinuousClock.Instant?
    private var scaleWatch: Task<Void, Never>?
    private var playFetching = false
    private var scrubTask: Task<Void, Never>?
    private var keys: Any?
    private var recentDrop: (url: URL, at: Date)?
    private var sliderHoldingHundred = false
    private var filmList = FilmList.empty
    /// Digest of the film on screen. Nil when the viewer has no film.
    private var shownFilmID: String?
    /// The picture view. Its screen shows every frame.
    private weak var stage: PictureStage?
    private var removeTarget: String?
    private var loadingFilmID: String?
    private static let mainPaneKey = "mainPane"
    /// Counts model loads. A load that finishes after a newer one started is dropped.
    private var modelLoad = 0

    init() {
        if let raw = UserDefaults.standard.string(forKey: Self.mainPaneKey), let pane = MainPane(rawValue: raw) {
            mainPane = pane
        } else {
            mainPane = .films
        }
        Session.current = self
        cacheObserver = NotificationCenter.default.addObserver(forName: CacheSettings.changed, object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.cacheSettingsChanged() }
        }
        CacheUsage.shared.refresh()
        if !CacheSettings.isAvailable {
            cacheNote = "Cache-Ordner nicht erreichbar"
            Log.fill.error("Cache-Ordner nicht erreichbar: \(CacheSettings.root.path, privacy: .public)")
        }
        reloadFilms()
        for film in films {
            if let done = film.progress { progress[film.id] = done }
        }
        startFilmListWatch()
        exportObserver = NotificationCenter.default.addObserver(forName: ExportSettings.changed, object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.exportSettingsChanged() }
        }
        DispatchQueue.global(qos: .utility).async {
            FrameStore.pruneCaches { id in
                FilmLibrary.load().films.contains { $0.id == id }
            }
        }
        startLibraryWatch()
        // A drive with films or their export folder came back or went: skipped films get another chance.
        let workspace = NSWorkspace.shared.notificationCenter
        for name in [NSWorkspace.didMountNotification, NSWorkspace.didUnmountNotification] {
            mountObservers.append(workspace.addObserver(forName: name, object: nil, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated {
                    guard let self else { return }
                    self.reloadFilms()
                    self.queue.reset()
                }
            })
        }
        if !AppDelegate.pendingFilms.isEmpty {
            let pending = AppDelegate.pendingFilms
            AppDelegate.pendingFilms = []
            _ = openFilms(pending)
        } else if let film = filmList.films.first(where: { $0.id == filmList.current }) {
            filmSelection = film.id
            if FileManager.default.fileExists(atPath: film.path) {
                loadFilm(URL(fileURLWithPath: film.path), id: film.id)
            }
        }
    }

    static weak var current: Session?

    /// Bild number currently being filled. Zero when the background walker is idle.
    var fillingBild: Int {
        guard let filling else { return 0 }
        return filling + 1
    }

    var cachedCount: Int { known.filled }

    private enum UITick { case playhead, export, timeScan }
    private var lastUITick: [UITick: TimeInterval] = [:]
    private var lastTimeScanPercent = -1

    /// Caps SwiftUI invalidations of this large object at about 10 Hz.
    private func allowUITick(_ key: UITick, every seconds: TimeInterval = 0.1, force: Bool = false) -> Bool {
        let now = ProcessInfo.processInfo.systemUptime
        if !force, let last = lastUITick[key], now - last < seconds { return false }
        lastUITick[key] = now
        return true
    }

    private func scheduleCoverage() {
        guard coverageFlush == nil else { return }
        coverageFlush = Task { @MainActor [weak self] in
            try? await Task.sleep(for: .milliseconds(500))
            guard let self, !Task.isCancelled else { return }
            self.coverageFlush = nil
            self.publishCoverage()
        }
    }

    /// The cache bar shows the range only.
    private func publishCoverage() {
        let shown = hasRange ? known.slice(from: inPoint, until: outPoint + 1) : known
        if coverage != shown { coverage = shown }
    }

    /// A new film, model or archive, or fill is done: show the cache as it is right now.
    private func flushCoverage() {
        coverageFlush?.cancel()
        coverageFlush = nil
        publishCoverage()
    }

    /// The open film's frame rate. Zero when no film is open. The gauge calls this realtime.
    var realtimeRate: Double { facts?.fps ?? 0 }

    /// Frames the running job still has to scale. Zero when fill and export are idle.
    var scaleRemaining: Int {
        guard scaleRate > 0 else { return 0 }
        guard archiveWrites, !fillHalted else { return 0 }
        return max(0, known.missing(from: inPoint, until: outPoint + 1) - fillSkipped.count)
    }

    /// When pictures were shown or computed, for the rates AppleScript reads. Measurement only.
    private var shownLog: [(time: TimeInterval, frame: Int)] = []
    private var scaledLog: [(time: TimeInterval, count: Int)] = []
    private static let rateWindow: TimeInterval = 10

    private func noteShown(_ frame: Int) {
        guard shownLog.last?.frame != frame else { return }
        shownLog.append((ProcessInfo.processInfo.systemUptime, frame))
        if shownLog.count > 4000 { shownLog.removeFirst(1000) }
    }

    /// Pictures the model delivered per second over the last ten seconds.
    var scaledPerSecond: Double {
        let now = ProcessInfo.processInfo.systemUptime
        let recent = scaledLog.filter { now - $0.time <= Self.rateWindow }
        return Double(recent.reduce(0) { $0 + $1.count }) / Self.rateWindow
    }

    /// How fast the picture moves on, in pictures per second over the last ten seconds (negative after a seek back),
    /// and the gaps between the clock's reports of a new picture.
    var shownMeasure: (rate: Double, gaps: String) {
        let now = ProcessInfo.processInfo.systemUptime
        let recent = shownLog.filter { now - $0.time <= Self.rateWindow }
        guard recent.count >= 2, let first = recent.first, let last = recent.last, last.time > first.time else {
            return (0, "keine")
        }
        let gaps = zip(recent.dropFirst(), recent).map { ($0.time - $1.time) * 1000 }.sorted()
        let rate = Double(last.frame - first.frame) / (last.time - first.time)
        let text = String(
            format: "n %d · min %.0f · Median %.0f · p95 %.0f · max %.0f ms",
            gaps.count, gaps[0], gaps[gaps.count / 2], gaps[min(gaps.count - 1, gaps.count * 95 / 100)], gaps[gaps.count - 1]
        )
        return (rate, text)
    }

    /// Speed of the playback clock, 1 at the film's rate. 0 when it waits or nothing plays.
    var clockRate: Double { stage?.screenIfCreated()?.clockRate ?? 0 }

    /// Count frames the model just produced. Cache hits are not scaling.
    func noteScaled(_ count: Int) {
        guard count > 0 else { return }
        scaledLog.append((ProcessInfo.processInfo.systemUptime, count))
        if scaledLog.count > 4000 { scaledLog.removeFirst(1000) }
        let now = ContinuousClock.now
        if scaleOrigin == nil { scaleOrigin = now }
        scalePace.add(count, at: Self.seconds(now - scaleOrigin!))
        // The gauge moves on the watch's beat, not on every frame. Only the first rate goes out at once.
        if scaleRate == 0, scalePace.shown != 0 { scaleRate = scalePace.shown }
        guard scaleWatch == nil else { return }
        // A beat of 0.7 s with a 0.2 s needle animation leaves the main thread idle in between;
        // the old 0.4 s beat with 0.45 s animations kept SwiftUI animating without pause.
        scaleWatch = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(700))
                guard let self else { return }
                self.publishScale(.now)
                if self.scalePace.isIdle { break }
            }
            self?.scaleWatch = nil
        }
    }

    private func publishScale(_ now: ContinuousClock.Instant) {
        guard let origin = scaleOrigin else { return }
        scalePace.revise(at: Self.seconds(now - origin))
        if scaleRate != scalePace.shown { scaleRate = scalePace.shown }
    }

    private func resetScale() {
        scalePace.reset()
        scaleOrigin = nil
        scaleWatch?.cancel()
        scaleWatch = nil
        if scaleRate != 0 { scaleRate = 0 }
    }

    var backgroundFillError: String { fillError ?? cacheNote ?? "" }

    var scriptModelName: String {
        guard let selection, let model = library.first(where: { $0.url == selection }) else { return "" }
        return model.title
    }

    /// ID of the film on screen. Empty when none is shown.
    var scriptCurrentFilmID: String { shownFilmID ?? "" }

    /// Name of the film on screen without its extension, for the window title. Nil when none is shown.
    var filmTitle: String? {
        guard let shownFilmID, let film = films.first(where: { $0.id == shownFilmID }) else { return nil }
        return URL(fileURLWithPath: film.path).deletingPathExtension().lastPathComponent
    }

    func scriptFilmRecords() -> [OpenFilm] { films }

    var scriptModelNames: [String] { library.map(\.title) }

    /// Match the model name, for example "flexibel · Schritt 21250", the technical line, or a package name.
    /// Returns a message when nothing unique matches.
    func chooseModel(named query: String) -> String? {
        guard let id = shownFilmID else { return "Kein Film offen." }
        if query.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            chooseUpscaler(path: "", filmID: id)
            return nil
        }
        switch matchModel(query) {
        case .failure(let problem):
            return problem.message
        case .success(let model):
            chooseUpscaler(path: WhoodeoDB.relativeModelPath(of: model.url), filmID: id)
            return nil
        }
    }

    /// Sidebar line of the comparison model, empty when there is none.
    var scriptComparisonName: String {
        guard let comparison else { return "" }
        return library.first { $0.url == comparison }?.title ?? ""
    }

    /// What the reference is, for the note next to the picture, for example "flexibel · Schritt 6500 · MPEG-4".
    var comparisonLabel: String {
        guard let reference, let model = library.first(where: { $0.url == reference.model }) else { return "" }
        return reference.label(title: model.title)
    }

    /// Like `chooseModel`. An empty name clears the comparison.
    func chooseComparison(named query: String) -> String? {
        guard let id = shownFilmID else { return "Kein Film offen." }
        if query.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            setReference(nil, filmID: id)
            return nil
        }
        switch matchModel(query) {
        case .failure(let problem):
            return problem.message
        case .success(let model):
            setReference(settings(of: model), filmID: id)
            return nil
        }
    }

    private struct ModelMismatch: Error {
        let message: String
    }

    private func matchModel(_ query: String) -> Result<LibraryModel, ModelMismatch> {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return .failure(ModelMismatch(message: "Der Modellname ist leer.")) }
        func exact(_ model: LibraryModel) -> Bool {
            model.title.caseInsensitiveCompare(trimmed) == .orderedSame
                || model.detail.caseInsensitiveCompare(trimmed) == .orderedSame
                || model.url.lastPathComponent.caseInsensitiveCompare(trimmed) == .orderedSame
        }
        var hits = library.filter(exact)
        if hits.isEmpty {
            hits = library.filter {
                $0.title.localizedCaseInsensitiveContains(trimmed)
                    || $0.detail.localizedCaseInsensitiveContains(trimmed)
                    || $0.url.lastPathComponent.localizedCaseInsensitiveContains(trimmed)
            }
        }
        guard hits.count == 1, let model = hits.first else {
            let names = (hits.isEmpty ? library : hits).map(\.title).joined(separator: ", ")
            if hits.isEmpty { return .failure(ModelMismatch(message: "Kein Modell „\(trimmed)“. Vorhanden: \(names)")) }
            return .failure(ModelMismatch(message: "Mehrere Modelle passen auf „\(trimmed)“: \(names)"))
        }
        return .success(model)
    }

    /// Add a film and show it. The same path keeps its id. Nil means it was not added; `failure` says why.
    @discardableResult
    func addFilm(at path: String) -> String? {
        let expanded = (path as NSString).expandingTildeInPath
        let url = URL(fileURLWithPath: expanded)
        let id: String
        do {
            id = try FilmLibrary.mutate { list in
                try FilmLibrary.insert(url, into: &list)
            }
        } catch {
            let text = error.localizedDescription
            failure = text
            status = text
            return nil
        }
        reloadFilms()
        if let problem = showFilm(id: id) {
            failure = problem
            status = problem
            return nil
        }
        return id
    }

    /// Show a film that is already in the list. Does not add or remove.
    func showFilm(id: String) -> String? {
        let trimmed = id.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "Die Film-ID ist leer." }
        var known = false
        do {
            try FilmLibrary.mutate { list in
                guard list.films.contains(where: { $0.id == trimmed }) else { return }
                known = true
                list.current = trimmed
            }
        } catch {
            let text = error.localizedDescription
            failure = text
            status = text
            return text
        }
        guard known else { return "Kein Film mit dieser ID." }
        reloadFilms()
        filmSelection = trimmed
        guard let film = films.first(where: { $0.id == trimmed }) else { return "Kein Film mit dieser ID." }
        if shownFilmID == trimmed, facts != nil || busy { return nil }
        loadFilm(URL(fileURLWithPath: film.path), id: trimmed)
        return nil
    }

    /// Forget the archives in these engines and return once each has finished the work that held one.
    /// The comparison engine counts too: its archive is flushed on its own queue after the film is dropped.
    private func settle(_ engines: [Engine]) {
        for engine in engines {
            let gate = DispatchSemaphore(value: 0)
            engine.settle { gate.signal() }
            gate.wait()
        }
    }

    /// Drop one film and delete its cache. The movie file stays. A message means it is still in the list.
    func removeFilm(id: String) -> String? {
        let trimmed = id.trimmingCharacters(in: .whitespacesAndNewlines)
        guard FilmLibrary.load().films.contains(where: { $0.id == trimmed }) else {
            return "Kein Film mit dieser ID."
        }
        if exports[trimmed]?.isRunning == true { return "Der Film wird gerade exportiert." }
        if shownFilmID == trimmed {
            let engines = [engine] + (comparisonEngine.map { [$0] } ?? [])
            closeShownFilm()
            settle(engines)
        }
        if queue.activeFilmID == trimmed {
            queue.stop()
            settle([queue.engine])
        }
        progress[trimmed] = nil
        exports[trimmed] = nil
        do {
            try FrameStore.removeCache(id: trimmed)
            try FilmLibrary.mutate { list in
                list.films.removeAll { $0.id == trimmed }
                if list.current == trimmed { list.current = "" }
            }
        } catch {
            reloadFilms()
            let text = error.localizedDescription
            failure = text
            status = text
            return text
        }
        reloadFilms()
        if filmSelection == trimmed { filmSelection = nil }
        return nil
    }

    func askRemoveFilm(_ id: String? = nil) {
        guard let id = id ?? filmSelection else { return }
        guard let film = films.first(where: { $0.id == id }) else { return }
        if exports[id]?.isRunning == true {
            failure = "Der Film wird gerade exportiert."
            status = failure!
            return
        }
        removeTarget = id
        removeName = film.name
        confirmRemove = true
    }

    func removeSelectedFilm() {
        guard let id = removeTarget else { return }
        removeTarget = nil
        if let problem = removeFilm(id: id) {
            failure = problem
            status = problem
        }
    }

    func play() {
        guard !playing else { return }
        togglePlay()
    }

    func pause() {
        guard playing else { return }
        finishPlay()
    }

    /// `hevc`, `prores`, or `prores4444`. Returns a message when the name is unknown.
    func setCodec(named name: String) -> String? {
        guard let parsed = Codec(rawValue: name) else {
            return "Codec ist hevc, prores oder prores4444."
        }
        codec = parsed
        return nil
    }

    /// `bild` is the number shown in the window, starting at 1.
    func setInBild(_ bild: Int) {
        guard frameCount > 0 else { return }
        let first = min(max(bild, 1), frameCount) - 1
        setRange(first, max(first, outPoint))
    }

    /// `bild` is the number shown in the window, starting at 1.
    func setOutBild(_ bild: Int) {
        guard frameCount > 0 else { return }
        let last = min(max(bild, 1), frameCount) - 1
        setRange(min(inPoint, last), last)
    }

    /// For scripts: "erstes-letztes" with numbers from 1, empty for the whole film.
    var scriptRange: String { hasRange ? "\(inPoint + 1)-\(outPoint + 1)" : "" }

    func setRange(text: String) -> String? {
        let trimmed = text.trimmingCharacters(in: .whitespaces)
        if trimmed.isEmpty {
            clearRange()
            return nil
        }
        let parts = trimmed.split(separator: "-").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
        guard parts.count == 2, parts[0] >= 1, parts[0] <= parts[1] else { return "Bereich ist „erstes-letztes“, zum Beispiel „100-250“." }
        guard frameCount > 0 else { return "Film fehlt." }
        setRange(min(parts[0], frameCount) - 1, min(parts[1], frameCount) - 1)
        return nil
    }

    /// Make `first...last` the film's range and store it with the film. The timeline, fill and export follow.
    func setRange(_ first: Int, _ last: Int) {
        guard let facts, let id = shownFilmID, frameCount > 0, facts.starts.count > frameCount else { return }
        let low = min(max(first, 0), frameCount - 1)
        let high = min(max(last, low), frameCount - 1)
        let range: FilmRange? = low == 0 && high == frameCount - 1
            ? nil
            : FilmRange(start: Self.clockSeconds(low, facts.starts), end: Self.clockSeconds(high + 1, facts.starts))
        storeRange(range, id: id)
    }

    func clearRange() {
        guard let id = shownFilmID, facts != nil else { return }
        storeRange(nil, id: id)
    }

    private func storeRange(_ range: FilmRange?, id: String) {
        do {
            try FilmLibrary.mutate { FilmLibrary.remember(id, range: range, in: &$0) }
        } catch {
            Log.fill.error("Filmliste nicht geschrieben: \(error.localizedDescription, privacy: .public)")
        }
        reloadFilms()
        if exports[id]?.isRunning != true { exports[id] = nil }
        applyRange()
        flushCoverage()
        resetFillHolds()
        noteProgress()
        // The playhead stays inside the range; the screen shows where it ended up.
        if playing { stopPlay() }
        showCurrent()
        queue.pump()
    }

    /// Picture numbers of the stored range on the film as it is open now.
    private func applyRange() {
        let stored = films.first { $0.id == shownFilmID }?.range
        guard let facts, frameCount > 0 else {
            inPoint = 0
            outPoint = 0
            hasRange = stored != nil
            return
        }
        // Without the clock the seconds range cannot be mapped yet. Keep it, do not look like the whole film.
        guard stored == nil || facts.starts.count > frameCount else {
            hasRange = true
            return
        }
        let range = stored
        let span = Self.span(range, starts: facts.starts, count: frameCount)
        inPoint = span.lowerBound
        outPoint = span.upperBound
        hasRange = span.count < frameCount
        index = min(max(index, inPoint), outPoint)
    }

    nonisolated static func clockSeconds(_ picture: Int, _ starts: [CMTime]) -> Double {
        guard !starts.isEmpty else { return 0 }
        return starts[min(max(picture, 0), starts.count - 1)].seconds
    }

    /// The pictures a range covers: the one its start falls in to the one its end falls in.
    nonisolated static func span(_ range: FilmRange?, starts: [CMTime], count: Int) -> ClosedRange<Int> {
        guard count > 0 else { return 0...0 }
        guard let range, starts.count > count else { return 0...(count - 1) }
        let epsilon = 1e-4
        let first = picture(at: range.start + epsilon, starts: starts, count: count)
        let last = picture(at: range.end - epsilon, starts: starts, count: count)
        return first...max(first, last)
    }

    /// The picture whose time span holds `seconds`, clamped to the film.
    nonisolated private static func picture(at seconds: Double, starts: [CMTime], count: Int) -> Int {
        var low = 0
        var high = count - 1
        while low < high {
            let middle = (low + high + 1) / 2
            if starts[middle].seconds <= seconds { low = middle } else { high = middle - 1 }
        }
        return low
    }

    /// Start an export of the range. Returns a message when it cannot start.
    /// The write continues on the export queue. A file already at `path` is replaced.
    func exportFilm(to path: String) -> String? {
        guard facts != nil, frameCount > 0 else { return "Film fehlt." }
        let expanded = (path as NSString).expandingTildeInPath
        let url = URL(fileURLWithPath: expanded).standardizedFileURL
        var directory: ObjCBool = false
        let folder = url.deletingLastPathComponent().path
        guard FileManager.default.fileExists(atPath: folder, isDirectory: &directory), directory.boolValue else {
            return "Der Ordner fehlt."
        }
        return startExport(url)
    }

    /// `bild` is the number shown in the window, starting at 1.
    func seekToBild(_ bild: Int) {
        guard frameCount > 0 else { return }
        scrubTask?.cancel()
        scrubbing = false
        stopPlay()
        go(bild - 1)
    }

    var canExport: Bool {
        guard facts != nil, frameCount > 0, let shownFilmID else { return false }
        return exports[shownFilmID]?.isRunning != true
    }

    var displayZoom: DisplayZoom {
        if zoomToFit { return .fit }
        let percent = Int((magnification * 100).rounded())
        if percent == 100 { return .full }
        if percent == 200 { return .double }
        return .percent(percent)
    }

    func chooseZoom(_ zoom: DisplayZoom) {
        sliderHoldingHundred = false
        switch zoom {
        case .fit:
            zoomToFit = true
        case .full:
            zoomToFit = false
            magnification = 1
        case .double:
            zoomToFit = false
            magnification = 2
        case .percent:
            return
        }
        zoomPlacement += 1
    }

    /// Slider position is logarithmic. Near 100% the thumb stays there until it is pulled clear.
    func setSliderZoom(_ position: Double) {
        let proposed = ZoomScale.magnification(for: position)
        let distance = abs(log2(proposed))
        let next: CGFloat
        if distance < 0.55 || (sliderHoldingHundred && distance < 1.05) {
            next = 1
            sliderHoldingHundred = true
        } else {
            next = proposed
            sliderHoldingHundred = false
        }
        if !zoomToFit, abs(magnification - next) < 0.0001 { return }
        zoomToFit = false
        magnification = next
    }

    func noteZoom(fits: Bool, magnification: CGFloat) {
        if zoomToFit == fits, abs(self.magnification - magnification) < 0.0001 { return }
        sliderHoldingHundred = false
        zoomToFit = fits
        self.magnification = magnification
    }

    var placeholder: String {
        if failure != nil { return failure! }
        if facts == nil { return "Öffne einen Film oder leg ihn hier ab." }
        if busy { return "rechnet…" }
        return ""
    }

    /// The picture view appears with the first frame, so the still goes up once it is here.
    func attachStage(_ stage: PictureStage) {
        guard self.stage !== stage else { return }
        self.stage = stage
        stage.screen().setGrade(grade)
        if !playing { showStill() }
    }

    func installKeys() {
        startLibraryWatch()
        if keys != nil { return }
        keys = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
            guard let self else { return event }
            if event.modifierFlags.contains(.command) { return event }
            // The playground has its own sliders; arrows and space stay there.
            if event.window?.identifier?.rawValue.contains(PlaygroundView.windowID) == true { return event }
            if Self.playbackKeysShouldYield(event) { return event }
            switch event.keyCode {
            case 49:
                self.togglePlay()
                return nil
            case 123:
                self.step(-1)
                return nil
            case 124:
                self.step(1)
                return nil
            default:
                break
            }
            switch event.charactersIgnoringModifiers {
            case "i":
                self.markIn()
                return nil
            case "o":
                self.markOut()
                return nil
            default:
                return event
            }
        }
    }

    /// Space, arrows, I and O stay with text fields and open sheets.
    private static func playbackKeysShouldYield(_ event: NSEvent) -> Bool {
        if let window = event.window, window.isSheet || window.attachedSheet != nil {
            return true
        }
        if let key = NSApp.keyWindow, key.isSheet || key.attachedSheet != nil {
            return true
        }
        let responder = event.window?.firstResponder ?? NSApp.keyWindow?.firstResponder
        return responder is NSTextView || responder is NSTextField
    }

    /// Stored or applied upscaler path of `filmID`. Empty means no upscaler.
    func upscalerPath(for filmID: String) -> String {
        if filmID == shownFilmID, let selection {
            return WhoodeoDB.relativeModelPath(of: selection)
        }
        return films.first(where: { $0.id == filmID })?.upscaler ?? ""
    }

    func unresolvedUpscalerPath(for filmID: String) -> String? {
        unresolvedModel(films.first(where: { $0.id == filmID })?.upscaler)
    }

    private func unresolvedModel(_ stored: String?) -> String? {
        guard let stored, !stored.isEmpty, model(matching: stored) == nil else { return nil }
        return stored
    }

    /// What the picture shows when nothing is held down: the upscale, or the original without a model.
    var primarySource: ScreenSource { modelURL == nil ? .original : .upscale }

    /// Picker and scripts: write `path` only to `filmID`. Empty path means no upscaler.
    func chooseUpscaler(path: String, filmID: String) {
        guard !filmID.isEmpty else { return }
        let stored = films.first(where: { $0.id == filmID })?.upscaler ?? ""
        if path == stored { return }
        if path.isEmpty {
            // A menu picker writes the first tag when the current value is not in the list,
            // or when the row is torn down after a film switch. That is not a user choice.
            if shownFilmID != filmID { return }
            if !stored.isEmpty, library.isEmpty || model(matching: stored) == nil { return }
        } else if model(matching: path) == nil {
            return
        }
        persistUpscaler(path, id: filmID)
        if shownFilmID == filmID { applyUpscaler(path) }
    }

    /// Training sidebar and scripts: the model of the film on screen, never a global default.
    func chooseUpscaler(_ url: URL?) {
        guard let id = shownFilmID else { return }
        chooseUpscaler(path: url.map { WhoodeoDB.relativeModelPath(of: $0) } ?? "", filmID: id)
    }

    /// What the main view feeds the net now: the model and, for a FiLM package, the codec in force.
    var currentSettings: InferenceSettings? {
        selectedModel.map { settings(of: $0) }
    }

    /// `model` with the codec and the control values of the main view when it takes them.
    private func settings(of model: LibraryModel) -> InferenceSettings {
        InferenceSettings(
            model: model.url, codec: model.conditionInput ? wantedCodec() : nil,
            controls: controls(of: model)
        )
    }

    /// Als Referenz: freeze the settings of the main view as the reference of the film on screen.
    func setReferenceToCurrent() {
        guard let id = shownFilmID, let current = currentSettings else { return }
        setReference(current, filmID: id)
    }

    /// Write the reference (nil: none) to `filmID`, and apply it when that film is on screen.
    func setReference(_ settings: InferenceSettings?, filmID: String) {
        guard !filmID.isEmpty else { return }
        if let settings, !library.contains(where: { $0.url == settings.model }) { return }
        persistReference(settings, id: filmID)
        if shownFilmID == filmID { applyReference(settings) }
    }

    private func model(matching path: String) -> LibraryModel? {
        modelsByPath[path] ?? modelsByPath[URL(fileURLWithPath: path).lastPathComponent]
    }

    private func indexModels(_ models: [LibraryModel]) {
        var map: [String: LibraryModel] = [:]
        map.reserveCapacity(models.count * 2)
        for model in models {
            let relative = WhoodeoDB.relativeModelPath(of: model.url)
            if map[relative] == nil { map[relative] = model }
            let name = model.url.lastPathComponent
            if map[name] == nil { map[name] = model }
        }
        modelsByPath = map
    }

    private func persistUpscaler(_ path: String, id: String) {
        do {
            try FilmLibrary.mutate { FilmLibrary.remember(id, upscaler: path, in: &$0) }
        } catch {
            Log.fill.error("Filmliste nicht geschrieben: \(error.localizedDescription, privacy: .public)")
        }
        reloadFilms()
    }

    private func persistReference(_ settings: InferenceSettings?, id: String) {
        let path = settings.map { WhoodeoDB.relativeModelPath(of: $0.model) } ?? ""
        let codec = settings?.codec?.rawValue
        let values = settings.flatMap { InferenceSettings.stored($0.controls) }
        let entry = films.first(where: { $0.id == id })
        guard entry?.reference ?? "" != path || entry?.referenceCodec != codec || entry?.referenceControls != values else { return }
        do {
            try FilmLibrary.mutate { FilmLibrary.remember(id, reference: path, codec: codec, controls: values, in: &$0) }
        } catch {
            Log.fill.error("Filmliste nicht geschrieben: \(error.localizedDescription, privacy: .public)")
        }
        reloadFilms()
    }

    /// Load or drop the package for `path` without writing the film list. Empty path means no upscaler.
    private func applyUpscaler(_ path: String) {
        if path.isEmpty {
            selection = nil
            if modelURL != nil || loadingModel {
                clearModel()
            } else if facts != nil {
                modelLabel = "Kein Upscaler"
                wantedSource = .original
                showCurrent()
            } else {
                modelLabel = ""
            }
            return
        }
        guard let model = model(matching: path) else { return }
        selection = model.url
        guard let (url, codec) = resolvedPackage() else { return }
        if url == modelURL { return }
        wantedSource = .upscale
        loadModel(url, codec: codec)
    }

    /// Apply the film's stored model. Missing or unknown packages stay stored; nothing is written.
    private func adoptFilmUpscaler(from entry: OpenFilm?) {
        let stored = entry?.upscaler ?? ""
        if stored.isEmpty || model(matching: stored) != nil {
            applyUpscaler(stored)
        } else {
            applyUpscaler("")
        }
    }

    /// Apply the film's stored reference. Missing or unknown packages stay stored; nothing is written.
    /// A reference without a stored codec follows the film.
    private func adoptFilmReference(from entry: OpenFilm?) {
        guard let stored = entry?.reference, !stored.isEmpty, let model = model(matching: stored) else {
            applyReference(nil)
            return
        }
        let codec = entry?.referenceCodec.flatMap(SourceCodec.init(rawValue:)) ?? filmCodec
        applyReference(InferenceSettings(
            model: model.url, codec: model.conditionInput ? codec : nil,
            controls: Dictionary(uniqueKeysWithValues: model.controls.map { ($0, entry?.referenceControls?[$0.rawValue] ?? 0) })
        ))
    }

    /// Set the reference of the film on screen without writing the film list.
    private func applyReference(_ next: InferenceSettings?) {
        guard next != reference else { return }
        if wantedSource == .comparison { showSource(primarySource) }
        reference = next
        dropComparison()
        Log.model.info("Referenz \(next?.model.lastPathComponent ?? "-", privacy: .public) · \(next?.codec?.rawValue ?? "-", privacy: .public) · \(next?.cacheTag ?? "-", privacy: .public)")
    }

    /// The sidebar line that is selected.
    var selectedModel: LibraryModel? {
        guard let selection else { return nil }
        return library.first { $0.url == selection }
    }

    var selectedComparison: LibraryModel? {
        guard let comparison else { return nil }
        return library.first { $0.url == comparison }
    }

    /// The same model is main and reference with the same inputs: the upscale is the comparison.
    var referenceIsCurrent: Bool { reference != nil && reference == currentSettings }

    func isActiveModel(_ url: URL) -> Bool {
        guard let selection else { return false }
        return Self.samePackage(selection, url)
    }

    func isReferenceModel(_ url: URL) -> Bool {
        guard let comparison else { return false }
        return Self.samePackage(comparison, url)
    }

    static func samePackage(_ a: URL, _ b: URL) -> Bool {
        if a == b { return true }
        if a.standardizedFileURL.resolvingSymlinksInPath() == b.standardizedFileURL.resolvingSymlinksInPath() {
            return true
        }
        return WhoodeoDB.relativeModelPath(of: a) == WhoodeoDB.relativeModelPath(of: b)
    }

    /// The codec menu works for a latent_up with FiLM.
    var codecSelectable: Bool { selectedModel?.hasCodecs == true }

    /// The codec automatic would pick now: that of the open film, nil without one or without a mapping.
    var automaticCodec: SourceCodec? { filmCodec }

    /// The slider of `control` is for a package trained with it.
    func controlSelectable(_ control: FilmControl) -> Bool { selectedModel?.controls.contains(control) == true }

    /// The slider values `model` is fed: those of the controls it was trained with.
    private func controls(of model: LibraryModel) -> [FilmControl: Float] {
        Dictionary(uniqueKeysWithValues: model.controls.map { ($0, controls[$0] ?? $0.sliderDefault) })
    }

    /// The control values fed to the selected package.
    private func wantedControls() -> [FilmControl: Float] {
        selectedModel.map { controls(of: $0) } ?? [:]
    }

    /// Slider of a control, on its grid (`FilmControl.step`). Changes the condition of the loaded package. The picture
    /// for the new value comes from memory when it was precomputed, else it is computed now, first in line.
    func changeControl(_ control: FilmControl, _ value: Float) {
        let next = control.snap(value)
        guard next != controls[control] ?? control.sliderDefault else { return }
        controls[control] = next
        Log.model.info("\(control.rawValue, privacy: .public) \(next, privacy: .public)")
        if let id = shownFilmID { persistControls(id: id) }
        guard conditionSize > 0, controlSelectable(control), facts != nil, modelURL != nil else { return }
        keyChanged()
        beginPreload(control)
        showCurrent()
    }

    /// What goes into the archive key changed (model setting, FiLM control, codec, time structure). What is in flight
    /// belongs to the old key; the archive for the new one is opened by `adoptStore` when a picture is shown.
    private func keyChanged() {
        epoch += 1
        if playing { stopPlay() }
        scrubTask?.cancel()
        scrubbing = false
        fillInFlight.removeAll()
        busy = false
        resetFillHolds()
        // A reference that is now the same as the main view needs no archive of its own.
        if comparisonOpened, referenceIsCurrent { dropComparison() }
        resetScale()
    }

    /// The FiLM inputs of a request, captured with it so a later slider change cannot put this frame under another key.
    private func requestCondition(_ controls: [FilmControl: Float]? = nil) -> RequestCondition? {
        guard conditionSize > 0 else { return nil }
        guard let codec = activeCodec ?? wantedCodec() else { return nil }
        return RequestCondition(codec: codec, controls: controls ?? wantedControls())
    }

    /// The condition size of the model on screen when a `-cond` model has no codec to be fed: it does not compute
    /// until the user picks one in the codec menu.
    var codecMissing: Bool { conditionSize > 0 && activeCodec == nil && wantedCodec() == nil }

    /// The pictures of a frame under the settings now, or under `controls` for another slider value: the open archive
    /// when it is the one for these settings, the memory always. Nothing here opens or creates an archive.
    private func pictures(controls: [FilmControl: Float]? = nil) -> Pictures? {
        guard let modelURL, let shownFilmID else { return nil }
        let tag = conditionTag(controls: controls)
        let key = ModelCacheKey.relativePath(filmID: shownFilmID, model: modelURL, condition: tag)
        let archive = controls == nil && archiveOpen && tag == openedTag ? store : nil
        return Pictures(key: key, archive: archive, ram: ram, gate: fillGate)
    }

    /// The film on screen is applied and may write its archive now: always while „Cache füllen“ is on,
    /// during playback while it is off. A draft never writes.
    private var archiveWrites: Bool {
        guard !shownIsDraft else { return false }
        return fillCache || playing
    }

    /// The film on screen has settings that were not applied (or none ever were). Also true without a film.
    var shownIsDraft: Bool {
        guard let id = shownFilmID, let film = films.first(where: { $0.id == id }) else { return true }
        return film.isDraft
    }

    /// The gate follows the film on screen and the switch. Every change of films.json comes through `reloadFilms`.
    private func syncFillGate() {
        fillGate.set(archiveWrites)
        syncFilmList()
    }

    private func fillCacheChanged() {
        Log.fill.info("Cache füllen \(self.fillCache ? "an" : "aus", privacy: .public)")
        syncFillGate()
        cacheSettingsChanged()
        if fillCache {
            resetFillHolds()
            adoptStore()
            if !playing { scheduleFill() }
        }
        refreshStatus()
        queue.reset()
    }

    // MARK: Apply and discard

    /// Why „Anwenden“ does not work right now. Nil when it does.
    var applyBlocker: String? {
        guard let id = shownFilmID, let film = films.first(where: { $0.id == id }) else { return "Kein Film offen." }
        guard film.isDraft else { return "Die Einstellungen sind schon angewendet." }
        if exports[id]?.isRunning == true { return "Der Film wird gerade exportiert." }
        if facts == nil || loadingFilmID != nil || loadingModel { return "Der Film lädt noch." }
        if decimateProgress != nil { return "Die Zeitstruktur wird noch gemessen." }
        if !(film.upscaler ?? "").isEmpty, modelURL == nil { return "Das Modell fehlt." }
        return nil
    }

    var canApply: Bool { applyBlocker == nil }

    /// There are applied settings to go back to, and the film on screen differs from them.
    var canDiscard: Bool {
        guard let id = shownFilmID, let film = films.first(where: { $0.id == id }) else { return false }
        return film.applied != nil && film.isDraft
    }

    /// „Anwenden“: the settings on screen become the film's applied settings. From now on its pictures go to the
    /// archive for them. Every other archive of the film goes; with the same archive (only the range changed) it stays.
    @discardableResult
    func applySettings() -> String? {
        if let problem = applyBlocker { return problem }
        guard let id = shownFilmID else { return "Kein Film offen." }
        let keep = modelURL.map { FrameStore.folderName(model: $0, condition: conditionTag()) }
        do {
            try FilmLibrary.mutate { FilmLibrary.apply(id, in: &$0) }
        } catch {
            Log.fill.error("Filmliste nicht geschrieben: \(error.localizedDescription, privacy: .public)")
            return error.localizedDescription
        }
        reloadFilms()
        Log.fill.info("Einstellungen angewendet")
        if exports[id]?.isRunning != true { exports[id] = nil }
        queueSkips[id] = nil
        forgetProgress(id)
        // The reference may read an archive that goes now.
        dropComparison()
        store?.flush()
        store = nil
        archiveOpen = false
        FrameStore.removeArchives(filmID: id, keeping: keep)
        CacheUsage.shared.refresh()
        resetFillHolds()
        if modelURL != nil { adoptStore() }
        showCurrent()
        queue.reset()
        return nil
    }

    /// „Verwerfen“: back to the applied settings. Their archive was never touched, so nothing is lost.
    @discardableResult
    func discardSettings() -> String? {
        guard canDiscard, let id = shownFilmID, let film = films.first(where: { $0.id == id }) else {
            return "Es gibt nichts zu verwerfen."
        }
        do {
            try FilmLibrary.mutate { FilmLibrary.discard(id, in: &$0) }
        } catch {
            Log.fill.error("Filmliste nicht geschrieben: \(error.localizedDescription, privacy: .public)")
            return error.localizedDescription
        }
        reloadFilms()
        Log.fill.info("Einstellungen verworfen")
        let frame = index
        releaseArchive()
        loadFilm(URL(fileURLWithPath: film.path), id: id, frame: frame)
        return nil
    }

    // MARK: Film list order

    /// Drag and drop in the list. The queue goes on with the topmost film that needs work.
    func moveFilms(from source: IndexSet, to destination: Int) {
        do {
            try FilmLibrary.mutate { FilmLibrary.move(source, to: destination, in: &$0) }
        } catch {
            Log.fill.error("Filmliste nicht geschrieben: \(error.localizedDescription, privacy: .public)")
        }
        reloadFilms()
        queue.pump()
    }

    /// Scripts: put the film at `position`, counted from 1.
    func moveFilm(id: String, to position: Int) -> String? {
        guard let from = films.firstIndex(where: { $0.id == id }) else { return "Kein Film mit dieser ID." }
        let target = min(max(position - 1, 0), films.count - 1)
        moveFilms(from: IndexSet(integer: from), to: target > from ? target + 1 : target)
        return nil
    }

    private func persistControls(id: String) {
        let values = InferenceSettings.stored(controls)
        guard films.first(where: { $0.id == id })?.controls != values else { return }
        do {
            try FilmLibrary.mutate { FilmLibrary.remember(id, controls: values, in: &$0) }
        } catch {
            Log.fill.error("Filmliste nicht geschrieben: \(error.localizedDescription, privacy: .public)")
        }
        reloadFilms()
    }

    /// The codec actually fed: automatic follows the film, or a fixed choice.
    /// Nil when automatic and the film's codec has no mapping.
    private func wantedCodec() -> SourceCodec? {
        codecChoice.resolve(film: filmCodec)
    }

    /// The selected package, and the codec to feed a `-cond` package. The codec is nil without FiLM.
    private func resolvedPackage() -> (url: URL, codec: SourceCodec?)? {
        guard let selection else { return nil }
        guard let model = selectedModel else { return (selection, nil) }
        guard model.conditionInput else { return (model.url, nil) }
        return (model.url, wantedCodec())
    }

    /// Suffix of the frame cache: the condition of a `-cond` package, then the preprocessing.
    /// Nil for a package without FiLM on an unprocessed film, so older caches keep their names.
    private func conditionTag(controls: [FilmControl: Float]? = nil) -> String? {
        let condition = conditionSize > 0
            ? InferenceSettings.cacheTag(codec: activeCodec ?? wantedCodec(), controls: controls ?? wantedControls())
            : nil
        return FrameStore.archiveTag(condition, frameMap, fields: fields)
    }

    /// Menu: automatic or a fixed codec. Swaps the package or the vector; the frame cache follows.
    func changeCodec(_ next: CodecChoice) {
        if next != codecChoice, let id = shownFilmID { persistCodec(next, id: id) }
        codecChoice = next
        Log.model.info("Codec-Wahl \(next.rawValue, privacy: .public)")
        if !syncCodecPackage() {
            showCurrent()
        }
    }

    private func persistCodec(_ choice: CodecChoice, id: String) {
        do {
            try FilmLibrary.mutate { FilmLibrary.remember(id, codec: choice, in: &$0) }
        } catch {
            Log.fill.error("Filmliste nicht geschrieben: \(error.localizedDescription, privacy: .public)")
        }
        reloadFilms()
    }

    /// `auto`, `h264`, `mpeg4` or `mpeg2`. Returns a message when the name is none of them.
    func setCodecChoice(named name: String) -> String? {
        guard let parsed = CodecChoice.parse(name) else {
            return "Codec ist auto, h264, mpeg4 oder mpeg2."
        }
        changeCodec(parsed)
        return nil
    }

    /// Load the package of the codec in force if it is not the one loaded, or switch the
    /// condition vector of a `-cond` package. True when a load started.
    @discardableResult
    private func syncCodecPackage() -> Bool {
        guard let (url, codec) = resolvedPackage() else { return false }
        if url == modelURL {
            if conditionSize > 0, codec != activeCodec {
                Log.model.info("Codec \(codec?.rawValue ?? "-", privacy: .public) am selben Paket")
                activeCodec = codec
                if let codec { engine.setCondition(codec, controls: wantedControls()) }
                keyChanged()
            }
            return false
        }
        Log.model.info("Codec \(codec?.rawValue ?? "-", privacy: .public): \(url.lastPathComponent, privacy: .public)")
        loadModel(url, codec: codec)
        return true
    }

    /// End of the line under the picture: the codec for a package with FiLM, empty otherwise.
    private var codecNote: String {
        activeCodec.map { " · \($0.title)" } ?? ""
    }

    func askDelete(_ url: URL? = nil) {
        guard let url = url ?? selection else { return }
        deleteTarget = url
        if let model = library.first(where: { $0.url == url }) {
            deleteName = "\(model.title), \(model.detail)"
        } else {
            deleteName = url.deletingPathExtension().lastPathComponent
        }
        confirmDelete = true
    }

    func deleteSelected() {
        guard let target = deleteTarget else { return }
        let removingCurrent = modelURL == target
        let removingSelection = target == selection
        NSWorkspace.shared.recycle([target]) { [weak self] _, error in
            let message = error?.localizedDescription
            Task { @MainActor [weak self] in
                guard let self else { return }
                if let message {
                    self.failure = message
                    self.status = self.failure!
                    return
                }
                if removingCurrent {
                    self.clearModel()
                }
                if removingSelection {
                    self.selection = nil
                }
                self.deleteTarget = nil
                self.reloadLibrary()
            }
        }
    }

    func openFilms(_ urls: [URL]) -> Bool {
        guard let url = urls.first(where: FilmDrop.isFilm) else {
            Log.drop.info("openFilms: kein Film unter \(urls.count) URL(s)")
            return false
        }
        let key = url.standardizedFileURL
        if let recentDrop, recentDrop.url == key, Date().timeIntervalSince(recentDrop.at) < 0.5 {
            Log.drop.info("openFilms: doppelter Drop ignoriert")
            return true
        }
        recentDrop = (key, Date())
        let opened = addFilm(at: key.path) != nil
        if opened {
            Log.drop.info("openFilms: geöffnet \(key.path, privacy: .public)")
        } else {
            Log.drop.error("openFilms: \(self.failure ?? "Fehler", privacy: .public) bei \(key.path, privacy: .public)")
        }
        return opened
    }

    func pickFilm() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.allowedContentTypes = FilmDrop.contentTypes
        panel.prompt = "Öffnen"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        _ = addFilm(at: url.path)
    }

    /// Menu: writes the frame on screen for diagnosis into ~/Downloads/whoodeo-diag/export/<film>_<frame>/:
    /// the preview picture, the cached upscale, the raw source frames and an info file. Computes nothing on the GPU.
    func exportCurrentFrame() {
        guard let facts, frameCount > 0, let id = shownFilmID else { return }
        let frame = min(max(index, 0), frameCount - 1)
        let map = frameMap
        let model = selectedModel
        let context = FrameExportContext(
            filmID: id,
            plan: timePlan,
            preprocess: preprocess,
            store: store,
            modelPath: modelURL?.path,
            modelDetail: model.map { "\($0.title) · \($0.detail)" },
            runName: model?.runName,
            step: model?.step,
            cacheTag: conditionTag(),
            gradeActive: grade != .neutral
        )
        let title = filmTitle ?? facts.url.deletingPathExtension().lastPathComponent
        let url = facts.url
        status = "exportiert Bild \(frame + 1)…"
        let session = self
        Task.detached(priority: .userInitiated) {
            let result = Result<URL, Error> {
                let film = try Film.open(url, map: map)
                return try FrameExport.export(film: film, index: frame, title: title, context: context)
            }
            await MainActor.run {
                switch result {
                case .success(let folder):
                    session.status = "Bild \(frame + 1) exportiert: \(folder.path)"
                    Log.model.info("Bild exportiert: \(folder.path, privacy: .public)")
                case .failure(let error):
                    session.failure = error.localizedDescription
                    session.status = "Export des Bildes fehlgeschlagen: \(error.localizedDescription)"
                }
            }
        }
    }

    func pickExport() {
        guard canExport else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.quickTimeMovie]
        panel.nameFieldStringValue = "recon.mov"
        panel.canCreateDirectories = true
        let accessory = NSHostingView(rootView: ExportAccessory(session: self))
        accessory.frame.size = accessory.fittingSize
        panel.accessoryView = accessory
        guard panel.runModal() == .OK, let url = panel.url else { return }
        if let problem = startExport(url) {
            failure = problem
            status = problem
        }
    }

    func scrub(_ next: Int) {
        scrubTask?.cancel()
        scrubbing = false
        stopPlay()
        go(next)
    }

    /// Move the playhead. A cached frame is shown at once. Inference waits until the thumb rests.
    func preview(_ next: Int) {
        guard frameCount > 0 else { return }
        stopPlay()
        scrubbing = true
        fillInFlight.removeAll()
        index = min(max(next, inPoint), outPoint)
        adoptStore()
        if modelURL == nil || pictures()?.contains(index) == true {
            display()
        }
        scrubTask?.cancel()
        scrubTask = Task { @MainActor in
            try? await Task.sleep(nanoseconds: 150_000_000)
            guard !Task.isCancelled else { return }
            self.endPreview()
        }
    }

    func endPreview() {
        scrubTask?.cancel()
        scrubTask = nil
        guard scrubbing else { return }
        scrubbing = false
        showCurrent()
    }

    func step(_ delta: Int) {
        scrubTask?.cancel()
        scrubbing = false
        stopPlay()
        go(index + delta)
    }

    func togglePlay() {
        guard frameCount > 0 else { return }
        if playing {
            finishPlay()
            return
        }
        scrubbing = false
        scrubTask?.cancel()
        // The comparison is for stills. Playback starts on the upscale.
        if wantedSource == .comparison { showSource(primarySource) }
        playing = true
        playGeneration += 1
        Log.play.info("Wiedergabe ab Bild \(self.index + 1, privacy: .public)")
        beginPlayback()
    }

    /// While the mouse button is down. Without a comparison model the original, also during playback.
    /// With one, the comparison of the still; a click during playback pauses first and stays paused.
    /// Without an upscaler the original is already on screen, so a click does nothing unless a comparison is set.
    func showAlternate(_ show: Bool) {
        if !show {
            showSource(primarySource)
            return
        }
        if comparison != nil {
            showSource(.comparison)
        } else if modelURL != nil {
            showSource(.original)
        }
    }

    func showSource(_ next: ScreenSource) {
        wantedSource = next == .comparison && comparison == nil ? primarySource : next
        if wantedSource == .comparison, playing {
            finishPlay()
            Log.play.info("Vergleich hält die Wiedergabe an")
        }
        refreshSource()
    }

    /// Point the screen at the wanted source for the frame it shows.
    private func refreshSource() {
        guard hasPicture, let stage, let reel = reel() else { return }
        let source = screenSource(for: reel)
        stage.screen().setSource(source, reel: reel)
        if screenSource != source { screenSource = source }
    }

    /// The comparison shows only in a still and only once its frame is stored. Until then the upscale
    /// stays and the comparison model computes the frame.
    private func screenSource(for reel: Reel) -> ScreenSource {
        switch wantedSource {
        case .upscale, .original:
            return wantedSource
        case .comparison:
            guard comparison != nil, !playing else { return primarySource }
            if reel.comparison?.contains(index) == true { return .comparison }
            requestComparison(index)
            return primarySource
        }
    }

    /// The option-click and the context menu of a sidebar line: the reference of the film on screen.
    func toggleComparison(_ url: URL) {
        guard let id = shownFilmID else { return }
        if let reference, Self.samePackage(reference.model, url) {
            setReference(nil, filmID: id)
        } else if let model = library.first(where: { Self.samePackage($0.url, url) }) {
            setReference(settings(of: model), filmID: id)
        }
    }

    /// Training sidebar: the reference of the film on screen, never a global one.
    func setComparison(_ url: URL?) {
        guard let id = shownFilmID else { return }
        if let url, let model = library.first(where: { Self.samePackage($0.url, url) }) {
            setReference(settings(of: model), filmID: id)
        } else if url == nil {
            setReference(nil, filmID: id)
        }
    }

    /// Forget the comparison pictures and its engine.
    private func dropComparison() {
        comparisonEpoch += 1
        comparisonEngine?.settle {}
        comparisonEngine = nil
        comparisonPictures = nil
        comparisonPackage = nil
        comparisonOpened = false
        comparisonComputing = nil
        comparisonLoading = false
        comparisonError = nil
    }

    /// The pictures of the reference: its own model and codec, whatever the main view is set to. Same as the main view: nothing to open.
    private func adoptComparison() {
        guard !comparisonOpened, let reference, let facts, let shownFilmID, facts.count > 0,
              let model = library.first(where: { $0.url == reference.model }), !referenceIsCurrent else { return }
        comparisonOpened = true
        let package = model.url
        let tag = FrameStore.archiveTag(reference.cacheTag, frameMap, fields: fields)
        let key = ModelCacheKey.relativePath(filmID: shownFilmID, model: package, condition: tag)
        let archive = FrameStore.openExisting(filmID: shownFilmID, model: package, count: facts.count, condition: tag)
        comparisonPictures = Pictures(key: key, archive: archive, ram: ram, gate: nil)
        comparisonPackage = package
    }

    /// Compute one frame with the comparison model into memory. Its own engine loads
    /// the film and the package on first use, so the main model and its fill keep going.
    private func requestComparison(_ frame: Int) {
        guard comparisonComputing != frame, let facts, let shownFilmID,
              let package = comparisonPackage, let pictures = comparisonPictures else { return }
        let token = comparisonEpoch
        let engine: Engine
        if let comparisonEngine {
            engine = comparisonEngine
        } else {
            engine = Engine()
            comparisonEngine = engine
            comparisonLoading = true
            Log.model.info("Vergleich lädt \(package.lastPathComponent, privacy: .public)")
            engine.openFilm(facts.url, filmID: shownFilmID, map: frameMap, fields: fields) { _ in }
            engine.openModel(package, condition: reference?.codec, controls: reference?.controls ?? [:]) { [weak self] result in
                Task { @MainActor in
                    guard let self, token == self.comparisonEpoch else { return }
                    self.comparisonLoading = false
                    if case .failure(let error) = result {
                        self.comparisonError = error.localizedDescription
                        Log.model.error("Vergleichsmodell: \(error.localizedDescription, privacy: .public)")
                    }
                }
            }
        }
        comparisonComputing = frame
        comparisonError = nil
        let condition = reference.flatMap { settings in
            settings.codec.map { RequestCondition(codec: $0, controls: settings.controls) }
        }
        engine.request(frame, pictures: pictures, condition: condition) { [weak self] result in
            Task { @MainActor in
                guard let self, token == self.comparisonEpoch else { return }
                if self.comparisonComputing == frame { self.comparisonComputing = nil }
                switch result {
                case .success(let shown):
                    if !shown.fromCache {
                        let timing = String(format: "%.0f ms", shown.milliseconds)
                        Log.model.info("Vergleich rechnet Bild \(frame + 1, privacy: .public) · \(timing, privacy: .public)")
                    }
                    if self.wantedSource == .comparison { self.refreshSource() }
                case .failure(let error):
                    if error is CancellationError { return }
                    self.comparisonError = error.localizedDescription
                    Log.model.error("Vergleich Bild \(frame + 1, privacy: .public): \(error.localizedDescription, privacy: .public)")
                }
            }
        }
    }

    /// The comparison has the frame under the playhead. For scripts.
    var comparisonCached: Bool {
        adoptComparison()
        return comparisonPictures?.contains(index) == true
    }

    func markIn() {
        setRange(index, max(index, outPoint))
    }

    func markOut() {
        setRange(min(inPoint, index), index)
    }

    private func loadModel(_ url: URL, codec: SourceCodec? = nil) {
        loadingModel = true
        modelURL = url
        activeCodec = codec
        failure = nil
        status = "lädt \(url.lastPathComponent)"
        releaseArchive()
        modelLoad += 1
        let token = modelLoad
        engine.openModel(url, condition: codec, controls: wantedControls()) { [weak self] result in
            Task { @MainActor in
                guard let self, token == self.modelLoad else { return }
                self.applyModel(result)
            }
        }
    }

    private func applyModel(_ result: Result<PackageInfo, Error>) {
        switch result {
        case .success(let info):
            modelLabel = info.label
            conditionSize = info.takesCondition ? info.conditionSize : 0
            if info.takesCondition {
                let codec = activeCodec ?? wantedCodec()
                activeCodec = codec
                if let codec { engine.setCondition(codec, controls: wantedControls()) }
                Log.model.info("Modell \(self.modelURL?.lastPathComponent ?? "", privacy: .public) · Codec \(codec?.rawValue ?? "-", privacy: .public) · Wahl \(self.codecChoice.rawValue, privacy: .public) · Film \(self.filmCodec?.rawValue ?? "-", privacy: .public)")
            } else {
                activeCodec = nil
            }
            loadingModel = false
            failure = nil
            if facts == nil {
                status = "Film öffnen"
            }
            if info.outFrames != fields {
                // A field-splitting model shows the film at twice the rate; switchMap shows the frame.
                if facts != nil {
                    switchMap(frameMap, fields: info.outFrames)
                } else {
                    fields = info.outFrames
                }
                return
            }
            showCurrent()
        case .failure(let error):
            loadingModel = false
            failure = error.localizedDescription
            status = failure!
        }
    }

    /// `frame` is where the playhead lands, clamped to the film and its range.
    private func loadFilm(_ url: URL, id: String, frame: Int = 0) {
        if shownFilmID == id, busy { return }
        cancelTimeScan()
        facts = nil
        frameCount = 0
        shownFilmID = id
        loadingFilmID = id
        failure = nil
        queue.pump()
        originals = nil
        let entry = films.first { $0.id == id }
        preprocess = entry?.preprocess ?? .none
        grade = entry?.grade ?? .neutral
        controls = InferenceSettings.controls(from: entry?.controls)
        codecChoice = entry?.codec.flatMap(CodecChoice.init(rawValue:)) ?? .auto
        syncFillGate()
        adoptFilmUpscaler(from: entry)
        adoptFilmReference(from: entry)
        // A measurement from before resolves at once. The film checks that it was made for this file.
        frameMap = nil
        decimateNote = ""
        timePlan = nil
        let features = TimeAnalysis.cached(filmID: id)
        if let features {
            let planned = planTime(features, id: id)
            if preprocess.plansTime {
                frameMap = planned.map
                decimateNote = planned.note
            }
        }
        releaseArchive()
        busy = true
        status = "öffnet \(url.lastPathComponent)"
        let openedFields = fields
        engine.openFilm(url, filmID: id, map: frameMap, fields: openedFields) { [weak self] result in
            Task { @MainActor in
                guard let self, self.loadingFilmID == id else { return }
                switch result {
                case .success(let facts):
                    self.loadingFilmID = nil
                    if facts.cycle == nil { self.frameMap = nil }
                    if self.preprocess.plansTime, features?.count != facts.sourceCount {
                        self.timePlan = nil
                        self.startTimeScan(url: url, id: id)
                    }
                    self.facts = facts
                    self.originals = Originals(url: facts.url, map: self.frameMap, fields: self.fields)
                    self.frameCount = facts.count
                    self.index = min(max(frame, 0), max(facts.count - 1, 0))
                    self.applyRange()
                    self.busy = false
                    self.failure = nil
                    self.status = "\(facts.width)×\(facts.height) · \(facts.count) Bilder"
                    self.filmCodec = facts.codec
                    Log.model.info("Film-Codec \(facts.codecName, privacy: .public) → \(facts.codec?.rawValue ?? "-", privacy: .public)")
                    self.rememberShownFacts(facts, id: id)
                    // A model that loaded meanwhile wants other pictures per frame.
                    if self.fields != openedFields {
                        let wanted = self.fields
                        self.fields = openedFields
                        self.switchMap(self.frameMap, fields: wanted)
                        return
                    }
                    // Automatic follows the film: another codec loads another package, and that shows the frame.
                    if !self.syncCodecPackage() {
                        self.showCurrent()
                    }
                case .failure(let error):
                    self.loadingFilmID = nil
                    self.busy = false
                    self.failure = error.localizedDescription
                    self.status = self.failure!
                }
            }
        }
    }

    private func reloadFilms() {
        filmList = FilmLibrary.load()
        films = stampFilmFiles(filmList.films)
        syncFillGate()
    }

    /// Whether each film's file is there, for the list and the queue. Not called from a view.
    private func stampFilmFiles(_ items: [OpenFilm]) -> [OpenFilm] {
        var items = items
        for i in items.indices {
            items[i].fileMissing = !FileManager.default.fileExists(atPath: items[i].path)
        }
        return items
    }

    private func startFilmListWatch() {
        filmListWatch = Publishers.CombineLatest(
            Publishers.CombineLatest4($films, $progress, $exports, $queueFilmID),
            Publishers.CombineLatest4($queueSkips, $library, $playing, $filmSelection)
        )
        // A @Published publisher fires before the value is stored; one main-queue turn later the list reads the new values.
        .receive(on: DispatchQueue.main)
        .sink { [weak self] _, _ in
            self?.syncFilmList()
        }
        syncFilmList()
    }

    /// Push the list and row status when their inputs change, not on every playhead or zoom tick.
    func syncFilmList() {
        let nextRows = Dictionary(uniqueKeysWithValues: films.map { ($0.id, state(of: $0)) })
        if filmListModel.films != films { filmListModel.films = films }
        if filmListModel.rows != nextRows { filmListModel.rows = nextRows }
    }

    private func rememberShownFacts(_ facts: FilmFacts, id: String) {
        do {
            try FilmLibrary.mutate { list in
                FilmLibrary.remember(id, width: facts.width, height: facts.height, frames: facts.count, in: &list)
            }
        } catch {
            Log.fill.error("Filmliste nicht geschrieben: \(error.localizedDescription, privacy: .public)")
        }
        reloadFilms()
    }

    /// Drop the picture. The list entry and the cache stay.
    private func closeShownFilm() {
        cancelTimeScan()
        frameMap = nil
        timePlan = nil
        preprocess = .none
        decimateNote = ""
        shownFilmID = nil
        controls = [:]
        codecChoice = .auto
        filmCodec = nil
        loadingFilmID = nil
        facts = nil
        originals = nil
        frameCount = 0
        index = 0
        inPoint = 0
        outPoint = 0
        hasRange = false
        busy = false
        failure = nil
        releaseArchive()
        selection = nil
        if modelURL != nil || loadingModel {
            clearModel()
        } else {
            modelLabel = ""
        }
        status = "Film öffnen"
    }

    private func startLibraryWatch() {
        reloadLibrary()
        if libraryWatch == nil {
            libraryWatch = ChangeWatch([ModelLibrary.directory] + ChangeWatch.databaseFiles) { [weak self] in
                self?.reloadLibrary()
            }
        }
    }

    /// Scans packages off the main thread. Only a changed list is published;
    /// metric rows of a training leave it alone.
    private func reloadLibrary() {
        DispatchQueue.global(qos: .utility).async { [weak self] in
            let models = ModelLibrary.models()
            DispatchQueue.main.async { self?.applyLibrary(models) }
        }
    }

    private func applyLibrary(_ models: [LibraryModel]) {
        guard models != library else { return }
        library = models
        indexModels(models)
        let urls = library.map(\.url)
        DispatchQueue.global(qos: .utility).async {
            FrameStore.pruneModelCaches(keep: Set(urls.map(FrameStore.modelKey(of:))))
        }
        if let selection, !library.contains(where: { $0.url == selection }) {
            self.selection = nil
        }
        if let id = shownFilmID {
            let entry = films.first { $0.id == id }
            adoptFilmUpscaler(from: entry)
            adoptFilmReference(from: entry)
        }
        if selection != nil, modelURL != nil, !loadingModel {
            syncCodecPackage()
        }
        queue.pump()
    }

    private func clearModel() {
        modelLoad += 1
        loadingModel = false
        modelURL = nil
        conditionSize = 0
        activeCodec = nil
        modelLabel = facts != nil ? "Kein Upscaler" : ""
        releaseArchive()
        engine.dropModel()
        failure = nil
        wantedSource = .original
        if fields != 1 {
            if facts != nil {
                switchMap(frameMap, fields: 1)
            } else {
                fields = 1
            }
        }
        if facts != nil {
            display()
        } else {
            pixelWidth = 0
            pixelHeight = 0
            status = "Film öffnen"
        }
    }

    /// Quit: stop playback, fill and scans, then wait off the main thread until both engines
    /// have finished their current frame. `done` runs on the main actor.
    func prepareToQuit(done: @escaping @MainActor () -> Void) {
        guard !quitting else { return }
        quitting = true
        epoch += 1
        stopPlay()
        scrubTask?.cancel()
        cancelTimeScan()
        queue.stop()
        let engines = [engine, queue.engine] + (comparisonEngine.map { [$0] } ?? [])
        let exporter = exporter
        Log.fill.info("Beenden: warte auf das Modell")
        DispatchQueue.global(qos: .userInitiated).async {
            let started = CFAbsoluteTimeGetCurrent()
            exporter.shutdown(timeout: 5)
            let idle = engines.map { $0.shutdown(timeout: 20) }.allSatisfy { $0 }
            let waited = String(format: "%.1f s", CFAbsoluteTimeGetCurrent() - started)
            Log.fill.info("Beenden: Modell \(idle ? "frei" : "noch beschäftigt", privacy: .public) nach \(waited, privacy: .public)")
            DispatchQueue.main.async {
                MainActor.assumeIsolated { done() }
            }
        }
    }

    /// Publish the open index before the process exits. Dropping the archive publishes as well.
    func flushStore() {
        store?.flush()
        queue.target?.store.flush()
    }

    /// Drop the pictures on screen. The archive on disk stays with its model.
    private func releaseArchive() {
        epoch += 1
        preload = nil
        stopPlay(clear: true)
        scrubTask?.cancel()
        scrubbing = false
        fillInFlight.removeAll()
        playFetching = false
        busy = false
        resetFillHolds()
        store?.flush()
        store = nil
        archiveOpen = false
        dropComparison()
        hasPicture = false
        milliseconds = nil
        known = Coverage(count: frameCount)
        flushCoverage()
        resetScale()
    }

    /// A computed frame stores every picture of its source frame (both fields), so all count as known.
    private func noteStored(_ index: Int) {
        let first = index - index % fields
        for picture in first ..< first + fields where picture == index || store?.contains(picture) == true {
            known.insert(picture)
        }
        noteProgress()
    }

    /// The archive for the settings now: the one that exists, or a new one only while the applied film may write
    /// (`archiveWrites`). Nothing else creates an archive. The archive of other settings is closed.
    private func adoptStore() {
        guard !cacheSuspended, let facts, let modelURL, let shownFilmID, facts.count > 0 else { return }
        let tag = conditionTag()
        if archiveOpen, tag == openedTag, store != nil || !archiveWrites { return }
        store?.flush()
        store = nil
        do {
            if archiveWrites {
                store = try FrameStore.open(filmID: shownFilmID, model: modelURL, count: facts.count, condition: tag)
            } else {
                store = FrameStore.openExisting(filmID: shownFilmID, model: modelURL, count: facts.count, condition: tag)
            }
        } catch {
            failure = error.localizedDescription
            status = failure!
        }
        archiveOpen = true
        openedTag = tag
        known = store?.coverage() ?? Coverage(count: frameCount)
        flushCoverage()
        noteProgress()
    }

    private func showCurrent() {
        guard facts != nil else { return }
        if modelURL == nil {
            busy = false
            display()
            queue.pump()
            return
        }
        if codecMissing {
            busy = false
            status = "Der Codec des Films ist keinem Trainingscodec (h264, MPEG-4, MPEG-2) zugeordnet. Bitte im Codec-Menü einen wählen."
            display()
            return
        }
        resetFillHolds()
        adoptStore()
        guard let pictures = pictures() else { return }
        if pictures.contains(index) {
            busy = false
            display()
            scheduleFill()
            return
        }
        busy = true
        if !hasPicture { status = "rechnet…" }
        let wanted = index
        let token = epoch
        fillInFlight.removeAll()
        engine.request(wanted, pictures: pictures, condition: requestCondition()) { [weak self] result in
            Task { @MainActor in
                guard let self, token == self.epoch else { return }
                self.deliver(result)
            }
        }
    }

    private func go(_ next: Int) {
        guard frameCount > 0 else { return }
        index = min(max(next, inPoint), outPoint)
        showCurrent()
    }

    /// Stop playback. The picture stays until the next still replaces it, unless `clear` drops it.
    private func stopPlay(clear: Bool = false) {
        playing = false
        playGeneration += 1
        playFetching = false
        if clear {
            stage?.screenIfCreated()?.stop()
        } else {
            stage?.screenIfCreated()?.yield()
        }
    }

    /// Pause on the frame the screen shows, then treat it like any other still.
    private func finishPlay() {
        if let frame = stage?.screenIfCreated()?.pause() {
            index = frame
        }
        stopPlay()
        Log.play.info("Pause bei Bild \(self.index + 1, privacy: .public)")
        showCurrent()
    }

    /// Playback hands ProRes samples, or the originals or the comparison while the mouse is down, to the system video display.
    private func beginPlayback() {
        if modelURL != nil { adoptStore() }
        if pixelWidth == 0, let facts {
            pixelWidth = facts.width
            pixelHeight = facts.height
        }
        guard pixelWidth > 0, let stage, let reel = reel() else {
            playing = false
            return
        }
        if modelURL == nil {
            if status != "Wiedergabe" { status = "Wiedergabe" }
        } else if known.contains(index) {
            if status != "Wiedergabe · Cache" { status = "Wiedergabe · Cache" }
        } else if status != "rechnet…" {
            status = "rechnet…"
        }
        stage.screen().play(from: index, reel: reel) { [weak self] event in
            self?.handlePlayback(event)
        }
        scheduleFill(allowWhilePlaying: true)
    }

    private func handlePlayback(_ event: FrameScreen.Event) {
        switch event {
        case .show(let frame):
            guard playing, frame >= 0, frame < frameCount else { return }
            noteShown(frame)
            // The screen already shows the frame; the slider only needs about 10 Hz.
            if frame != index, allowUITick(.playhead) { index = frame }
            if modelURL == nil {
                if status != "Wiedergabe" { status = "Wiedergabe" }
            } else if status != "Wiedergabe · Cache" {
                status = "Wiedergabe · Cache"
            }
        case .needs(let frame):
            guard playing else { return }
            if frame <= index + 1, !known.contains(frame), status != "rechnet…" {
                status = "rechnet…"
            }
            ensureFrame(frame)
        case .ended:
            guard playing else { return }
            finishPlay()
        case .failed(let message):
            guard playing else { return }
            stopPlay()
            failure = message
            status = message
            Log.play.error("Wiedergabe: \(message, privacy: .public)")
        }
    }

    /// The frame under or just ahead of the playhead is missing. Store it, and let the video layer show the ProRes sample.
    private func ensureFrame(_ frame: Int) {
        guard playing, modelURL != nil, !codecMissing, frame >= 0, frame < frameCount else { return }
        if known.contains(frame) || playFetching || fillInFlight.contains(frame) { return }
        playFetching = true
        let generation = playGeneration
        let token = epoch
        engine.request(frame, pictures: pictures(), condition: requestCondition()) { [weak self] result in
            Task { @MainActor in
                guard let self, generation == self.playGeneration else { return }
                self.playFetching = false
                guard token == self.epoch else { return }
                switch result {
                case .success(let shown):
                    if shown.archived { self.noteStored(shown.index) }
                    if !shown.fromCache { self.noteScaled(1) }
                    guard self.playing else { return }
                    self.scheduleFill(allowWhilePlaying: true)
                case .failure(let error):
                    if error is CancellationError {
                        if self.playing { self.continuePlaybackWork() }
                        return
                    }
                    guard frame <= self.index + 1 else { return }
                    self.stopPlay()
                    self.failure = error.localizedDescription
                    self.status = self.failure!
                }
            }
        }
    }

    private func continuePlaybackWork() {
        scheduleFill(allowWhilePlaying: playing)
    }

    private static func seconds(_ duration: Duration) -> Double {
        let parts = duration.components
        return Double(parts.seconds) + Double(parts.attoseconds) / 1e18
    }

    private func deliver(_ result: Result<Shown, Error>) {
        busy = false
        switch result {
        case .success(let shown):
            if shown.archived { noteStored(shown.index) }
            if !shown.fromCache { noteScaled(1) }
            if shown.index == index, !playing {
                display(milliseconds: shown.fromCache ? nil : shown.milliseconds)
            }
            if !playing { scheduleFill() }
        case .failure(let error):
            playing = false
            failure = error.localizedDescription
            status = failure!
        }
    }

    /// Show the stored frame under the playhead as a still, or the original without a model.
    private func display(milliseconds computed: Double? = nil) {
        if modelURL == nil {
            guard let facts else { return }
            if pixelWidth != facts.width { pixelWidth = facts.width }
            if pixelHeight != facts.height { pixelHeight = facts.height }
            if !hasPicture { hasPicture = true }
            if milliseconds != nil { milliseconds = nil }
            if failure != nil { failure = nil }
            if modelLabel != "Kein Upscaler" { modelLabel = "Kein Upscaler" }
            let text = "Bild \(index + 1) von \(frameCount)"
            if status != text { status = text }
            showStill()
            return
        }
        guard let pictures = pictures(), let size = pictures.dimensions(at: index) else { return }
        if pixelWidth != size.width { pixelWidth = size.width }
        if pixelHeight != size.height { pixelHeight = size.height }
        if !hasPicture { hasPicture = true }
        if milliseconds != computed { milliseconds = computed }
        if failure != nil { failure = nil }
        refreshStatus()
        showStill()
    }

    /// The line under the picture for a still with a model: frame, time, where it comes from, what runs in the
    /// background. "Cache" is the archive, "RAM" a picture that was computed without one.
    private func refreshStatus() {
        guard modelURL != nil, hasPicture, !playing, let pictures = pictures() else { return }
        var parts = ["Bild \(index + 1) von \(frameCount)"]
        if let milliseconds { parts.append(String(format: "%.0f ms", milliseconds)) }
        parts.append(pictures.archived(index) ? "Cache" : "RAM")
        if let preloadNote { parts.append(preloadNote) }
        if shownIsDraft {
            parts.append("Entwurf")
        } else if archiveWrites {
            parts.append("Cache füllen")
        }
        let text = parts.joined(separator: " · ") + codecNote
        if status != text { status = text }
    }

    private func showStill() {
        guard hasPicture, let stage, let reel = reel() else { return }
        let source = screenSource(for: reel)
        stage.screen().show(index, reel: reel, source: source)
        if screenSource != source { screenSource = source }
    }

    /// What the screen may show for the open film and model.
    private func reel() -> Reel? {
        guard let facts else { return nil }
        let pictures = modelURL == nil ? nil : pictures()
        guard modelURL == nil ? originals != nil : pictures != nil else { return nil }
        adoptComparison()
        return Reel(pictures: pictures, originals: originals, comparison: comparisonPictures, fps: max(facts.fps, 1), starts: facts.starts, count: outPoint + 1,
                    sound: facts.audio.map { Sound(url: facts.url, track: $0, origin: facts.origin) })
    }

    private func resetFillHolds() {
        fillSkipped.removeAll()
        fillStrikes = 0
        fillHalted = false
        fillError = nil
        fillReportedDone = false
        fillAnnounced = false
    }

    /// The next hole to the right of the slider, then holes in front of it.
    /// A frame that already failed is left out until the next seek.
    private func nextFillIndex() -> Int? {
        let upper = outPoint + 1
        guard var hole = known.nextMissing(after: index, from: inPoint, until: upper) else { return nil }
        var steps = 0
        // Frames the engine already has (both pictures of a frame come from one run) are not asked for twice.
        let skipped = { (hole: Int) in
            self.fillSkipped.contains(hole) || self.fillInFlight.contains { $0 / self.fields == hole / self.fields }
        }
        while skipped(hole) {
            steps += 1
            if steps > fillSkipped.count + Self.fillDepth { return nil }
            guard let later = known.nextMissing(after: hole, from: inPoint, until: upper), later != hole else { return nil }
            hole = later
        }
        return hole
    }

    // MARK: Slider values in memory

    /// All values of one FiLM control for the frame on screen, computed ahead into memory (`ram`), so the slider shows
    /// each of them at once. `others` are the other controls' values the set was made with.
    private struct Preload {
        var control: FilmControl
        var frame = -1
        var others: [FilmControl: Float] = [:]
        var remaining: [Float] = []
        var inFlight: Set<Float> = []
        var total = 0
    }

    private var preload: Preload?
    /// Counts new sets. A result of an older set is not counted.
    private var preloadToken = 0

    /// Values of the set that are not in memory yet.
    private var preloading: Bool { preload.map { !$0.remaining.isEmpty || !$0.inFlight.isEmpty } ?? false }

    /// "Vorberechnung Schärfe 7/21" while a set is being computed.
    private var preloadNote: String? {
        guard let preload, preloading else { return nil }
        return "Vorberechnung \(preload.control.shortTitle) \(preload.total - preload.remaining.count - preload.inFlight.count)/\(preload.total)"
    }

    /// A slider was touched: its set for the frame on screen is computed ahead. It follows the frame and the other
    /// slider from then on, until the film, the model or playback changes.
    func beginPreload(_ control: FilmControl) {
        guard conditionSize > 0, modelURL != nil, controlSelectable(control) else { return }
        if preload?.control != control { preload = Preload(control: control) }
        scheduleFill()
    }

    /// Asks the engine for the values of the set, the one nearest the slider first. Only while the frame on screen
    /// is there and nothing else is asked of the engine. True while the set has work, so fill and the queue wait.
    private func pumpPreload(allowWhilePlaying: Bool) -> Bool {
        guard var work = preload, conditionSize > 0, modelURL != nil, facts != nil else { return false }
        if playing { return false }
        guard !scrubbing, !busy, !playFetching else { return preloading }
        let others = wantedControls().filter { $0.key != work.control }
        if work.frame != index || work.others != others {
            preloadToken += 1
            work.frame = index
            work.others = others
            work.remaining = work.control.grid
            work.inFlight = []
            work.total = work.remaining.count
        }
        let current = controls[work.control] ?? work.control.sliderDefault
        while work.inFlight.count < Self.fillDepth, let value = work.remaining.min(by: { abs($0 - current) < abs($1 - current) }) {
            work.remaining.removeAll { $0 == value }
            var values = work.others
            values[work.control] = value
            guard let pictures = pictures(controls: values), !pictures.contains(work.frame) else { continue }
            work.inFlight.insert(value)
            requestPreload(value, controls: values, pictures: pictures, frame: work.frame)
        }
        preload = work
        refreshStatus()
        return preloading
    }

    private func requestPreload(_ value: Float, controls: [FilmControl: Float], pictures: Pictures, frame: Int) {
        let token = preloadToken
        engine.request(frame, pictures: pictures, condition: requestCondition(controls)) { [weak self] result in
            Task { @MainActor in
                guard let self, token == self.preloadToken, var work = self.preload else { return }
                work.inFlight.remove(value)
                if case .failure(let error) = result {
                    if error is CancellationError {
                        work.remaining.append(value)
                    } else {
                        Log.model.error("Vorberechnung \(value, privacy: .public): \(error.localizedDescription, privacy: .public)")
                    }
                }
                self.preload = work
                self.scheduleFill()
            }
        }
    }

    private func scheduleFill(allowWhilePlaying: Bool = false) {
        guard !quitting, !cacheSuspended, !codecMissing else { return }
        if pumpPreload(allowWhilePlaying: allowWhilePlaying) { return }
        // Nothing to fill on screen (a draft, or nothing may be written now): the queue may have the GPU.
        guard archiveWrites, store != nil else {
            queue.pump()
            return
        }
        guard !fillHalted else {
            queue.pump()
            return
        }
        // At the limit the walk waits. Nothing is deleted; frames looked at on purpose are still stored.
        if CacheBudget.isFull {
            if cacheNote != Self.limitNote {
                cacheNote = Self.limitNote
                Log.fill.info("fill pausiert: Cache-Limit erreicht")
            }
            return
        }
        if fillInFlight.count >= Self.fillDepth || playFetching || scrubbing || busy { return }
        if playing && !allowWhilePlaying { return }
        guard modelURL != nil, let next = nextFillIndex() else {
            queue.pump()
            if !fillReportedDone {
                fillReportedDone = true
                flushCoverage()
                if fillSkipped.isEmpty {
                    Log.fill.info("fill fertig")
                } else {
                    Log.fill.info("fill überspringt \(self.fillSkipped.count, privacy: .public) Bilder, sonst nichts offen")
                }
            }
            return
        }
        let token = epoch
        fillInFlight.append(next)
        fillReportedDone = false
        if fillAnnounced {
            Log.fill.debug("fill Bild \(next + 1, privacy: .public)")
        } else {
            fillAnnounced = true
            Log.fill.info("fill startet Bild \(next + 1, privacy: .public)")
        }
        engine.request(next, pictures: pictures(), condition: requestCondition(), qos: .utility) { [weak self] result in
            Task { @MainActor in
                guard let self else { return }
                self.fillInFlight.removeAll { $0 == next }
                guard token == self.epoch else { return }
                switch result {
                case .success(let shown):
                    self.fillStrikes = 0
                    self.fillError = nil
                    if shown.archived { self.noteStored(shown.index) }
                    if !shown.fromCache { self.noteScaled(1) }
                    Log.fill.debug("fill speichert Bild \(shown.index + 1, privacy: .public)")
                    if self.playing {
                        self.continuePlaybackWork()
                        return
                    }
                    guard !self.scrubbing, !self.busy else { return }
                    self.scheduleFill()
                case .failure(let error):
                    if error is CancellationError {
                        Log.fill.info("fill Bild \(next + 1, privacy: .public) verdrängt")
                        self.continuePlaybackWork()
                        return
                    }
                    let text = error.localizedDescription
                    self.fillError = text
                    self.fillSkipped.insert(next)
                    self.fillStrikes += 1
                    Log.fill.error("fill Bild \(next + 1, privacy: .public): \(text, privacy: .public)")
                    if self.fillStrikes >= 2 {
                        self.fillHalted = true
                        self.fillAnnounced = false
                        Log.fill.error("fill steht nach zwei Fehlern hintereinander")
                        return
                    }
                    self.continuePlaybackWork()
                }
            }
        }
        // Queue the next one behind it, up to `fillDepth`.
        scheduleFill(allowWhilePlaying: allowWhilePlaying)
    }

    private static let limitNote = "Cache-Limit erreicht – pausiert"

    /// Location, limit, or contents changed in the settings window. A fill that waited for room goes on.
    private func cacheSettingsChanged() {
        let note: String? = !CacheSettings.isAvailable
            ? "Cache-Ordner nicht erreichbar"
            : (CacheBudget.isFull && fillCache ? Self.limitNote : nil)
        let resumed = cacheNote == Self.limitNote && note == nil
        if note == Self.limitNote, cacheNote != note { Log.fill.info("fill pausiert: Cache-Limit erreicht") }
        if cacheNote != note { cacheNote = note }
        if resumed {
            Log.fill.info("fill geht weiter: Platz im Cache")
            resetFillHolds()
            if !playing { scheduleFill() }
            queue.pump()
        }
    }

    /// The queue stands at the cache limit.
    func noteCacheLimit() {
        guard cacheNote != Self.limitNote else { return }
        cacheNote = Self.limitNote
        Log.fill.info("Warteschlange pausiert: Cache-Limit erreicht")
    }

    /// Why the cache folder cannot change right now. Nil when it can.
    var cacheBusyReason: String? {
        if exporting { return "Während eines Exports bleibt der Cache-Ordner, wie er ist." }
        if decimateProgress != nil { return "Bitte warten, bis die Messung der Zeitstruktur fertig ist." }
        return nil
    }

    /// Close every archive and wait until both engines let go of them. The film and model stay loaded.
    func suspendCache(done: @escaping @MainActor () -> Void) {
        cacheSuspended = true
        store?.flush()
        queue.target?.store.flush()
        queue.stop()
        let engines = [engine, queue.engine] + (comparisonEngine.map { [$0] } ?? [])
        releaseArchive()
        status = "Cache wird umgestellt…"
        let group = DispatchGroup()
        for engine in engines {
            group.enter()
            engine.settle { group.leave() }
        }
        group.notify(queue: .main) {
            MainActor.assumeIsolated { done() }
        }
    }

    /// Open the archive of the frame on screen again, from the folder now configured.
    func resumeCache() {
        cacheSuspended = false
        cacheSettingsChanged()
        if shownFilmID != nil, facts != nil {
            showCurrent()
        } else if status == "Cache wird umgestellt…" {
            status = ""
        }
    }

    /// Delete one film's frame caches; the film stays in the list. A message means nothing was deleted.
    func clearCache(filmID: String) -> String? {
        let shown = shownFilmID == filmID
        if exports[filmID]?.isRunning == true { return "Der Film wird gerade exportiert." }
        if shown {
            let engines = [engine] + (comparisonEngine.map { [$0] } ?? [])
            cancelTimeScan()
            releaseArchive()
            settle(engines)
        }
        if queue.activeFilmID == filmID {
            queue.stop()
            settle([queue.engine])
        }
        progress[filmID] = nil
        defer { if shown { showCurrent() } }
        do {
            try FrameStore.removeCache(id: filmID)
            Log.fill.info("Cache eines Films geleert")
            return nil
        } catch {
            return error.localizedDescription
        }
    }

    /// Export the range of the film on screen. Nothing is computed for it: with a model the range
    /// must be in the archive already, which the fill takes care of. Returns a message when it cannot start.
    /// `keepExisting` writes beside a file that is already there instead of replacing it.
    @discardableResult
    private func startExport(
        _ url: URL, keepExisting: Bool = false,
        done: (@MainActor () -> Void)? = nil, failed: (@MainActor (String) -> Void)? = nil
    ) -> String? {
        guard let facts, let id = shownFilmID, frameCount > 0 else { return "Film fehlt." }
        if exports[id]?.isRunning == true { return "Der Film wird gerade exportiert." }
        let range = inPoint..<(outPoint + 1)
        var archive: FrameStore?
        if modelURL != nil {
            adoptStore()
            guard let store else { return "Kein Cache. Einstellungen anwenden und „Cache füllen“ einschalten, dann geht der Export." }
            let missing = known.missing(from: range.lowerBound, until: range.upperBound)
            if missing > 0 {
                return "Im Bereich fehlen noch \(missing) Bilder. Cache füllen rechnet sie, dann geht der Export."
            }
            archive = store
        }
        let job = ExportJob(
            filmID: id, source: facts.url, map: frameMap, fields: fields, store: archive,
            url: url, keepExisting: keepExisting, codec: codec, range: range, grade: grade
        )
        runExport(job, done: done, failed: failed)
        return nil
    }

    /// Hand a job to the export queue and follow it in `exports`. `done` runs on success, `failed` with the reason.
    private func runExport(_ job: ExportJob, done: (@MainActor () -> Void)? = nil, failed: (@MainActor (String) -> Void)? = nil) {
        let id = job.filmID
        exports[id] = .running(0)
        failure = nil
        status = "exportiert \(job.url.lastPathComponent)"
        Log.fill.info("Export startet: \(job.range.count, privacy: .public) Bilder")
        exporter.run(job, progress: { [weak self] fraction in
            Task { @MainActor in
                guard let self, self.exports[id]?.isRunning == true else { return }
                self.exports[id] = .running(fraction)
            }
        }, done: { [weak self] result in
            Task { @MainActor in
                guard let self else { return }
                switch result {
                case .success(let written):
                    self.exports[id] = .done(written.lastPathComponent)
                    self.status = "geschrieben \(written.lastPathComponent)"
                    Log.fill.info("Export fertig")
                    done?()
                case .failure(let error):
                    let text = error.localizedDescription
                    self.exports[id] = .failed(text)
                    self.failure = text
                    self.status = text
                    Log.fill.error("Export: \(text, privacy: .public)")
                    failed?(text)
                }
                self.queue.pump()
            }
        })
    }

    // MARK: Progress, auto-export, queue

    /// The film on screen: how much of its range the archive holds. A finished range exports itself.
    private func noteProgress() {
        guard let id = shownFilmID, !shownIsDraft, modelURL != nil, store != nil, frameCount > 0 else { return }
        let missing = known.missing(from: inPoint, until: outPoint + 1)
        noteProgress(id: id, missing: missing, total: outPoint - inPoint + 1)
        if missing == 0 { autoExportShown() }
    }

    /// Publish and store a film's progress when its whole percent changes. 100 only when nothing is missing.
    func noteProgress(id: String, missing: Int, total: Int) {
        guard total > 0 else { return }
        let fraction = Double(total - max(missing, 0)) / Double(total)
        let percent = { (value: Double) in missing == 0 && value >= 1 ? 100 : min(99, Int(value * 100)) }
        if let old = progress[id], percent(old) == percent(fraction), (old >= 1) == (fraction >= 1) { return }
        progress[id] = fraction
        do {
            try FilmLibrary.mutate { FilmLibrary.remember(id, progress: fraction, in: &$0) }
        } catch {
            Log.fill.error("Filmliste nicht geschrieben: \(error.localizedDescription, privacy: .public)")
        }
    }

    /// Another model or none: the old share no longer says anything.
    private func forgetProgress(_ id: String) {
        guard progress[id] != nil || films.first(where: { $0.id == id })?.progress != nil else { return }
        progress[id] = nil
        do {
            try FilmLibrary.mutate { FilmLibrary.remember(id, progress: nil, in: &$0) }
        } catch {
            Log.fill.error("Filmliste nicht geschrieben: \(error.localizedDescription, privacy: .public)")
        }
    }

    /// What an automatic export of this film would write: its applied settings and the codec.
    private func exportMark(_ film: OpenFilm) -> ExportMark? {
        film.applied.map { ExportMark(settings: $0, codec: codec.rawValue) }
    }

    /// The automatic export wrote this film as it is applied now.
    func isExported(_ film: OpenFilm) -> Bool {
        film.exported != nil && film.exported == exportMark(film)
    }

    /// An export folder is set and this film's finished range was not written there in this form yet.
    func wantsAutoExport(_ film: OpenFilm) -> Bool {
        ExportSettings.folder != nil && film.applied != nil && film.exported != exportMark(film)
    }

    private func autoExportURL(_ film: OpenFilm, folder: URL) -> URL {
        let name = URL(fileURLWithPath: film.path).deletingPathExtension().lastPathComponent
        return folder.appendingPathComponent(name).appendingPathExtension("mov")
    }

    /// The file the automatic export starts from, or nil when it should not run. A failed export waits for
    /// „Erneut exportieren“; a missing folder counts as failed.
    private func autoExportReady(_ film: OpenFilm) -> URL? {
        guard film.exportError == nil, wantsAutoExport(film), let folder = ExportSettings.folder else { return nil }
        if let state = exports[film.id], !state.isDone { return nil }
        var directory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: folder.path, isDirectory: &directory), directory.boolValue else {
            rememberExportError("Export-Ordner fehlt", id: film.id)
            return nil
        }
        return autoExportURL(film, folder: folder)
    }

    private func autoExportShown() {
        guard let id = shownFilmID, let film = films.first(where: { $0.id == id }), !film.isDraft,
              let url = autoExportReady(film), let mark = exportMark(film) else { return }
        Log.fill.info("Auto-Export des gezeigten Films")
        let problem = startExport(
            url, keepExisting: true,
            done: { [weak self] in self?.rememberExport(mark, id: id) },
            failed: { [weak self] text in self?.rememberExportError(text, id: id) }
        )
        if let problem { rememberExportError(problem, id: id) }
    }

    /// The queue finished a film's range.
    func queuedFilmFinished(_ target: QueuedFilm) {
        Log.fill.info("Warteschlange: Film fertig gerechnet")
        guard let film = films.first(where: { $0.id == target.id }), !film.isDraft,
              let url = autoExportReady(film), let mark = exportMark(film) else { return }
        let job = ExportJob(
            filmID: target.id, source: target.source, map: target.map, fields: target.fields, store: target.store,
            url: url, keepExisting: true, codec: codec, range: target.range, grade: film.grade ?? .neutral
        )
        Log.fill.info("Auto-Export aus der Warteschlange")
        runExport(
            job,
            done: { [weak self] in self?.rememberExport(mark, id: target.id) },
            failed: { [weak self] text in self?.rememberExportError(text, id: target.id) }
        )
    }

    private func rememberExport(_ mark: ExportMark, id: String) {
        do {
            try FilmLibrary.mutate { FilmLibrary.remember(id, exported: mark, in: &$0) }
        } catch {
            Log.fill.error("Filmliste nicht geschrieben: \(error.localizedDescription, privacy: .public)")
        }
        reloadFilms()
    }

    private func rememberExportError(_ text: String?, id: String) {
        do {
            try FilmLibrary.mutate { FilmLibrary.remember(id, exportError: text, in: &$0) }
        } catch {
            Log.fill.error("Filmliste nicht geschrieben: \(error.localizedDescription, privacy: .public)")
        }
        reloadFilms()
    }

    /// „Erneut exportieren“ after a failed automatic export: once more, the film on screen at once, others through the queue.
    func retryExport(id: String) {
        guard let film = films.first(where: { $0.id == id }), film.exportError != nil else { return }
        Log.fill.info("Export wird erneut versucht")
        rememberExportError(nil, id: id)
        if exports[id]?.isRunning != true { exports[id] = nil }
        if id == shownFilmID { noteProgress() }
        queue.reset()
    }

    /// Something keeps an applied film from being computed: its file, its model, or what the queue ran into.
    /// Nil while the model list is not read yet.
    func problem(of film: OpenFilm) -> String? {
        if film.fileMissing { return "Datei fehlt" }
        guard let path = film.applied?.upscaler, !path.isEmpty else { return "Kein Upscaler: nichts zu rechnen" }
        if !library.isEmpty, model(matching: path) == nil { return "Modell fehlt" }
        return queueSkips[film.id]
    }

    /// What the list shows at a film's row.
    func state(of film: OpenFilm) -> FilmState {
        if film.isDraft { return .draft(applied: film.applied != nil) }
        if case .running(let fraction) = exports[film.id] { return .exporting(fraction) }
        if let error = film.exportError { return .exportFailed(error) }
        if let problem = problem(of: film) { return .skipped(problem) }
        let done = progress[film.id] ?? 0
        let computing = queueFilmID == film.id
            || (film.id == shownFilmID && archiveWrites && store != nil && !fillHalted && done < 1)
        if computing { return .computing(done) }
        if done >= 1 { return isExported(film) ? .exported : .computed }
        return .waiting
    }

    private func exportSettingsChanged() {
        for (id, state) in exports where !state.isRunning { exports[id] = nil }
        noteProgress()
        queue.reset()
    }

    /// The queue may use the GPU: the film on screen needs no model work (it is a draft, or its range is complete).
    var queueMayRun: Bool {
        guard !quitting, !cacheSuspended, !CacheBudget.isFull else { return false }
        guard !busy, !loadingModel, loadingFilmID == nil, !playFetching, !scrubbing, fillInFlight.isEmpty, !preloading else { return false }
        guard shownFilmID != nil, facts != nil, modelURL != nil, !fillHalted, archiveWrites else { return true }
        guard store != nil else { return false }
        return known.missing(from: inPoint, until: outPoint + 1) == 0
    }

    func libraryModel(path: String) -> LibraryModel? { model(matching: path) }

    func cancelExport() {
        exporter.cancel()
    }

    // MARK: Pipeline

    /// Pipeline panel and scripts: whether the time plan is applied. Off shows the file
    /// as it is and keeps the plan. On follows it, and measures the film when needed.
    func setTiming(_ mode: TimingMode) {
        guard mode != preprocess.timing else { return }
        preprocess.timing = mode
        Log.model.info("Zeitstruktur \(mode.rawValue, privacy: .public)")
        savePreprocess()
        applyTiming()
    }

    /// "Automatisch einstellen": measure once (or reuse the cache), apply every clear stretch,
    /// leave the rest original, and turn the plan on. Model and color stay as they are.
    func detectTiming() {
        if preprocess.timing != .on {
            preprocess.timing = .on
            savePreprocess()
        }
        Log.model.info("Zeitstruktur automatisch einstellen")
        applyTiming()
    }

    /// `off`, `on` or `auto` (auto measures and turns the plan on). Returns a message when the name is unknown.
    func setTiming(named name: String) -> String? {
        switch name.lowercased() {
        case "off", "aus", "none":
            setTiming(.off)
            return nil
        case "on", "an":
            setTiming(.on)
            return nil
        case "auto", "automatisch":
            detectTiming()
            return nil
        default:
            return "Zeitstruktur ist off, on oder auto."
        }
    }

    /// Detail sheet: show the film at a source frame.
    func showSourceFrame(_ source: Int) {
        guard let facts, facts.count > 0 else { return }
        let frame = frameMap?.index(forSource: source) ?? source
        scrub(min(max(frame * fields, 0), facts.count - 1))
    }

    /// The source frame behind the frame on screen, for the detail sheet.
    var currentSourceFrame: Int {
        let frame = max(index, 0) / fields
        guard let frameMap, frameMap.count > 0 else { return frame }
        return frameMap.raw[min(frame, frameMap.count - 1)]
    }

    private func savePreprocess() {
        guard let id = shownFilmID else { return }
        let config = preprocess
        do {
            try FilmLibrary.mutate { FilmLibrary.remember(id, preprocess: config, in: &$0) }
        } catch {
            Log.fill.error("Filmliste nicht geschrieben: \(error.localizedDescription, privacy: .public)")
        }
        reloadFilms()
    }

    /// Bring the film in line with `preprocess`: off keeps the plan and shows the file,
    /// on follows the plan, measuring when the cache is missing.
    private func applyTiming() {
        cancelTimeScan()
        decimateNote = ""
        guard let facts, let id = shownFilmID else { return }
        let features = TimeAnalysis.cached(filmID: id, count: facts.sourceCount)
        if let features {
            let planned = planTime(features, id: id)
            decimateNote = planned.note
            switchMap(preprocess.plansTime ? planned.map : nil)
            return
        }
        if !preprocess.plansTime {
            switchMap(nil)
            return
        }
        startTimeScan(url: facts.url, id: id)
    }

    /// Solve the plan. Only accepted plans become a map.
    private func planTime(_ features: TimeFeatures, id: String) -> (map: TimeMap?, note: String) {
        let plan = TimePlanner.solve(features, fps: features.fps)
        timePlan = plan
        do {
            try TimePlanner.store(plan, filmID: id)
        } catch {
            Log.model.error("Zeitplan nicht gespeichert: \(error.localizedDescription, privacy: .public)")
        }
        Log.model.info("Zeitplan \(plan.hash, privacy: .public): \(plan.note, privacy: .public)")
        guard plan.accepted else {
            return (nil, plan.note)
        }
        return (TimePlanner.map(plan), plan.note)
    }

    /// One line for the panel and for scripts, for example "30 → 25 fps · 44847 Bilder".
    var pipelineSummary: String {
        guard let facts else { return "" }
        if let decimateProgress {
            return "misst Zeitstruktur … \(Int((decimateProgress * 100).rounded())) %"
        }
        let rate = { (fps: Double) in fps.formatted(.number.precision(.fractionLength(0...3))) }
        var text = facts.cycle == nil && facts.fps == facts.sourceFps
            ? "\(rate(facts.fps)) fps · \(facts.count) Bilder"
            : "\(rate(facts.sourceFps)) → \(rate(facts.fps)) fps · \(facts.count) Bilder"
        if !decimateNote.isEmpty { text += " · \(decimateNote)" }
        return text
    }

    private func cancelTimeScan() {
        decimateToken += 1
        decimateCancel?.withLock { $0 = true }
        decimateCancel = nil
        decimateProgress = nil
    }

    /// Measure the time structure on background threads. The film stays as it is until it is done.
    private func startTimeScan(url: URL, id: String) {
        cancelTimeScan()
        let token = decimateToken
        let cancel = OSAllocatedUnfairLock(initialState: false)
        decimateCancel = cancel
        decimateProgress = 0
        lastTimeScanPercent = 0
        decimateNote = ""
        Log.model.info("Zeitstruktur-Messung startet \(url.lastPathComponent, privacy: .public)")
        let report: @Sendable (Double) -> Void = { fraction in
            Task { @MainActor in self.noteTimeScanProgress(fraction, token: token) }
        }
        Task.detached(priority: .utility) { [weak self] in
            let started = CFAbsoluteTimeGetCurrent()
            let result = Result {
                try TimeAnalysis.scan(url: url, progress: report, cancelled: { cancel.withLock { $0 } })
            }
            if case .success(let features) = result {
                try? TimeAnalysis.store(features, filmID: id)
                let seconds = String(format: "%.1f s", CFAbsoluteTimeGetCurrent() - started)
                Log.model.info("Zeitstruktur \(features.count, privacy: .public) Bilder in \(seconds, privacy: .public)")
            }
            await self?.finishTimeScan(result, token: token, id: id)
        }
    }

    private func finishTimeScan(_ result: Result<TimeFeatures, Error>, token: Int, id: String) {
        guard token == decimateToken, shownFilmID == id else { return }
        decimateCancel = nil
        decimateProgress = nil
        switch result {
        case .success(let features):
            let planned = planTime(features, id: id)
            decimateNote = planned.note
            switchMap(preprocess.plansTime ? planned.map : nil)
        case .failure(let error):
            if error is CancellationError { return }
            decimateNote = "Messung fehlgeschlagen: \(error.localizedDescription)"
            Log.model.error("Zeitstruktur-Messung: \(error.localizedDescription, privacy: .public)")
        }
    }

    private func noteTimeScanProgress(_ fraction: Double, token: Int) {
        guard token == decimateToken, decimateProgress != nil else { return }
        let percent = Int((fraction * 100).rounded())
        guard percent != lastTimeScanPercent, allowUITick(.timeScan) || percent >= 100 else { return }
        lastTimeScanPercent = percent
        decimateProgress = fraction
    }

    /// New preprocessing or pictures per frame (`fields`, nil keeps it). The frame on screen stays.
    private func switchMap(_ map: FrameMap?, fields next: Int? = nil) {
        let nextFields = next ?? fields
        guard map != frameMap || nextFields != fields, facts != nil, let id = shownFilmID else { return }
        let sourceFrame = currentSourceFrame
        let part = min(max(index, 0) % fields, nextFields - 1)
        releaseArchive()
        frameMap = map
        fields = nextFields
        busy = true
        engine.applyMap(map, fields: nextFields) { [weak self] result in
            Task { @MainActor in
                guard let self, self.shownFilmID == id else { return }
                self.busy = false
                switch result {
                case .success(let facts):
                    if facts.cycle == nil { self.frameMap = nil }
                    self.facts = facts
                    self.originals = Originals(url: facts.url, map: self.frameMap, fields: self.fields)
                    self.frameCount = facts.count
                    let frame = self.frameMap?.index(forSource: sourceFrame) ?? sourceFrame
                    self.index = min(frame * self.fields + part, max(facts.count - 1, 0))
                    self.applyRange()
                    self.known = Coverage(count: facts.count)
                    self.flushCoverage()
                    self.status = "\(facts.width)×\(facts.height) · \(facts.count) Bilder"
                    self.rememberShownFacts(facts, id: id)
                    Log.model.info("Film \(facts.count, privacy: .public) Bilder · \(facts.fps, privacy: .public) fps")
                    self.showCurrent()
                case .failure(let error):
                    self.failure = error.localizedDescription
                    self.status = self.failure!
                }
            }
        }
    }

    /// Apple's auto-enhance on the frame on screen: the upscale from the cache, or the original
    /// frame when the upscale is not stored yet. The values land in the panel and stay editable.
    func autoGrade() {
        guard let facts, frameCount > 0, !estimatingGrade else { return }
        estimatingGrade = true
        let url = facts.url
        let map = frameMap
        let fields = fields
        let id = shownFilmID
        let frame = min(max(index, 0), frameCount - 1)
        let cached = pictures().flatMap { $0.contains(frame) ? $0 : nil }
        Task.detached(priority: .userInitiated) { [weak self] in
            let result = Result { () throws -> ColorGrade in
                let buffer: CVPixelBuffer
                if let cached {
                    buffer = try cached.image(at: frame)
                } else {
                    let decoded = try Film.open(url, map: map, fields: fields).decode(at: frame)
                    buffer = try ColorTransfer.tagged(decoded.rgb, width: decoded.width, height: decoded.height)
                }
                return ColorGrade.auto(for: ColorGrade.image(buffer))
            }
            await self?.finishAutoGrade(result, id: id, frame: frame, cached: cached != nil)
        }
    }

    private func finishAutoGrade(_ result: Result<ColorGrade, Error>, id: String?, frame: Int, cached: Bool) {
        estimatingGrade = false
        guard shownFilmID == id else { return }
        switch result {
        case .success(let proposed):
            grade = proposed
            Log.model.info("Auto-Farbe Bild \(frame + 1, privacy: .public) (\(cached ? "Cache" : "Original", privacy: .public)): \(Self.describe(proposed), privacy: .public)")
        case .failure(let error):
            failure = error.localizedDescription
            status = failure!
        }
    }

    func resetGrade() {
        grade = .neutral
    }

    /// The grade for scripts, for example
    /// "curve 0,0 0.25,0.25 0.5,0.5 0.75,0.75 1,1 shadows 0 highlights 0 vibrance 0 warmth 0 tint 0".
    var scriptGrade: String {
        Self.describe(grade)
    }

    nonisolated static func describe(_ grade: ColorGrade) -> String {
        func number(_ value: Double) -> String {
            let text = String(format: "%.9g", value)
            return text == "-0" ? "0" : text
        }
        var parts = ["curve " + grade.curve.map { "\(number($0.x)),\(number($0.y))" }.joined(separator: " ")]
        parts.append("shadows \(number(grade.shadows))")
        parts.append("highlights \(number(grade.highlightCorrection))")
        parts.append("vibrance \(number(grade.vibrance))")
        parts.append("warmth \(number(grade.warmth))")
        parts.append("tint \(number(grade.tint))")
        if abs(grade.faceStrength - 1) > 1e-9 { parts.append("strength \(number(grade.faceStrength))") }
        if abs(grade.faceWarmth - 0.5) > 1e-9 { parts.append("facewarmth \(number(grade.faceWarmth))") }
        if abs(grade.radius) > 1e-9 { parts.append("radius \(number(grade.radius))") }
        if !grade.extrapolate { parts.append("extrapolate 0") }
        return parts.joined(separator: " ")
    }

    /// Text as in `scriptGrade`, `neutral`, or `auto`. Names left out stay neutral.
    /// Returns a message when the text does not parse.
    func setGrade(text: String) -> String? {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        switch trimmed {
        case "neutral", "":
            resetGrade()
            return nil
        case "auto":
            autoGrade()
            return nil
        default:
            guard let parsed = Self.parseGrade(trimmed) else {
                return "Farbe ist „curve x,y ×5 shadows … highlights … vibrance … warmth … tint …“, neutral oder auto."
            }
            grade = parsed
            return nil
        }
    }

    nonisolated static func parseGrade(_ text: String) -> ColorGrade? {
        func clamp(_ value: Double, _ range: ClosedRange<Double>) -> Double {
            min(max(value, range.lowerBound), range.upperBound)
        }
        let words = text.split(whereSeparator: { $0 == " " || $0 == "\t" || $0 == "\n" }).map(String.init)
        var grade = ColorGrade.neutral
        var at = 0
        func value() -> Double? {
            guard at < words.count, let number = Double(words[at]), number.isFinite else { return nil }
            at += 1
            return number
        }
        while at < words.count {
            let name = words[at]
            at += 1
            switch name {
            case "curve":
                var points: [CurvePoint] = []
                while points.count < 5, at < words.count {
                    let pair = words[at].split(separator: ",").compactMap { Double($0) }
                    guard pair.count == 2, pair.allSatisfy(\.isFinite) else { return nil }
                    points.append(CurvePoint(x: clamp(pair[0], 0...1), y: clamp(pair[1], 0...1)))
                    at += 1
                }
                guard points.count == 5, zip(points, points.dropFirst()).allSatisfy({ $0.x < $1.x }) else { return nil }
                grade.curve = points
            case "shadows": guard let v = value() else { return nil }; grade.shadows = clamp(v, ColorGrade.shadowRange)
            case "highlights": guard let v = value() else { return nil }; grade.highlightCorrection = clamp(v, ColorGrade.highlightRange)
            case "vibrance": guard let v = value() else { return nil }; grade.vibrance = clamp(v, ColorGrade.vibranceRange)
            case "warmth": guard let v = value() else { return nil }; grade.faceI = clamp(ColorGrade.neutralI - v, -0.5...0.5)
            case "tint": guard let v = value() else { return nil }; grade.faceQ = clamp(ColorGrade.neutralQ - v, -0.5...0.5)
            case "strength": guard let v = value() else { return nil }; grade.faceStrength = clamp(v, 0...2)
            case "facewarmth": guard let v = value() else { return nil }; grade.faceWarmth = clamp(v, 0...1)
            case "radius": guard let v = value() else { return nil }; grade.radius = clamp(v, 0...10)
            case "extrapolate": guard let v = value() else { return nil }; grade.extrapolate = v != 0
            default: return nil
            }
        }
        return grade
    }

    /// Slider drags change the grade many times a second; the film list is written once they rest.
    private func saveGradeSoon() {
        gradeSave?.cancel()
        guard let id = shownFilmID else { return }
        let value = grade
        gradeSave = Task { @MainActor [weak self] in
            try? await Task.sleep(for: .milliseconds(400))
            guard !Task.isCancelled, let self else { return }
            do {
                try FilmLibrary.mutate { FilmLibrary.remember(id, grade: value, in: &$0) }
            } catch {
                Log.fill.error("Filmliste nicht geschrieben: \(error.localizedDescription, privacy: .public)")
            }
            self.reloadFilms()
        }
    }
}

import SwiftUI

struct ExportAccessory: View {
    @ObservedObject var session: Session

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Picker("Codec", selection: $session.codec) {
                ForEach(Codec.allCases) { codec in
                    Text(codec.title).tag(codec)
                }
            }
            .pickerStyle(.radioGroup)
            Text("Bilder \(session.inPoint + 1)–\(session.outPoint + 1)")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .padding(8)
        .frame(width: 240)
    }
}

/// Where a film stands, for its row in the list.
enum FilmState: Equatable {
    /// Settings not applied. `applied` says whether there are applied ones to go back to.
    case draft(applied: Bool)
    case waiting
    case computing(Double)
    case computed
    case exporting(Double)
    case exported
    case exportFailed(String)
    case skipped(String)
}

/// Where the export of one film stands.
enum ExportState: Equatable {
    case running(Double)
    case done(String)
    case failed(String)

    var isRunning: Bool {
        if case .running = self { return true }
        return false
    }

    var isDone: Bool {
        if case .done = self { return true }
        return false
    }
}
