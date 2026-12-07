import AppKit

/// AppleScript access to the open session. The picture stays with the slider:
/// seek, play and pause are the same actions as the controls in the window.
final class AppDelegate: NSObject, NSApplicationDelegate {
    func application(_ application: NSApplication, delegateHandlesKey key: String) -> Bool {
        Self.keys.contains(key)
    }

    /// The model queue may be inside an MLX evaluation. `exit` runs the C++ destructors of MLX and
    /// Metal while that thread still uses them, which crashed on quit. So the app waits until the
    /// engines are idle, a few seconds at most, before it goes.
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        MainActor.assumeIsolated {
            guard let session = Session.current else { return .terminateNow }
            session.prepareToQuit {
                NSApp.reply(toApplicationShouldTerminate: true)
            }
            return .terminateLater
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        MainActor.assumeIsolated { Session.current?.flushStore() }
    }

    @objc var scriptFrame: Int {
        get {
            MainActor.assumeIsolated {
                guard let session = Session.current, session.frameCount > 0 else { return 0 }
                return session.index + 1
            }
        }
        set { MainActor.assumeIsolated { Session.current?.seekToBild(newValue) } }
    }

    @objc var scriptFrameCount: Int {
        MainActor.assumeIsolated { Session.current?.frameCount ?? 0 }
    }

    @objc var scriptPlaying: Bool {
        get { MainActor.assumeIsolated { Session.current?.playing ?? false } }
        set {
            MainActor.assumeIsolated {
                guard let session = Session.current else { return }
                if newValue { session.play() } else { session.pause() }
            }
        }
    }

    @objc var scriptShowingOriginal: Bool {
        get { MainActor.assumeIsolated { Session.current?.screenSource == .original } }
        set { MainActor.assumeIsolated { Self.show(.original, newValue) } }
    }

    @objc var scriptShowingComparison: Bool {
        get { MainActor.assumeIsolated { Session.current?.screenSource == .comparison } }
        set { MainActor.assumeIsolated { Self.show(.comparison, newValue) } }
    }

    @objc var scriptComparisonComputing: Bool {
        MainActor.assumeIsolated {
            guard let session = Session.current else { return false }
            return session.comparisonComputing != nil || session.comparisonLoading
        }
    }

    @objc var scriptComparisonCached: Bool {
        MainActor.assumeIsolated { Session.current?.comparisonCached ?? false }
    }

    @objc var scriptComparisonModel: String {
        get { MainActor.assumeIsolated { Session.current?.scriptComparisonName ?? "" } }
        set {
            MainActor.assumeIsolated {
                guard let problem = Session.current?.chooseComparison(named: newValue) else { return }
                NSScriptCommand.current()?.scriptErrorNumber = errAENoSuchObject
                NSScriptCommand.current()?.scriptErrorString = problem
            }
        }
    }

    @objc var scriptMainPane: String {
        get { MainActor.assumeIsolated { Session.current?.mainPane.rawValue ?? "" } }
        set {
            MainActor.assumeIsolated {
                guard let pane = MainPane(rawValue: newValue.lowercased()) else {
                    NSScriptCommand.current()?.scriptErrorNumber = errAECoercionFail
                    NSScriptCommand.current()?.scriptErrorString = "films oder models"
                    return
                }
                Session.current?.mainPane = pane
            }
        }
    }

    @objc var scriptTrainerPath: String {
        TrainLauncher.binaryURL()?.path ?? ""
    }

    /// Turning one source off returns to the upscale only when that source is on screen.
    @MainActor
    private static func show(_ source: ScreenSource, _ on: Bool) {
        guard let session = Session.current else { return }
        if on {
            session.showSource(source)
        } else if session.wantedSource == source {
            session.showSource(session.primarySource)
        }
    }

    @objc var scriptFillEnabled: Bool {
        get { MainActor.assumeIsolated { Session.current?.fillCache ?? false } }
        set { MainActor.assumeIsolated { Session.current?.fillCache = newValue } }
    }

    /// The film on screen has settings that were not applied.
    @objc var scriptDraft: Bool {
        MainActor.assumeIsolated { Session.current?.shownIsDraft ?? true }
    }

    /// Magnification of the picture, 1 is 100 %. Writing it moves the zoom slider.
    @objc var scriptZoom: Double {
        get { MainActor.assumeIsolated { Double(Session.current?.magnification ?? 1) } }
        set {
            MainActor.assumeIsolated {
                guard let session = Session.current, session.frameCount > 0 else { return }
                session.setSliderZoom(ZoomScale.position(for: CGFloat(newValue)))
            }
        }
    }

    @objc var scriptSharpness: Double {
        get { MainActor.assumeIsolated { Double(Session.current?.controls[.sharpness] ?? 0) } }
        set { MainActor.assumeIsolated { Session.current?.changeControl(.sharpness, Float(newValue)) } }
    }

    @objc var scriptShape: Double {
        get { MainActor.assumeIsolated { Double(Session.current?.controls[.shape] ?? 0) } }
        set { MainActor.assumeIsolated { Session.current?.changeControl(.shape, Float(newValue)) } }
    }

    @objc var scriptBoost: Double {
        get { MainActor.assumeIsolated { Double(Session.current?.controls[.boost] ?? 0) } }
        set { MainActor.assumeIsolated { Session.current?.changeControl(.boost, Float(newValue)) } }
    }

    @objc var scriptStatus: String {
        MainActor.assumeIsolated { Session.current?.status ?? "" }
    }

    @objc var scriptFillError: String {
        MainActor.assumeIsolated { Session.current?.backgroundFillError ?? "" }
    }

    @objc var scriptCachedFrames: Int {
        MainActor.assumeIsolated { Session.current?.cachedCount ?? 0 }
    }

    @objc var scriptFilling: Int {
        MainActor.assumeIsolated { Session.current?.fillingBild ?? 0 }
    }

    @objc var scriptScaleRate: Double {
        MainActor.assumeIsolated { Session.current?.scaledPerSecond ?? 0 }
    }

    @objc var scriptShownRate: Double {
        MainActor.assumeIsolated { Session.current?.shownMeasure.rate ?? 0 }
    }

    @objc var scriptShownGaps: String {
        MainActor.assumeIsolated { Session.current?.shownMeasure.gaps ?? "keine" }
    }

    @objc var scriptClockRate: Double {
        MainActor.assumeIsolated { Session.current?.clockRate ?? 0 }
    }

    @objc var scriptModel: String {
        get { MainActor.assumeIsolated { Session.current?.scriptModelName ?? "" } }
        set {
            MainActor.assumeIsolated {
                guard let problem = Session.current?.chooseModel(named: newValue) else { return }
                NSScriptCommand.current()?.scriptErrorNumber = errAENoSuchObject
                NSScriptCommand.current()?.scriptErrorString = problem
            }
        }
    }

    @objc var scriptModels: [String] {
        MainActor.assumeIsolated { Session.current?.scriptModelNames ?? [] }
    }

    @objc var scriptCodec: String {
        get { MainActor.assumeIsolated { Session.current?.codec.rawValue ?? "hevc" } }
        set {
            MainActor.assumeIsolated {
                guard let problem = Session.current?.setCodec(named: newValue) else { return }
                NSScriptCommand.current()?.scriptErrorNumber = errAECoercionFail
                NSScriptCommand.current()?.scriptErrorString = problem
            }
        }
    }

    @objc var scriptSourceCodec: String {
        get { MainActor.assumeIsolated { Session.current?.codecChoice.rawValue ?? "auto" } }
        set {
            MainActor.assumeIsolated {
                guard let problem = Session.current?.setCodecChoice(named: newValue) else { return }
                NSScriptCommand.current()?.scriptErrorNumber = errAECoercionFail
                NSScriptCommand.current()?.scriptErrorString = problem
            }
        }
    }

    @objc var scriptActiveCodec: String {
        MainActor.assumeIsolated { Session.current?.activeCodec?.rawValue ?? "" }
    }

    @objc var scriptTiming: String {
        get { MainActor.assumeIsolated { Session.current?.preprocess.timing.rawValue ?? "off" } }
        set {
            MainActor.assumeIsolated {
                guard let problem = Session.current?.setTiming(named: newValue) else { return }
                NSScriptCommand.current()?.scriptErrorNumber = errAECoercionFail
                NSScriptCommand.current()?.scriptErrorString = problem
            }
        }
    }

    @objc var scriptColorGrade: String {
        get { MainActor.assumeIsolated { Session.current?.scriptGrade ?? "" } }
        set {
            MainActor.assumeIsolated {
                guard let problem = Session.current?.setGrade(text: newValue) else { return }
                NSScriptCommand.current()?.scriptErrorNumber = errAECoercionFail
                NSScriptCommand.current()?.scriptErrorString = problem
            }
        }
    }

    /// The pipeline panel on the right. The window follows the stored choice.
    @objc var scriptPipelineShown: Bool {
        get { UserDefaults.standard.object(forKey: "showPipeline") as? Bool ?? true }
        set { UserDefaults.standard.set(newValue, forKey: "showPipeline") }
    }

    @objc var scriptPipeline: String {
        MainActor.assumeIsolated { Session.current?.pipelineSummary ?? "" }
    }

    @objc var scriptInPoint: Int {
        get {
            MainActor.assumeIsolated {
                guard let session = Session.current, session.frameCount > 0 else { return 0 }
                return session.inPoint + 1
            }
        }
        set { MainActor.assumeIsolated { Session.current?.setInBild(newValue) } }
    }

    @objc var scriptOutPoint: Int {
        get {
            MainActor.assumeIsolated {
                guard let session = Session.current, session.frameCount > 0 else { return 0 }
                return session.outPoint + 1
            }
        }
        set { MainActor.assumeIsolated { Session.current?.setOutBild(newValue) } }
    }

    /// "erstes-letztes", numbers from 1. Empty is the whole film; setting it empty clears the range.
    @objc var scriptRange: String {
        get { MainActor.assumeIsolated { Session.current?.scriptRange ?? "" } }
        set {
            MainActor.assumeIsolated {
                guard let problem = Session.current?.setRange(text: newValue) else { return }
                NSScriptCommand.current()?.scriptErrorNumber = errAECoercionFail
                NSScriptCommand.current()?.scriptErrorString = problem
            }
        }
    }

    /// Folder of the automatic export. Empty switches it off.
    @objc var scriptExportFolder: String {
        get { ExportSettings.folder?.path ?? "" }
        set {
            let path = (newValue as NSString).expandingTildeInPath
            if path.isEmpty {
                ExportSettings.folder = nil
                return
            }
            var directory: ObjCBool = false
            guard FileManager.default.fileExists(atPath: path, isDirectory: &directory), directory.boolValue else {
                NSScriptCommand.current()?.scriptErrorNumber = errAENoSuchObject
                NSScriptCommand.current()?.scriptErrorString = "Der Ordner fehlt."
                return
            }
            ExportSettings.folder = URL(fileURLWithPath: path, isDirectory: true)
        }
    }

    @objc var scriptQueueFilm: String {
        MainActor.assumeIsolated { Session.current?.queueFilmID ?? "" }
    }

    @objc var scriptExporting: Bool {
        MainActor.assumeIsolated { Session.current?.exporting ?? false }
    }

    @objc var scriptCurrentFilm: String {
        get { MainActor.assumeIsolated { Session.current?.scriptCurrentFilmID ?? "" } }
        set {
            MainActor.assumeIsolated {
                guard let problem = Session.current?.showFilm(id: newValue) else { return }
                NSScriptCommand.current()?.scriptErrorNumber = errAENoSuchObject
                NSScriptCommand.current()?.scriptErrorString = problem
            }
        }
    }

    @objc var scriptFilms: [WhoodeoFilm] {
        MainActor.assumeIsolated {
            guard let session = Session.current else { return [] }
            return session.scriptFilmRecords().map {
                WhoodeoFilm(film: $0, progress: session.progress[$0.id], export: session.exports[$0.id], state: session.state(of: $0))
            }
        }
    }

    func application(_ application: NSApplication, open urls: [URL]) {
        MainActor.assumeIsolated {
            if let session = Session.current {
                _ = session.openFilms(urls)
            } else {
                Self.pendingFilms.append(contentsOf: urls)
            }
        }
    }

    static var pendingFilms: [URL] = []

    private static let keys: Set<String> = [
        "scriptFrame", "scriptFrameCount", "scriptPlaying", "scriptShowingOriginal", "scriptFillEnabled", "scriptDraft", "scriptZoom",
        "scriptShowingComparison", "scriptComparisonComputing", "scriptComparisonCached", "scriptComparisonModel",
        "scriptSharpness", "scriptShape", "scriptBoost", "scriptStatus", "scriptFillError", "scriptCachedFrames", "scriptFilling",
        "scriptScaleRate", "scriptShownRate", "scriptShownGaps", "scriptClockRate",
        "scriptModel", "scriptModels",
        "scriptCodec", "scriptSourceCodec", "scriptActiveCodec", "scriptTiming", "scriptPipeline", "scriptPipelineShown", "scriptColorGrade", "scriptInPoint", "scriptOutPoint", "scriptRange", "scriptExportFolder", "scriptQueueFilm", "scriptExporting",
        "scriptCurrentFilm", "scriptFilms", "scriptMainPane", "scriptTrainerPath",
    ]
}

/// One list entry for AppleScript. The object specifier is the digest, not the row position.
@objc(WhoodeoFilm)
final class WhoodeoFilm: NSObject {
    @objc let scriptID: String
    @objc let scriptPath: String
    @objc let scriptName: String
    @objc let scriptWidth: Int
    @objc let scriptHeight: Int
    @objc let scriptFrameCount: Int
    @objc let scriptProgress: Double
    @objc let scriptExportState: String
    @objc let scriptState: String

    nonisolated init(film: OpenFilm, progress: Double?, export: ExportState?, state: FilmState) {
        scriptID = film.id
        scriptPath = film.path
        scriptName = film.name
        scriptWidth = film.width
        scriptHeight = film.height
        scriptFrameCount = film.frames
        scriptProgress = progress ?? -1
        switch export {
        case .running(let fraction): scriptExportState = "läuft \(Int(fraction * 100)) %"
        case .done(let name): scriptExportState = "fertig \(name)"
        case .failed(let text): scriptExportState = "Fehler: \(text)"
        case nil: scriptExportState = ""
        }
        switch state {
        case .draft: scriptState = "Entwurf"
        case .waiting: scriptState = "wartet"
        case .computing: scriptState = "rechnet"
        case .computed: scriptState = "fertig"
        case .exporting: scriptState = "exportiert gerade"
        case .exported: scriptState = "exportiert"
        case .exportFailed(let reason): scriptState = "Export fehlgeschlagen: \(reason)"
        case .skipped(let reason): scriptState = "übersprungen: \(reason)"
        }
    }

    override var objectSpecifier: NSScriptObjectSpecifier? {
        guard let description = NSApp.classDescription as? NSScriptClassDescription else { return nil }
        return NSUniqueIDSpecifier(
            containerClassDescription: description,
            containerSpecifier: nil,
            key: "scriptFilms",
            uniqueID: scriptID
        )
    }
}

private func scriptText(_ command: NSScriptCommand) -> String? {
    if let text = command.directParameter as? String { return text }
    if let url = command.directParameter as? URL { return url.path }
    if let url = command.directParameter as? NSURL { return url.path }
    return nil
}

@objc(WhoodeoPlayCommand)
final class WhoodeoPlayCommand: NSScriptCommand {
    override func performDefaultImplementation() -> Any? {
        MainActor.assumeIsolated { Session.current?.play() }
        return nil
    }
}

@objc(WhoodeoPauseCommand)
final class WhoodeoPauseCommand: NSScriptCommand {
    override func performDefaultImplementation() -> Any? {
        MainActor.assumeIsolated { Session.current?.pause() }
        return nil
    }
}

@objc(WhoodeoSeekCommand)
final class WhoodeoSeekCommand: NSScriptCommand {
    override func performDefaultImplementation() -> Any? {
        let bild: Int?
        if let value = directParameter as? Int {
            bild = value
        } else if let number = directParameter as? NSNumber {
            bild = number.intValue
        } else {
            bild = nil
        }
        guard let bild else {
            scriptErrorNumber = errAECoercionFail
            return nil
        }
        MainActor.assumeIsolated { Session.current?.seekToBild(bild) }
        return nil
    }
}

@objc(WhoodeoAddFilmCommand)
final class WhoodeoAddFilmCommand: NSScriptCommand {
    override func performDefaultImplementation() -> Any? {
        guard let path = scriptText(self) else {
            scriptErrorNumber = errAECoercionFail
            return nil
        }
        var result: String?
        var problem: String?
        MainActor.assumeIsolated {
            guard let session = Session.current else {
                problem = "Whoodeo ist nicht bereit."
                return
            }
            if let id = session.addFilm(at: path) {
                result = id
            } else {
                problem = session.failure ?? "Der Film wurde nicht aufgenommen."
            }
        }
        if let problem {
            scriptErrorNumber = errAENoSuchObject
            scriptErrorString = problem
            return nil
        }
        return result
    }
}

@objc(WhoodeoRemoveFilmCommand)
final class WhoodeoRemoveFilmCommand: NSScriptCommand {
    override func performDefaultImplementation() -> Any? {
        guard let id = scriptText(self) else {
            scriptErrorNumber = errAECoercionFail
            return nil
        }
        var problem: String?
        MainActor.assumeIsolated {
            problem = Session.current?.removeFilm(id: id)
        }
        if let problem {
            scriptErrorNumber = errAENoSuchObject
            scriptErrorString = problem
        }
        return nil
    }
}

@objc(WhoodeoExportCommand)
final class WhoodeoExportCommand: NSScriptCommand {
    override func performDefaultImplementation() -> Any? {
        let path: String?
        if let text = directParameter as? String {
            path = text
        } else if let url = directParameter as? URL {
            path = url.path
        } else if let url = directParameter as? NSURL {
            path = url.path
        } else {
            path = nil
        }
        guard let path else {
            scriptErrorNumber = errAECoercionFail
            return nil
        }
        var problem: String?
        MainActor.assumeIsolated {
            problem = Session.current?.exportFilm(to: path)
        }
        if let problem {
            scriptErrorNumber = errAEEventFailed
            scriptErrorString = problem
        }
        return nil
    }
}

/// `start training "start --steps 100"`: same detached launch and train.log as the start sheet.
@objc(WhoodeoStartTrainingCommand)
final class WhoodeoStartTrainingCommand: NSScriptCommand {
    override func performDefaultImplementation() -> Any? {
        guard let line = scriptText(self) else {
            scriptErrorNumber = errAECoercionFail
            return nil
        }
        var args = line.split(whereSeparator: { $0 == " " || $0 == "\n" || $0 == "\t" }).map(String.init)
        let runName: String
        switch args.first {
        case "start":
            if let index = args.firstIndex(of: "--name"), index + 1 < args.count {
                runName = args[index + 1]
            } else {
                runName = TrainConfig.automaticName()
                args.insert(contentsOf: ["--name", runName], at: 1)
            }
        case "resume":
            guard args.count >= 2, let run = try? WhoodeoDB.shared?.run(idOrName: args[1]) else {
                scriptErrorNumber = errAENoSuchObject
                scriptErrorString = "resume braucht eine vorhandene Lauf-ID oder einen Namen"
                return nil
            }
            runName = run.name
        default:
            scriptErrorNumber = errAEParamMissed
            scriptErrorString = "Argumente müssen mit start oder resume beginnen"
            return nil
        }
        do {
            try TrainLauncher.launch(arguments: args, runName: runName) { _, _ in }
        } catch {
            scriptErrorNumber = errAEEventFailed
            scriptErrorString = error.localizedDescription
            return nil
        }
        return runName
    }
}

/// `apply settings`: like the button „Anwenden“ for the film on screen.
@objc(WhoodeoApplyCommand)
final class WhoodeoApplyCommand: NSScriptCommand {
    override func performDefaultImplementation() -> Any? {
        var problem: String?
        MainActor.assumeIsolated { problem = Session.current?.applySettings() }
        if let problem {
            scriptErrorNumber = errAEEventFailed
            scriptErrorString = problem
        }
        return nil
    }
}

/// `discard settings`: like the button „Verwerfen“ for the film on screen.
@objc(WhoodeoDiscardCommand)
final class WhoodeoDiscardCommand: NSScriptCommand {
    override func performDefaultImplementation() -> Any? {
        var problem: String?
        MainActor.assumeIsolated { problem = Session.current?.discardSettings() }
        if let problem {
            scriptErrorNumber = errAEEventFailed
            scriptErrorString = problem
        }
        return nil
    }
}

/// `move film "<id>" to 1`: the same as a drag in the list.
@objc(WhoodeoMoveFilmCommand)
final class WhoodeoMoveFilmCommand: NSScriptCommand {
    override func performDefaultImplementation() -> Any? {
        guard let id = scriptText(self), let position = (evaluatedArguments?["position"] as? NSNumber)?.intValue else {
            scriptErrorNumber = errAECoercionFail
            return nil
        }
        var problem: String?
        MainActor.assumeIsolated { problem = Session.current?.moveFilm(id: id, to: position) }
        if let problem {
            scriptErrorNumber = errAENoSuchObject
            scriptErrorString = problem
        }
        return nil
    }
}

/// `retry export "<id>"`: like „Erneut exportieren“ in the list.
@objc(WhoodeoRetryExportCommand)
final class WhoodeoRetryExportCommand: NSScriptCommand {
    override func performDefaultImplementation() -> Any? {
        guard let id = scriptText(self) else {
            scriptErrorNumber = errAECoercionFail
            return nil
        }
        MainActor.assumeIsolated { Session.current?.retryExport(id: id) }
        return nil
    }
}
