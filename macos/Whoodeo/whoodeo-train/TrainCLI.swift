import Foundation

@main
enum TrainCLI {
    static func main() {
        var args = Array(CommandLine.arguments.dropFirst())
        do {
            try applyProcessFlags(&args)
            try run(args)
        } catch {
            fputs("whoodeo-train: \(error.localizedDescription)\n", stderr)
            exit(1)
        }
    }

    private static let commands = """
        whoodeo-train — Training und Modelldatenbank (Swift/MLX, nicht das Python-Kommando)

        Befehle:
          start [--name <name>] [Optionen]  neuer Lauf, from scratch oder Fine-Tune mit --from <ckpt-id>
          resume <run-id|name> [Optionen]   Lauf ab dem letzten Checkpoint fortsetzen
          decay [run-id|name] [--decay-steps n]  WSD-Decay im laufenden Training starten
          tree                             Stammbaum der Läufe und Checkpoints
          models                           Modelle, die die App anzeigt
          presets                          Degradations-Presets mit Beschreibung und vorhandener Menge
          checkpoint show|hide <ckpt-id>   Sichtbarkeit in der App umschalten
          checkpoint delete <ckpt-id> --yes Checkpoint und Dateien löschen
          checkpoint now [run-id|name]    Checkpoint im laufenden Training anfordern
          stop [run-id|name]              Lauf nach dem aktuellen Schritt pausieren
          val-preview <ckpt-id> [--val-count <n>]  Val-Bilder für einen Checkpoint schreiben
          lr-find [Optionen]              Lernraten-Sweep, ohne Lauf und ohne Checkpoints
          run delete <run-id|name> --yes   Lauf, seine Checkpoints und Dateien löschen
          status                           wie tree
          help                             diese Hilfe

        start:
          --name <name>      Lauf-Name und Ordner unter Models/, leer = train-YYYYMMDD-HHMMSS
          --label <text>     Anzeigename in der App, leer = vom Eltern-Lauf geerbt bzw. Lauf-Name
          --from <ckpt-id>   Fine-Tune von diesem Checkpoint (neuer Stammbaum-Ast)
          --spynet-lr <x>    absolute SPyNet-Lernrate statt --spynet-lr-scale
          --cache-gb <n>     MLX-Puffercache in GiB [32]; Prozessoption, auch bei resume
          --no-compile       Trainingsschritt ohne MLX-compile (Debugging); Prozessoption

        lr-find:
          --lr-min <x>       untere Lernrate, exponentiell bis --lr-max [1e-6]
          --lr-max <x>       obere Lernrate [1e-2]
          --steps <n>        Schritte des Sweeps [300]
          --from <ckpt-id>   Sweep als Fine-Tune von diesem Checkpoint
          --name <name>      Dateiname unter Application Support/Whoodeo/lr-find/
          --from-csv <pfad>  nur auswerten: CSV eines früheren Sweeps, ohne Training
          Modell, Daten und Loss wie bei start (ohne GAN, ohne Val, ohne Checkpoints).
          Pro Schritt der trainierte Gesamt-Loss, exponentiell geglättet (beta 0.98,
          Bias-Korrektur); Abbruch bei NaN oder geglättet > 4× Minimum.
          Schreibt CSV und ein PNG. Nennt den Divergenzpunkt (erste LR, ab der der
          geglättete Loss dauerhaft über dem frühen Median liegt) und Vorschlag lr/5.

        Bei --schedule wsd bleibt die Lernrate konstant, bis ein Decay startet (halbe Kosinuswelle
        auf 0). --steps 0 oder weggelassen heißt ohne Ende; ein gesetztes --steps ist die Obergrenze,
        an der der Decay so beginnt, dass er genau dort endet. Länge: --decay-steps, sonst 15 % der
        bisher gelaufenen Schritte. whoodeo-train decay (laufender Trainer) oder resume --decay
        (pausierter Lauf) löst den Decay aus; danach schreibt der Trainer einen Checkpoint und endet.

        Architektur-Optionen gelten nur für einen neuen Lauf. Bei --from und resume kommen
        sie aus dem Eltern-Checkpoint bzw. dem Lauf. Alle anderen Optionen gehen auch bei resume.
        Ein Loss-Gewicht 0 schaltet den Term ganz ab (nicht berechnet); sind oklab, ms-ssim und vgg 0,
        entfällt der VAE-Decode im Trainingsschritt. Mindestens ein Gewicht muss größer als 0 sein.
        """

    /// Command overview plus the parameter sections, generated from `TrainParameterSpec`.
    static var usage: String {
        var text = commands + "\n"
        for section in TrainParameterSection.allCases {
            let specs = TrainParameterSpec.specs(in: section)
            let suffix = specs.first?.scope == .newOnly ? " (nur neuer Lauf)" : ""
            text += "\n\(section.title)\(suffix):\n"
            for spec in specs {
                let flag: String
                switch spec.kind {
                case .int: flag = "--\(spec.flag) <n>"
                case .float: flag = "--\(spec.flag) <x>"
                case .bool: flag = "--\(spec.flag) | --no-\(spec.flag)"
                case .choice(let options): flag = "--\(spec.flag) \(options.joined(separator: "|"))"
                case .list: flag = "--\(spec.flag) <a,b>"
                }
                let padded = flag.count < 34 ? flag.padding(toLength: 34, withPad: " ", startingAt: 0) : flag + "  "
                let fallback = spec.defaultText.isEmpty ? "leer" : spec.defaultText
                text += "  \(padded)\(spec.label): \(spec.help) [\(fallback)]\n"
            }
        }
        return text
    }

    /// Reads every `TrainParameterSpec` flag. With `locked`, architecture flags are an error.
    static func applyParameters(_ flags: inout FlagParser, to config: inout TrainConfig, locked: String?) throws {
        for spec in TrainParameterSpec.all {
            var text: String?
            if case .bool = spec.kind {
                if flags.flag(spec.flag) { text = "true" }
                if flags.flag("no-" + spec.flag) { text = "false" }
            } else {
                text = flags.string(spec.flag)
            }
            guard let text else { continue }
            if let locked, spec.scope == .newOnly {
                throw CLIError("--\(spec.flag) gehört zur Architektur und kommt \(locked); nur bei einem neuen Lauf änderbar")
            }
            try spec.write(&config, text)
        }
    }

    /// `--cache-gb` and `--no-compile` are process options, not run parameters. Applied and
    /// stripped here so start, resume and val-preview do not see an unknown flag.
    private static func applyProcessFlags(_ args: inout [String]) throws {
        if let index = args.firstIndex(of: "--no-compile") {
            args.remove(at: index)
            TrainLoop.compileSteps = false
        }
        guard let index = args.firstIndex(of: "--cache-gb") else {
            MLXCache.useTrainLimit()
            return
        }
        guard index + 1 < args.count else {
            throw CLIError("--cache-gb braucht eine ganze Zahl ≥ 1")
        }
        let text = args[index + 1]
        guard let gb = Int(text), gb >= 1 else {
            throw CLIError("--cache-gb braucht eine ganze Zahl ≥ 1")
        }
        args.removeSubrange(index...index + 1)
        MLXCache.trainLimit = gb << 30
        MLXCache.useTrainLimit()
    }

    static func run(_ args: [String]) throws {
        let command = args.first ?? "tree"
        let rest = Array(args.dropFirst())
        if ["start", "resume", "lr-find"].contains(command), rest.contains("--help") || rest.contains("-h") {
            fputs(usage + "\n", stdout)
            return
        }
        switch command {
        case "start":
            try start(rest)
        case "resume":
            try resume(rest)
        case "tree", "status":
            try printTree()
        case "models":
            try printModels()
        case "presets":
            try printPresets()
        case "checkpoint":
            try checkpoint(rest)
        case "stop":
            try stopCommand(rest)
        case "decay":
            try decayCommand(rest)
        case "val-preview":
            try valPreview(rest)
        case "lr-find":
            try lrFind(rest)
        case "audit":
            try TrainAudit.run(rest)
        case "qp-check":
            try TrainQPCheck.run(rest)
        case "run":
            try runCommand(rest)
        case "-h", "--help", "help":
            fputs(usage + "\n", stdout)
        default:
            fputs("unbekanntes Kommando: \(command)\n\(usage)\n", stderr)
            exit(2)
        }
    }

    static func start(_ args: [String]) throws {
        var flags = FlagParser(args)
        let name = flags.string("name") ?? TrainConfig.automaticName()
        let label = flags.string("label")
        let parent = flags.string("from")
        let db = try WhoodeoDB.openDefault()
        try db.reapDeadRuns()
        var config: TrainConfig
        if let parent {
            guard let id = Int(parent) else { throw CLIError("--from braucht eine Checkpoint-ID, nicht „\(parent)“") }
            guard let checkpoint = try db.checkpoint(id: id) else {
                throw CLIError("Eltern-Checkpoint \(id) nicht gefunden")
            }
            guard let run = try db.run(id: checkpoint.runID) else {
                throw CLIError("Lauf \(checkpoint.runID) von Checkpoint \(id) nicht gefunden")
            }
            config = TrainConfig.fineTuneBase(parent: run, checkpointID: id, name: name)
            try applyParameters(&flags, to: &config, locked: "vom Eltern-Checkpoint \(id)")
        } else {
            config = TrainConfig(name: name)
            try applyParameters(&flags, to: &config, locked: nil)
            if config.schedule == "wsd", !flags.wasSet("steps") {
                config.steps = 0
            }
        }
        if let spyLR = flags.float("spynet-lr") {
            config.spynetLrScale = spyLR / config.learningRate
        }
        try flags.finish()
        config.label = label
        if name.isEmpty || name.contains("/") || name.hasPrefix(".") {
            throw CLIError("ungültiger Lauf-Name: „\(name)“")
        }
        if try db.run(idOrName: name) != nil {
            throw CLIError("Lauf „\(name)“ existiert schon; für weitere Schritte: resume \(name)")
        }
        config = try config.validated()
        let result = try TrainLoop.run(db: db, config: config)
        fputs("fertig  run \(result.runID)  status \(result.status)  Schritt \(result.lastStep)\n", stderr)
    }

    static func lrFind(_ args: [String]) throws {
        var flags = FlagParser(args)
        if let csv = flags.string("from-csv") {
            try flags.finish()
            let url = URL(fileURLWithPath: (csv as NSString).expandingTildeInPath)
            try TrainLoop.lrFindFromCSV(url)
            return
        }
        let lrMin = flags.float("lr-min") ?? 1e-6
        let lrMax = flags.float("lr-max") ?? 1e-2
        let steps = flags.int("steps") ?? 300
        let name = flags.string("name")
        let parent = flags.string("from")
        _ = flags.string("label")
        let db = try WhoodeoDB.openDefault()
        var config: TrainConfig
        if let parent {
            guard let id = Int(parent) else { throw CLIError("--from braucht eine Checkpoint-ID, nicht „\(parent)“") }
            guard let checkpoint = try db.checkpoint(id: id) else {
                throw CLIError("Eltern-Checkpoint \(id) nicht gefunden")
            }
            guard let run = try db.run(id: checkpoint.runID) else {
                throw CLIError("Lauf \(checkpoint.runID) von Checkpoint \(id) nicht gefunden")
            }
            config = TrainConfig.fineTuneBase(parent: run, checkpointID: id, name: name ?? "lr-find")
            try applyParameters(&flags, to: &config, locked: "vom Eltern-Checkpoint \(id)")
        } else {
            config = TrainConfig(name: name ?? "lr-find")
            try applyParameters(&flags, to: &config, locked: nil)
        }
        if let spyLR = flags.float("spynet-lr") {
            config.spynetLrScale = spyLR / max(config.learningRate, 1e-12)
        }
        try flags.finish()
        _ = try TrainLoop.lrFind(db: db, config: config, lrMin: lrMin, lrMax: lrMax, steps: steps)
    }

    static func resume(_ args: [String]) throws {
        guard let name = args.first, !name.hasPrefix("--") else {
            throw CLIError("resume braucht zuerst eine Lauf-ID oder einen Namen")
        }
        var flags = FlagParser(Array(args.dropFirst()))
        let db = try WhoodeoDB.openDefault()
        try db.reapDeadRuns()
        guard let run = try db.run(idOrName: name) else {
            throw CLIError("Lauf nicht gefunden: \(name)")
        }
        var config = TrainConfig(run: run)
        let startDecay = flags.flag("decay")
        try applyParameters(&flags, to: &config, locked: "aus dem Lauf \(run.name)")
        if let spyLR = flags.float("spynet-lr") {
            config.spynetLrScale = spyLR / config.learningRate
        }
        try flags.finish()
        config = try config.validated()
        if startDecay {
            if config.schedule != "wsd" {
                throw CLIError("resume --decay gibt es nur bei --schedule wsd")
            }
            if config.decayStart > 0 {
                throw CLIError("Lauf \(run.name) klingt bereits aus")
            }
            guard let last = try db.latestCheckpoint(runID: run.id) else {
                throw CLIError("Lauf \(run.name) hat keinen Checkpoint zum Fortsetzen")
            }
            config.beginDecay(after: last.step, requested: config.decaySteps)
        }
        let result = try TrainLoop.run(db: db, config: config, resumeID: run.id)
        fputs("fertig  run \(result.runID)  status \(result.status)  Schritt \(result.lastStep)\n", stderr)
    }

    static func config(from run: RunRecord) throws -> TrainConfig {
        TrainConfig(run: run)
    }

    static func checkpoint(_ args: [String]) throws {
        guard let action = args.first else {
            throw CLIError("checkpoint show|hide|delete <ckpt-id>  oder  checkpoint now [run]")
        }
        if action == "now" {
            try checkpointNow(Array(args.dropFirst()))
            return
        }
        guard args.count >= 2, let id = Int(args[1]) else {
            throw CLIError("checkpoint show|hide|delete <ckpt-id>  oder  checkpoint now [run]")
        }
        let db = try WhoodeoDB.openDefault()
        guard let record = try db.checkpoint(id: id) else {
            throw CLIError("Checkpoint \(id) nicht gefunden")
        }
        switch action {
        case "show":
            try db.setCheckpointVisible(id: id, visible: true)
            fputs("Checkpoint \(id) (\(record.relPath)) ist in der App sichtbar\n", stdout)
        case "hide":
            try db.setCheckpointVisible(id: id, visible: false)
            fputs("Checkpoint \(id) (\(record.relPath)) ist in der App ausgeblendet\n", stdout)
        case "delete":
            guard args.contains("--yes") else {
                throw CLIError("checkpoint delete braucht --yes (löscht auch die Dateien)")
            }
            try db.deleteCheckpoint(id: id, removeFiles: true)
            fputs("Checkpoint \(id) (\(record.relPath)) gelöscht\n", stdout)
        default:
            throw CLIError("checkpoint show|hide|delete <ckpt-id>")
        }
    }

    static func checkpointNow(_ args: [String]) throws {
        let db = try WhoodeoDB.openDefault()
        let run = try runningRun(from: args, db: db)
        try db.requestCheckpoint(runID: run.id)
        fputs("Checkpoint angefordert für \(run.name) (id \(run.id))\n", stdout)
    }

    static func stopCommand(_ args: [String]) throws {
        let db = try WhoodeoDB.openDefault()
        let run = try runningRun(from: args, db: db)
        try db.requestStop(runID: run.id)
        fputs("Stop angefordert für \(run.name) (id \(run.id))\n", stdout)
    }

    static func decayCommand(_ args: [String]) throws {
        var flags = FlagParser(args)
        let decaySteps = flags.int("decay-steps")
        let positionals = flags.positional()
        try flags.finish()
        if let decaySteps, decaySteps < 0 {
            throw CLIError("--decay-steps darf nicht negativ sein")
        }
        let db = try WhoodeoDB.openDefault()
        let run = try runningRun(from: positionals, db: db)
        let config = TrainConfig(run: run)
        if config.schedule != "wsd" {
            throw CLIError("decay gibt es nur bei --schedule wsd")
        }
        if config.decayStart > 0 {
            throw CLIError("Lauf \(run.name) klingt bereits aus")
        }
        try db.requestDecay(runID: run.id, steps: decaySteps ?? 0)
        if let decaySteps, decaySteps > 0 {
            fputs("Decay angefordert für \(run.name) (id \(run.id)), \(decaySteps) Schritte\n", stdout)
        } else {
            fputs("Decay angefordert für \(run.name) (id \(run.id))\n", stdout)
        }
    }

    private static func runningRun(from args: [String], db: WhoodeoDB) throws -> RunRecord {
        let run: RunRecord
        if let name = args.first, name != "--yes" {
            guard let found = try db.run(idOrName: name) else {
                throw CLIError("Lauf nicht gefunden: \(name)")
            }
            run = found
        } else {
            let running = try db.runningRuns()
            if running.isEmpty {
                throw CLIError("kein laufendes Training; übergib eine Lauf-ID oder einen Namen")
            }
            if running.count > 1 {
                let names = running.map { "\($0.name) (id \($0.id))" }.joined(separator: ", ")
                throw CLIError("mehrere Läufe laufen, bitte einen nennen: \(names)")
            }
            run = running[0]
        }
        if run.status != "running" {
            throw CLIError("Lauf \(run.name) läuft nicht (Status \(run.status))")
        }
        return run
    }

    static func valPreview(_ args: [String]) throws {
        var flags = FlagParser(args)
        let countOverride = flags.int("val-count")
        let positionals = flags.positional()
        try flags.finish()
        guard let text = positionals.first, let id = Int(text) else {
            throw CLIError("val-preview braucht eine Checkpoint-ID")
        }
        let db = try WhoodeoDB.openDefault()
        guard let checkpoint = try db.checkpoint(id: id) else {
            throw CLIError("Checkpoint \(id) nicht gefunden")
        }
        guard let run = try db.run(id: checkpoint.runID) else {
            throw CLIError("Lauf \(checkpoint.runID) nicht gefunden")
        }
        var config = try config(from: run)
        switch config.dtype.lowercased() {
        case "fp16", "float16":
            config.dtype = "fp32"
        default:
            break
        }
        config = try config.validated()
        let package = WhoodeoPaths.modelsDirectory.appendingPathComponent(checkpoint.relPath)
        fputs("val-preview \(run.name)  Schritt \(checkpoint.step)  \(package.lastPathComponent)\n", stderr)
        let model = try TrainModel.load(from: package, train: config)
        let vae = try MLXVAEEncoder()
        let lossFn = try TrainLoss(config: config)
        var valConfig = config
        valConfig.cropSize = nil
        valConfig.presets = config.resolvedValPresets
        if let countOverride { valConfig.valCount = countOverride }
        let data = try TrainDataset(db: db, split: "val", config: valConfig, seed: config.seed)
        let frames = try ValPreview.frames(data: data, count: valConfig.valCount)
        let scores = try ValPreview.run(
            runName: run.name, step: checkpoint.step, model: model, vae: vae, frames: frames, lossFn: lossFn
        )
        fputs(
            String(format: "val  loss %.4f  psnr %.2f  ssim %.4f  %d Bilder unter Models/%@/val/step-%06d\n",
                   scores["total"] ?? 0, scores["psnr"] ?? 0, scores["ssim"] ?? 0, frames.count, run.name, checkpoint.step),
            stdout
        )
    }

    static func runCommand(_ args: [String]) throws {
        guard args.first == "delete", args.count >= 2 else {
            throw CLIError("run delete <run-id|name> --yes")
        }
        guard args.contains("--yes") else {
            throw CLIError("run delete braucht --yes (löscht Checkpoints und Dateien)")
        }
        let db = try WhoodeoDB.openDefault()
        try db.reapDeadRuns()
        guard let run = try db.run(idOrName: args[1]) else {
            throw CLIError("Lauf nicht gefunden: \(args[1])")
        }
        try db.deleteRun(id: run.id, removeFiles: true)
        fputs("Lauf \(run.name) (id \(run.id)) gelöscht\n", stdout)
    }

    static func printTree() throws {
        let db = try WhoodeoDB.openDefault()
        try db.reapDeadRuns()
        let counts = try db.counts()
        let tree = try db.runTree()
        fputs("Datenbank \(WhoodeoPaths.databaseURL.path)\n", stdout)
        if let root = try db.datasetRoot() {
            fputs("Trainingsdaten \(root.path)\n", stdout)
        }
        fputs("Cache \(try db.cacheRoot().path)\n", stdout)
        fputs(
            "sources \(counts.sources) (train \(counts.train), val \(counts.val)) · masters \(counts.masters) · variants \(counts.variants)\n",
            stdout
        )
        fputs(
            "runs \(counts.runs) · checkpoints \(counts.checkpoints) · cache-Dateien \(counts.cacheFiles)\n",
            stdout
        )
        if tree.isEmpty {
            fputs("keine Läufe\n", stdout)
            return
        }
        fputs("\n", stdout)
        for node in tree {
            try writeNode(node, indent: "", db: db)
        }
    }

    static func writeNode(_ node: RunTreeNode, indent: String, db: WhoodeoDB) throws {
        let run = node.run
        var line = "\(indent)\(run.name)  id \(run.id)  [\(run.status)]  \(run.channels) Kanäle  \(run.dtype)"
        if run.displayName != run.name { line += "  „\(run.displayName)“" }
        if let crop = run.cropSize { line += "  crop \(crop)" }
        if run.parentCheckpointID == nil {
            line += "  from scratch"
        } else if let parent = run.parentCheckpointID {
            line += "  Kind von checkpoint \(parent)"
        }
        if let notes = run.notes, !notes.isEmpty {
            line += "  — \(notes)"
        }
        fputs(line + "\n", stdout)
        fputs("\(indent)  \(TrainConfig.spynetLabel(from: run.configJSON))\n", stdout)
        if let train = try? db.lastMetrics(runID: run.id, split: "train"), let total = train["total"] {
            let step = train["_step"].map { Int($0) } ?? 0
            fputs(String(format: "%@  train Schritt %d  loss %.4f\n", indent, step, total), stdout)
        }
        if let val = try? db.lastMetrics(runID: run.id, split: "val"), let total = val["total"] {
            let step = val["_step"].map { Int($0) } ?? 0
            fputs(String(format: "%@  val Schritt %d  loss %.4f\n", indent, step, total), stdout)
        }
        for checkpoint in node.checkpoints {
            var row = "\(indent)  checkpoint \(checkpoint.id)  Schritt \(checkpoint.step)  \(checkpoint.relPath)  \(checkpoint.exportDtype)"
            if checkpoint.visibleInApp {
                row += "  sichtbar"
            } else {
                row += "  (ausgeblendet)"
            }
            fputs(row + "\n", stdout)
        }
        if node.cacheCount > 0 {
            fputs("\(indent)  cache-Ordner: \(node.cacheCount)\n", stdout)
        }
        for child in node.children {
            try writeNode(child, indent: indent + "  ", db: db)
        }
    }

    static func printPresets() throws {
        let db = try WhoodeoDB.openDefault()
        let rows = try db.presetSummaries()
        let width = max(rows.map(\.name.count).max() ?? 0, 6)
        func pad(_ text: String, _ n: Int) -> String { text.padding(toLength: max(n, text.count), withPad: " ", startingAt: 0) }
        print(pad("Preset", width) + "  Ratio  Codec  Clips  Master-Frames  Anteil  Beschreibung")
        let total = try db.masterFrameTotal()
        for row in rows {
            let share = total > 0 ? 100 * Double(row.frames) / Double(total) : 0
            let name = row.enabled ? row.name : row.name + " (aus)"
            print(pad(name, width) + "  " + pad("\(row.num)/\(row.den)", 5) + "  " + pad(row.codec, 5) + "  "
                + String(format: "%5d  %13d  %5.1f%%  ", row.clips, row.frames, share) + row.description)
        }
        print("\(total) Master-Frames insgesamt")
    }

    static func printModels() throws {
        _ = try WhoodeoDB.openDefault()
        let models = ModelLibrary.models()
        if models.isEmpty {
            fputs("keine Modelle\n", stdout)
            return
        }
        for model in models {
            var line = "\(WhoodeoDB.relativeModelPath(of: model.url))\n  \(model.title)\n  \(model.detail)"
            if let id = model.checkpointID { line += "\n  checkpoint-id \(id)" }
            fputs(line + "\n", stdout)
        }
    }
}

/// Tiny flag parser: `--name value`, `--hidden`, and trailing positionals.
struct FlagParser {
    private var leftover: [String]
    private var used: Set<String> = []
    private var setNames: Set<String> = []

    init(_ args: [String]) { leftover = args }

    mutating func string(_ name: String) -> String? {
        used.insert(name)
        guard let index = leftover.firstIndex(of: "--" + name), index + 1 < leftover.count else { return nil }
        let value = leftover[index + 1]
        leftover.removeSubrange(index...index + 1)
        setNames.insert(name)
        return value
    }

    mutating func int(_ name: String) -> Int? {
        guard let text = string(name) else { return nil }
        return Int(text)
    }

    mutating func uint64(_ name: String) -> UInt64? {
        guard let text = string(name) else { return nil }
        return UInt64(text)
    }

    mutating func float(_ name: String) -> Float? {
        guard let text = string(name) else { return nil }
        return Float(text)
    }

    mutating func flag(_ name: String) -> Bool {
        used.insert(name)
        if let index = leftover.firstIndex(of: "--" + name) {
            leftover.remove(at: index)
            setNames.insert(name)
            return true
        }
        return false
    }

    func wasSet(_ name: String) -> Bool { setNames.contains(name) }

    mutating func positional() -> [String] {
        leftover.filter { !$0.hasPrefix("--") }
    }

    func finish() throws {
        let unknown = leftover.filter { $0.hasPrefix("--") }
        if !unknown.isEmpty {
            throw CLIError("unbekannte Option: \(unknown.joined(separator: " "))")
        }
    }
}
