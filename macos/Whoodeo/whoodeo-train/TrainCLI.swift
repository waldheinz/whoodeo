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
          train <config.json>              Training aus einer Lauf-Config: neuer Lauf, Fine-Tune mit
                                           "parent_checkpoint_id", oder Fortsetzen, wenn es den Lauf "name" schon gibt
          resume [lauf]                    Lauf mit seiner gespeicherten Config Models/<lauf>/config.json fortsetzen
                                           (ab dem letzten Checkpoint); ohne Namen der zuletzt trainierte Lauf
          decay [run-id|name] [--decay-steps n]  WSD-Decay im laufenden Training starten
          tree                             Stammbaum der Läufe und Checkpoints
          models                           Modelle, die die App anzeigt
          checkpoint show|hide <ckpt-id>   Sichtbarkeit in der App umschalten
          checkpoint delete <ckpt-id> --yes Checkpoint und Dateien löschen
          checkpoint now [run-id|name]    Checkpoint im laufenden Training anfordern
          stop [run-id|name]              Lauf nach dem aktuellen Schritt pausieren
          val-preview <ckpt-id> [--val-count <n>]  Val-Bilder für einen Checkpoint schreiben
          lr-find <config.json> [Optionen] Lernraten-Sweep mit Modell, Daten und Loss der Lauf-Config, ohne Lauf und Checkpoints
          qp-check --degrade <lauf-config> [--count n] [--plans n] [--recipe a,b] [--dump-encode <datei>] [--out <ordner>]  degradierte Trainings-Crops als PNG ansehen; --plans zeichnet nur die Werte, --recipe filtert, --dump-encode schreibt den Elementarstrom
          coding-stats --file <video> [--starts a,b] [--count n] [--seek n]  Frame-Typ und Block-QP (Mittel, räumliche Std) je Bild, wie die App liest; --seek prüft Sprünge
          loader-bench --degrade <lauf-config> [--workers n] [--seconds n] [--seed n]  Loader-Durchsatz: liest und degradiert wie im Training, ohne zu lernen, und schreibt Samples/s und Latenzen
          net-bench [--width n] [--height n] [--runs n] [--variants] [Netz-Optionen]  Zeit des App-Vorwärtspasses (simple, fp16) pro Bild, ohne Dateien
          run delete <run-id|name> --yes   Lauf, seine Checkpoints und Dateien löschen
          status                           wie tree
          help                             diese Hilfe

        train:
          Die Lauf-Config ist der einzige Parameter und bestimmt den ganzen Lauf. Sie enthält "name" (Lauf-Name
          und Ordner unter Models/), optional "label" und "parent_checkpoint_id" (Fine-Tune), die Trainings-
          parameter mit den Schlüsseln unten und "degrade" als Objekt mit allen Rezepten. Alle Parameter der
          Architektur sind Pflicht; fehlende und unbekannte Schlüssel sind ein Fehler, ebenso Werte, die der
          Parameter nicht annimmt. Der Trainer kopiert die Datei unverändert nach Models/<lauf>/config.json;
          diese Kopie lässt sich wieder starten oder abwandeln. Gibt es den Lauf "name" schon, wird er ab dem
          letzten Checkpoint mit den Parametern der Datei fortgesetzt (die Architektur muss gleich bleiben).
          Der Decay-Zustand gehört zum Lauf und steht nicht in der Datei.

        Prozessoptionen (vor oder nach dem Befehl):
          --cache-gb <n>     MLX-Puffercache in GiB [32]
          --no-compile       Trainingsschritt ohne MLX-compile (Debugging)

        lr-find:
          --lr-min <x>       untere Lernrate, exponentiell bis --lr-max [1e-6]
          --lr-max <x>       obere Lernrate [1e-2]
          --steps <n>        Schritte des Sweeps [300]
          --from <ckpt-id>   Sweep als Fine-Tune von diesem Checkpoint
          --name <name>      Dateiname unter Application Support/Whoodeo/lr-find/
          --from-csv <pfad>  nur auswerten: CSV eines früheren Sweeps, ohne Training
          Modell, Daten und Loss aus der Lauf-Config (ohne GAN, ohne Val, ohne Checkpoints).
          Pro Schritt der trainierte Gesamt-Loss, exponentiell geglättet (beta 0.98,
          Bias-Korrektur); Abbruch bei NaN oder geglättet > 4× Minimum.
          Schreibt CSV und ein PNG. Nennt den Divergenzpunkt (erste LR, ab der der
          geglättete Loss dauerhaft über dem frühen Median liegt) und Vorschlag lr/5.

        Bei "schedule": "wsd" bleibt die Lernrate konstant, bis ein Decay startet (halbe Kosinuswelle
        auf 0). "steps": 0 heißt ohne Ende, dann startet der Decay nur durch whoodeo-train decay; ein gesetztes
        "steps" ist die Obergrenze,
        an der der Decay so beginnt, dass er genau dort endet. Länge: --decay-steps von whoodeo-train decay, sonst
        "decay_steps" der Lauf-Config. whoodeo-train decay löst den Decay im laufenden Training aus; danach
        schreibt der Trainer einen Checkpoint und endet.
        Ein Loss-Gewicht 0 schaltet den Term ganz ab (nicht berechnet); sind oklab, ms-ssim und vgg 0,
        entfällt der VAE-Decode im Trainingsschritt. Mindestens ein Gewicht muss größer als 0 sein.
        """

    /// Command overview plus the parameter sections, generated from `TrainParameterSpec`.
    static var usage: String {
        var text = commands + "\n"
        for section in TrainParameterSection.allCases {
            let specs = TrainParameterSpec.specs(in: section)
            let suffix = specs.first?.scope == .newOnly ? " (Architektur, beim Fortsetzen fest)" : ""
            text += "\nLauf-Config, \(section.title)\(suffix):\n"
            for spec in specs {
                let padded = spec.key.count < 22 ? spec.key.padding(toLength: 22, withPad: " ", startingAt: 0) : spec.key + "  "
                text += "  \(padded)\(spec.label): \(spec.help)\n"
            }
        }
        return text
    }

    /// Reads the net parameters of `net-bench` from its flags (the only command with parameter flags; training reads
    /// its run config).
    static func applyParameters(_ flags: inout FlagParser, to config: inout TrainConfig) throws {
        for spec in TrainParameterSpec.all {
            var text: String?
            if case .bool = spec.kind {
                if flags.flag(spec.flag) { text = "true" }
                if flags.flag("no-" + spec.flag) { text = "false" }
            } else {
                text = flags.string(spec.flag)
            }
            guard let text else { continue }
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
        if ["train", "resume", "lr-find"].contains(command), rest.contains("--help") || rest.contains("-h") {
            fputs(usage + "\n", stdout)
            return
        }
        switch command {
        case "train":
            try train(rest)
        case "resume":
            try resume(rest)
        case "tree", "status":
            try printTree()
        case "models":
            try printModels()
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
        case "qp-check":
            try TrainQPCheck.run(rest)
        case "coding-stats":
            try CodingStats.run(rest)
        case "loader-bench":
            try LoaderBench.run(rest)
        case "net-bench":
            try NetBench.run(rest)
        case "run":
            try runCommand(rest)
        case "-h", "--help", "help":
            fputs(usage + "\n", stdout)
        default:
            fputs("unbekanntes Kommando: \(command)\n\(usage)\n", stderr)
            exit(2)
        }
    }

    /// `whoodeo-train train <config.json>`: the file determines the whole run. A run with the file's `name` that does not
    /// exist yet starts (from scratch, or as fine-tune with `parent_checkpoint_id`); an existing one resumes from its last
    /// checkpoint with the file's parameters (the architecture must stay). The file is copied unchanged to
    /// `Models/<run>/config.json`.
    static func train(_ args: [String]) throws {
        let positional = args.filter { !$0.hasPrefix("--") }
        guard positional.count == 1, args.count == 1 else {
            throw CLIError("Aufruf: whoodeo-train train <config.json>")
        }
        let path = positional[0]
        var (config, _) = try TrainRunConfig.load(path: path)
        config.degrade = URL(fileURLWithPath: (path as NSString).expandingTildeInPath).standardizedFileURL.path
        if config.name.contains("/") || config.name.hasPrefix(".") {
            throw CLIError("ungültiger Lauf-Name: „\(config.name)“")
        }
        let db = try WhoodeoDB.openDefault()
        try db.reapDeadRuns()
        var resumeID: Int? = nil
        if let run = try db.run(idOrName: config.name) {
            let stored = TrainConfig(run: run)
            try checkArchitecture(config, matches: stored, what: "Lauf „\(run.name)“ existiert schon: ", parent: "im Lauf")
            // The decay state belongs to the run, not to the file.
            config.decayStart = stored.decayStart
            if config.label == nil { config.label = run.label }
            resumeID = run.id
            fputs("Lauf „\(run.name)“ existiert: wird fortgesetzt\n", stderr)
        } else if let parent = config.parentCheckpointID {
            guard let checkpoint = try db.checkpoint(id: parent), let run = try db.run(id: checkpoint.runID) else {
                throw CLIError("Eltern-Checkpoint \(parent) nicht gefunden")
            }
            try checkArchitecture(config, matches: TrainConfig(run: run), what: "Fine-Tune: ", parent: "vom Eltern-Checkpoint \(parent)")
        }
        let result = try TrainLoop.run(db: db, config: config, resumeID: resumeID)
        fputs("fertig  run \(result.runID)  status \(result.status)  Schritt \(result.lastStep)\n", stderr)
    }

    /// `whoodeo-train resume [lauf]`: continues a run with the config the trainer stored in `Models/<lauf>/config.json`.
    /// Without a name it takes the run trained last (newest metrics entry). From there it is the `train` path for an
    /// existing run: resume from the last checkpoint.
    static func resume(_ args: [String]) throws {
        guard args.count <= 1, !args.contains(where: { $0.hasPrefix("--") }) else {
            throw CLIError("Aufruf: whoodeo-train resume [lauf]")
        }
        let db = try WhoodeoDB.openDefault()
        let run: RunRecord
        if let text = args.first {
            guard let found = try db.run(idOrName: text) else {
                throw CLIError("Lauf „\(text)“ gibt es nicht")
            }
            run = found
        } else {
            guard let found = try db.latestTrainedRun() else {
                throw CLIError("kein trainierter Lauf in der Datenbank")
            }
            fputs("zuletzt trainiert: Lauf „\(found.name)“\n", stderr)
            run = found
        }
        let config = TrainRunConfig.url(runName: run.name)
        guard FileManager.default.fileExists(atPath: config.path) else {
            throw CLIError("Lauf „\(run.name)“: die gespeicherte Lauf-Config fehlt (Models/\(run.name)/config.json)")
        }
        try train([config.path])
    }

    /// Architecture parameters (scope newOnly, without the degradation) must be the same as in the existing run.
    static func checkArchitecture(_ config: TrainConfig, matches other: TrainConfig, what: String, parent: String) throws {
        for spec in TrainParameterSpec.all where spec.scope == .newOnly && spec.key != "degrade" {
            if spec.read(other) != spec.read(config) {
                throw CLIError("\(what)\(spec.key) = \(spec.read(other)) \(parent), \(spec.key) = \(spec.read(config)) in der Lauf-Config; die Architektur lässt sich nicht ändern")
            }
        }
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
        var positional = flags.positional()
        try flags.finish()
        guard positional.count == 1 else {
            throw CLIError("Aufruf: whoodeo-train lr-find <config.json> [--lr-min x] [--lr-max x] [--steps n] [--from ckpt-id] [--name n]  oder  lr-find --from-csv <pfad>")
        }
        let path = positional.removeFirst()
        var config = try TrainRunConfig.load(path: path).config
        config.degrade = URL(fileURLWithPath: (path as NSString).expandingTildeInPath).standardizedFileURL.path
        let db = try WhoodeoDB.openDefault()
        if let parent {
            guard let id = Int(parent) else { throw CLIError("--from braucht eine Checkpoint-ID, nicht „\(parent)“") }
            guard let checkpoint = try db.checkpoint(id: id), let run = try db.run(id: checkpoint.runID) else {
                throw CLIError("Eltern-Checkpoint \(id) nicht gefunden")
            }
            try checkArchitecture(config, matches: TrainConfig(run: run), what: "Fine-Tune: ", parent: "vom Eltern-Checkpoint \(id)")
            config.parentCheckpointID = id
        }
        config.name = name ?? "lr-find"
        _ = try TrainLoop.lrFind(db: db, config: config, lrMin: lrMin, lrMax: lrMax, steps: steps)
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
        if let countOverride { valConfig.valCount = countOverride }
        let data = try TrainDataset(scanner: db.sourceScan(), split: "val", config: valConfig, seed: config.seed, runName: run.name)
        let frames = ValPreview.Frames(data: data, count: valConfig.valCount)
        let scores = try ValPreview.run(
            runName: run.name, step: checkpoint.step, model: model, vae: vae, frames: frames, lossFn: lossFn
        ) ?? [:]
        fputs(
            String(format: "val  loss %.4f  psnr %.2f  ssim %.4f  %d Bilder unter Models/%@/val/step-%06d\n",
                   scores["total"] ?? 0, scores["psnr"] ?? 0, scores["ssim"] ?? 0, try frames.samples().count, run.name, checkpoint.step),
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
