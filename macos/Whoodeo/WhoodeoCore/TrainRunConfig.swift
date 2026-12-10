import Foundation

/// The run config file: everything that determines a training run, `whoodeo-train train <config.json>`.
/// Top level: `name` (run name and folder under Models/), the parameters of `TrainParameterSpec` (the keys of
/// `runs.config_json`) and `degrade`, the degradation toolbox inline with all its recipes. The trainer copies the file
/// unchanged to `Models/<run>/config.json`. Optional: `label` (display name) and `parent_checkpoint_id` (fine-tune).
nonisolated enum TrainRunConfig {
    static let fileName = "config.json"
    /// Written by the trainer into `runs.config_json`, derived from the parameters; allowed in a file, not used.
    static let derivedKeys: Set<String> = ["activation", "compute", "condition", "condition_size", "controls", "align"]
    static let optionalKeys: Set<String> = ["label", "parent_checkpoint_id"]

    static func url(runName: String) -> URL {
        WhoodeoPaths.modelsDirectory.appendingPathComponent(runName, isDirectory: true).appendingPathComponent(fileName)
    }

    /// Parameters that apply to this architecture.
    static func specs(forArch arch: String) -> [TrainParameterSpec] {
        TrainParameterSpec.all.filter { $0.applies(toArch: arch) }
    }

    /// Reads and checks a run config file. Every parameter of the architecture must be there, unknown keys are an error.
    static func load(path: String) throws -> (config: TrainConfig, data: Data) {
        let url = URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
        let data: Data
        do { data = try Data(contentsOf: url) } catch {
            throw CLIError("Lauf-Config \(path) lässt sich nicht lesen: \(error.localizedDescription)")
        }
        return (try parse(data, path: path), data)
    }

    static func parse(_ data: Data, path: String) throws -> TrainConfig {
        guard let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw CLIError("Lauf-Config \(path) ist kein JSON-Objekt")
        }
        guard let name = object["name"] as? String, !name.isEmpty else {
            throw CLIError("Lauf-Config \(path): „name“ fehlt (Lauf-Name und Ordner unter Models/)")
        }
        guard let arch = object["arch"] as? String else {
            throw CLIError("Lauf-Config \(path): „arch“ fehlt (latent_up oder simple)")
        }
        let specs = specs(forArch: arch)
        let allowed = Set(specs.map(\.key)).union(["name"]).union(optionalKeys).union(derivedKeys)
            .union(TrainParameterSpec.all.map(\.key))
        let unknown = Set(object.keys).subtracting(allowed)
        if !unknown.isEmpty {
            throw CLIError("Lauf-Config \(path): unbekannter Schlüssel \(unknown.sorted().joined(separator: ", "))")
        }
        let missing = specs.map(\.key).filter { object[$0] == nil }
        if !missing.isEmpty {
            throw CLIError("Lauf-Config \(path): es fehlt \(missing.joined(separator: ", "))")
        }
        guard let degrade = object["degrade"] as? [String: Any] else {
            throw CLIError("Lauf-Config \(path): „degrade“ muss die Degradierung als Objekt enthalten (mit „recipes“)")
        }
        _ = try DegradeConfig.load(data: JSONSerialization.data(withJSONObject: ["degrade": degrade]), path: path)
        var config = TrainConfig(name: name)
        for spec in TrainParameterSpec.all {
            guard let value = object[spec.key] else { continue }
            if spec.key == "degrade" { continue }
            try checkType(spec, value, path: path)
            spec.readJSON(&config, value)
            // A value the parameter does not accept would otherwise stay at its default.
            if !sameJSON(spec.json(config), value) {
                throw CLIError("Lauf-Config \(path): „\(spec.key)“ hat einen ungültigen Wert: \(describe(value))")
            }
        }
        if let label = object["label"] {
            guard let text = label as? String else { throw CLIError("Lauf-Config \(path): „label“ muss Text sein") }
            config.label = text.isEmpty ? nil : text
        }
        if let parent = object["parent_checkpoint_id"] {
            guard let id = TrainParameterSpec.intValue(parent), id > 0 else {
                throw CLIError("Lauf-Config \(path): „parent_checkpoint_id“ muss eine Checkpoint-ID sein")
            }
            config.parentCheckpointID = id
        }
        return try config.validated()
    }

    private static func checkType(_ spec: TrainParameterSpec, _ value: Any, path: String) throws {
        let ok: Bool
        let isBool = CFGetTypeID(value as CFTypeRef) == CFBooleanGetTypeID()
        switch spec.kind {
        case .int: ok = TrainParameterSpec.intValue(value) != nil && !isBool
        case .float: ok = TrainParameterSpec.doubleValue(value) != nil && !isBool
        case .bool: ok = isBool
        case .choice: ok = value is String
        case .list: ok = value is [Any] || value is String
        }
        if !ok { throw CLIError("Lauf-Config \(path): „\(spec.key)“ hat den falschen Typ: \(describe(value))") }
    }

    /// JSONSerialization gives NSNumber for both numbers and true/false, and `is Bool` is true for the numbers 0 and 1.
    /// A JSON value on one line.
    private static func describe(_ value: Any) -> String {
        guard JSONSerialization.isValidJSONObject([value]),
              let data = try? JSONSerialization.data(withJSONObject: value, options: [.fragmentsAllowed, .withoutEscapingSlashes]),
              let text = String(data: data, encoding: .utf8) else { return "\(value)" }
        return text
    }

    private static func isJSONBool(_ value: Any) -> Bool {
        CFGetTypeID(value as CFTypeRef) == CFBooleanGetTypeID()
    }

    private static func sameJSON(_ a: Any, _ b: Any) -> Bool {
        let aBool = isJSONBool(a), bBool = isJSONBool(b)
        if aBool != bBool { return false }
        if aBool { return (a as! Bool) == (b as! Bool) }
        if let x = TrainParameterSpec.doubleValue(a), let y = TrainParameterSpec.doubleValue(b) {
            return abs(x - y) <= 1e-6 * max(1, abs(x))
        }
        if let x = a as? String, let y = b as? String { return x == y }
        if let x = a as? [Any], let y = b as? [Any] {
            return x.count == y.count && zip(x, y).allSatisfy { sameJSON($0, $1) }
        }
        return false
    }

    /// The file content for a config whose degradation is the object `degrade` (from a file or a run folder copy).
    static func data(config: TrainConfig, degrade: [String: Any]) throws -> Data {
        var object: [String: Any] = ["name": config.name]
        if let label = config.label { object["label"] = label }
        if let parent = config.parentCheckpointID { object["parent_checkpoint_id"] = parent }
        for spec in specs(forArch: config.arch) {
            object[spec.key] = spec.key == "degrade" ? degrade : spec.json(config)
        }
        return try JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
    }

    /// The inline degradation object of a run config file.
    static func degradeObject(in data: Data, path: String) throws -> [String: Any] {
        guard let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let degrade = root["degrade"] as? [String: Any] else {
            throw CLIError("\(path): „degrade“ fehlt oder ist kein Objekt")
        }
        return degrade
    }

    /// The degradation toolbox object of a run config file (inline under "degrade").
    static func degradeToolbox(path: String) throws -> [String: Any] {
        let url = URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
        guard !path.isEmpty, let data = try? Data(contentsOf: url) else {
            throw CLIError("Lauf-Config „\(path)“ lässt sich nicht lesen")
        }
        return try degradeObject(in: data, path: path)
    }
}
