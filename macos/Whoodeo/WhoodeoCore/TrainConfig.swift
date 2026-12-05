import Darwin
import Foundation
import MLX

/// Hyperparameters of one training run. Stored in `runs.config_json`.
/// Form, CLI flags, help and JSON keys come from `TrainParameterSpec`.
nonisolated struct TrainConfig: Equatable, Sendable {
    var name: String
    /// Display name for a new run, stored in `runs.label`; nil inherits from the parent run.
    var label: String? = nil
    var parentCheckpointID: Int? = nil
    /// `latent_up` (VAE latent, SPyNet alignment, FiLM) or `simple` (early-fusion pixel net, see `SimpleSR`).
    var arch: String = "latent_up"
    /// Low frames per window, centered on the target. latent_up is fixed at 3.
    var inFrames: Int = 3
    /// Pictures the net yields per window. 2 needs presets with frame ratio 2/1: both master
    /// frames M[2k], M[2k+1] behind low frame k (both fields of a 50i → 25p blend). 1 takes
    /// any ratio (target = masterIndex of the center low frame). simple only.
    var outFrames: Int = 1
    var channels: Int = 64
    var encoderBlocks: [Int] = [2, 4]
    var midBlocks: Int = 12
    /// U-Net levels of simple, outermost first; empty is the flat net.
    var levels: [SimpleSR.Level] = []
    /// Shared per-frame extractor of simple (late fusion); 0 stacks the frames (early fusion).
    var frameChannels: Int = 32
    var frameBlocks: Int = 2
    /// The extractor of each input frame also gets that frame's block QPs (QP/51, 16×16 blocks) as a
    /// fourth plane. Needs frameChannels > 0 and lows from H.264, MPEG-4 or MPEG-2 (MPEG qscale on the H.264 scale). A different model, not a switch at inference.
    var qpMap: Bool = false
    /// The net is told the codec of the low (one-hot vector, `conditionSize` long, all zero for unknown) and every
    /// residual block gets a FiLM from it. simple only; stored runs without the key trained without it.
    var codecCond: Bool = true
    /// Master crop side in pixels. `nil` is the full frame. Must be 0 or a multiple of 32.
    var cropSize: Int? = 384
    /// Empty means every rung in the catalog (`settings.rungs` / the pairs that exist).
    var rungs: [String] = []
    /// Sampling weights per rung (`1080:2`). A rung not listed has weight 1.
    var rungWeights: [String: Int] = [:]
    /// Training presets by name (glob patterns allowed). Empty means every preset.
    var presets: [String] = []
    /// Validation presets by name (glob patterns allowed). Empty means the training presets.
    var valPresets: [String] = []
    /// Presets used for validation: `valPresets` when set, otherwise the training presets.
    var resolvedValPresets: [String] { valPresets.isEmpty ? presets : valPresets }
    var batch: Int = 2
    var gradAccum: Int = 4
    var learningRate: Float = 1e-4
    var schedule: String = "constant"
    var steps: Int = 1000
    /// WSD decay length in steps. 0 means 15 % of the steps already taken, resolved when decay starts.
    var decaySteps: Int = 0
    /// Step after which the WSD cosine decay began. 0 means the decay has not started.
    var decayStart: Int = 0
    var saveEvery: Int = 500
    var valEvery: Int = 500
    /// Whole frames validated (and written as pictures) per validation, always the same set from the seed.
    var valCount: Int = 64
    var logEvery: Int = 1
    var dtype: String = "fp32"
    var seed: UInt64 = 42
    /// Prefetch workers. 0 is synchronous (no background queue).
    var workers: Int = 4
    var hidden: Bool = false
    var codecUnknown: Float = 0.2
    var conditionSize: Int = 11
    /// Length of the codec vector the net takes: latent_up always, simple only with `codecCond`.
    var netConditionSize: Int { isSimple && !codecCond ? 0 : conditionSize }
    var latentWeight: Float = 1
    var oklabWeight: Float = 4.5
    var oklabChannels: [Float] = [1, 1, 1]
    var msSSIMWeight: Float = 1
    var msSSIMScales: Int = 5
    var vggLayers: [String: Float] = ["relu2_2": 0.230, "relu3_4": 0.155]
    /// Factor on the VGG layer weights. 0 skips VGG19 entirely (not even loaded).
    var vggWeight: Float = 1
    /// Official SPyNet stays frozen unless this is set. Then it uses `lr * spynetLrScale`.
    var trainSpynet: Bool = false
    var spynetLrScale: Float = 0.1
    /// Adversarial term against a patch discriminator (`PatchDiscriminator`), simple only. 0 is off: no D at all.
    var ganWeight: Float = 0
    /// Discriminator learning rate (AdamW, constant).
    var dLearningRate: Float = 1e-4
    /// D steps before the GAN term reaches the model. Counted on the D itself, so it holds for resume too.
    var dWarmup: Int = 200

    var spynetLearningRate: Float { learningRate * spynetLrScale }

    static func defaultDecaySteps(afterSteps completed: Int) -> Int {
        max(1, completed * 15 / 100)
    }

    /// Starts the cosine decay after `completed` steps. `requested` > 0 wins, else `decaySteps` if set, else 15 %.
    /// If `steps` is a limit, the length is clamped so the decay ends there.
    mutating func beginDecay(after completed: Int, requested: Int = 0) {
        var length = requested > 0 ? requested
            : (decaySteps > 0 ? decaySteps : Self.defaultDecaySteps(afterSteps: completed))
        if steps > 0 {
            length = min(length, max(1, steps - completed))
        }
        decayStart = completed
        decaySteps = max(1, length)
    }

    /// Learning rate used for this optimizer step.
    func learningRate(at step: Int) -> Float {
        switch schedule {
        case "cosine":
            let t = Float(step) / Float(max(steps, 1))
            return learningRate * 0.5 * (1 + cos(Float.pi * min(t, 1)))
        case "wsd" where decayStart > 0 && decaySteps > 0 && step > decayStart:
            let t = Float(step - decayStart) / Float(decaySteps)
            return learningRate * 0.5 * (1 + cos(Float.pi * min(max(t, 0), 1)))
        default:
            return learningRate
        }
    }

    var isSimple: Bool { arch == SimpleSR.arch }

    /// `12×96`, plus U-Net levels and per-frame extractor when set.
    var simpleShape: String {
        var text = "\(midBlocks)×\(channels)"
        if !levels.isEmpty { text += ", U-Net " + levels.map(\.text).joined(separator: ",") }
        if frameChannels > 0 { text += ", je Bild \(frameChannels)x\(frameBlocks)" }
        if qpMap { text += ", QP-Karte" }
        if codecCond { text += ", Codec-FiLM" }
        return text
    }

    var spynetLabel: String {
        trainSpynet ? String(format: "SPyNet: trainiert (%.2g× LR)", spynetLrScale) : "SPyNet: eingefroren"
    }

    static func spynetLabel(from json: String) -> String {
        guard let data = json.data(using: .utf8),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return "SPyNet: eingefroren" }
        if object["arch"] as? String == SimpleSR.arch {
            let out = object["out_frames"] as? Int ?? 1
            return "simple, \(object["in_frames"] as? Int ?? 3) Bilder\(out > 1 ? " → \(out)" : ""), ohne VAE und SPyNet"
        }
        let train: Bool
        if let value = object["train_spynet"] as? Bool { train = value }
        else if let value = object["train_spynet"] as? Int { train = value != 0 }
        else { train = false }
        var scale: Float = 0.1
        if let value = object["spynet_lr_scale"] as? Double { scale = Float(value) }
        else if let value = object["spynet_lr_scale"] as? Int { scale = Float(value) }
        return train ? String(format: "SPyNet: trainiert (%.2g× LR)", scale) : "SPyNet: eingefroren"
    }

    var computeDType: DType {
        switch dtype.lowercased() {
        case "bf16", "bfloat16": .bfloat16
        case "fp16", "float16": .float16
        default: .float32
        }
    }

    var blocksJSON: String {
        let values = isSimple ? [midBlocks] : encoderBlocks + [midBlocks]
        if let data = try? JSONSerialization.data(withJSONObject: values),
           let text = String(data: data, encoding: .utf8)
        {
            return text
        }
        return "\(values)"
    }

    var configJSON: String {
        var object: [String: Any] = [
            "activation": "relu",
            "condition_size": netConditionSize,
            "compute": dtype == "bf16" ? "bfloat16" : "float32",
        ]
        if !isSimple {
            object["align"] = "feature"
        }
        if netConditionSize > 0 { object["condition"] = "codec" }
        for spec in TrainParameterSpec.all {
            object[spec.key] = spec.json(self)
        }
        if let parentCheckpointID { object["parent_checkpoint_id"] = parentCheckpointID }
        object["decay_start"] = decayStart
        if let data = try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]),
           let text = String(data: data, encoding: .utf8)
        {
            return text
        }
        return "{}"
    }

    /// `configJSON` on top of an older run config; keys this version does not write (e.g. `imported`) stay.
    func configJSON(mergingInto old: String) -> String {
        guard let oldData = old.data(using: .utf8),
              var object = try? JSONSerialization.jsonObject(with: oldData) as? [String: Any],
              let newData = configJSON.data(using: .utf8),
              let fresh = try? JSONSerialization.jsonObject(with: newData) as? [String: Any]
        else { return configJSON }
        object.merge(fresh) { _, new in new }
        if let data = try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]),
           let text = String(data: data, encoding: .utf8)
        {
            return text
        }
        return configJSON
    }

    func validated() throws -> TrainConfig {
        var copy = self
        if copy.channels < 1 { throw CLIError("channels muss positiv sein") }
        switch copy.arch {
        case SimpleSR.arch:
            if copy.inFrames < 1 || copy.inFrames % 2 == 0 {
                throw CLIError("in-frames muss ungerade sein (1, 3, 5, …), nicht \(copy.inFrames)")
            }
            if !(1...2).contains(copy.outFrames) {
                throw CLIError("out-frames muss 1 oder 2 sein, nicht \(copy.outFrames)")
            }
            if copy.frameChannels < 0 || copy.frameBlocks < 0 {
                throw CLIError("frame-channels und frame-blocks dürfen nicht negativ sein")
            }
            if copy.qpMap && copy.frameChannels == 0 {
                throw CLIError("qp-map braucht den Extraktor je Bild (frame-channels größer als 0)")
            }
            // No latent: the latent term does not exist for this net.
            copy.latentWeight = 0
        case "latent_up":
            copy.inFrames = 3
            copy.outFrames = 1
            copy.levels = []
            copy.frameChannels = 0
            if copy.qpMap { throw CLIError("qp-map gibt es nur für arch simple") }
        default:
            throw CLIError("arch muss latent_up oder simple sein, nicht \(copy.arch)")
        }
        if copy.encoderBlocks.contains(where: { $0 < 1 }) || copy.midBlocks < 1 {
            throw CLIError("blocks müssen positiv sein")
        }
        if copy.batch < 1 || copy.gradAccum < 1 {
            throw CLIError("batch und grad-accum müssen mindestens 1 sein")
        }
        if copy.schedule == "wsd" {
            if copy.steps < 0 { throw CLIError("steps darf nicht negativ sein") }
        } else if copy.steps < 1 {
            throw CLIError("steps muss positiv sein")
        }
        if copy.decaySteps < 0 { throw CLIError("decay-steps darf nicht negativ sein") }
        if copy.learningRate <= 0 { throw CLIError("lr muss positiv sein") }
        if let crop = copy.cropSize {
            if crop == 0 {
                copy.cropSize = nil
            } else if crop < 32 || crop % 32 != 0 {
                throw CLIError("crop muss 0 (Vollbild) oder durch 32 teilbar sein, nicht \(crop)")
            }
        }
        if copy.cropSize == nil && copy.batch > 1 {
            throw CLIError("crop = 0 (Vollbild) funktioniert nur mit batch = 1, weil die Filme unterschiedliche Auflösungen haben; für eine größere effektive Batchgröße grad_accum erhöhen")
        }
        switch copy.dtype.lowercased() {
        case "fp32", "float32": copy.dtype = "fp32"
        case "bf16", "bfloat16": copy.dtype = "bf16"
        default: throw CLIError("dtype muss fp32 oder bf16 sein, nicht \(copy.dtype)")
        }
        switch copy.schedule.lowercased() {
        case "constant", "cosine", "wsd":
            copy.schedule = copy.schedule.lowercased()
        default:
            throw CLIError("schedule muss constant, cosine oder wsd sein")
        }
        if copy.spynetLrScale <= 0 {
            throw CLIError("spynet-lr-scale muss positiv sein")
        }
        if copy.workers < 0 {
            throw CLIError("workers darf nicht negativ sein")
        }
        if copy.ganWeight < 0 || !copy.ganWeight.isFinite {
            throw CLIError("Loss-Gewichte dürfen nicht negativ sein")
        }
        if copy.ganWeight > 0 && !copy.isSimple {
            throw CLIError("w-gan gibt es nur für arch simple")
        }
        if copy.dLearningRate <= 0 || copy.dWarmup < 0 {
            throw CLIError("d-lr muss positiv und d-warmup mindestens 0 sein")
        }
        // The GAN term is not an anchor: one of the others must stay on.
        let weights = [copy.latentWeight, copy.oklabWeight, copy.msSSIMWeight, copy.vggWeight]
        if weights.contains(where: { $0 < 0 || !$0.isFinite }) {
            throw CLIError("Loss-Gewichte dürfen nicht negativ sein")
        }
        if !weights.contains(where: { $0 > 0 }) {
            throw CLIError("mindestens ein Loss-Gewicht muss größer als 0 sein (latent, oklab, ms-ssim oder vgg)")
        }
        return copy
    }

    static func cropArgument(_ text: String) throws -> Int? {
        guard let value = Int(text) else { throw CLIError("ungültiges crop: \(text)") }
        return value == 0 ? nil : value
    }

    static func intList(_ text: String) -> [String] {
        text.split(whereSeparator: { $0 == "," || $0 == " " }).map { String($0).trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
    }

    /// `480:1,720:1,1080:2`. Weights must be integers ≥ 1; a duplicate name is an error.
    static func weightMap(_ text: String) throws -> [String: Int] {
        var out: [String: Int] = [:]
        for part in intList(text) {
            let bits = part.split(separator: ":", maxSplits: 1, omittingEmptySubsequences: false)
                .map { $0.trimmingCharacters(in: .whitespaces) }
            guard bits.count == 2, !bits[0].isEmpty, let weight = Int(bits[1]), weight >= 1 else {
                throw CLIError("ungültiges rung-weight „\(part)“ (erwartet z. B. 1080:2)")
            }
            if out[bits[0]] != nil {
                throw CLIError("rung-weight doppelt: \(bits[0])")
            }
            out[bits[0]] = weight
        }
        return out
    }

    func rungWeight(_ rung: String) -> Int { rungWeights[rung] ?? 1 }
}
