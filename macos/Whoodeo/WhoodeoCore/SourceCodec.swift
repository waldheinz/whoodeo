import Foundation

/// The codec a latent_up with FiLM is told about, in the order of the condition vector's one-hot slots.
/// Unknown is all slots zero, not a slot of its own.
nonisolated enum SourceCodec: String, CaseIterable, Identifiable, Sendable {
    case h264, mpeg4, mpeg2, unknown

    var id: String { rawValue }

    /// One-hot slots of the condition vector, same order as Python `CODECS`.
    static let slots: [SourceCodec] = [.h264, .mpeg4, .mpeg2]

    var title: String {
        switch self {
        case .h264: "h264"
        case .mpeg4: "MPEG-4"
        case .mpeg2: "MPEG-2"
        case .unknown: "unbekannt"
        }
    }

    /// Condition vector of `size`: codec slots, the slot of every control (`value / maximum`, clamped), then reserve zeros.
    func vector(size: Int, controls: [FilmControl: Float]) -> [Float] {
        var values = [Float](repeating: 0, count: max(size, 0))
        if self != .unknown, let index = Self.slots.firstIndex(of: self), index < values.count {
            values[index] = 1
        }
        for (control, value) in controls where control.slot < values.count {
            values[control.slot] = min(max(value, 0), control.maximum) / control.maximum
        }
        return values
    }

    /// The decoder delivers block QPs (converted to the H.264 scale, see `source_qp`).
    var givesQP: Bool { self != .unknown }

    /// Suffix of a `-cond` package's frame cache for this codec vector.
    var cacheTag: String { rawValue }

    /// FFmpeg's codec name of the picture stream. MPEG-4 Part 2 (DivX, XviD) and the
    /// older Microsoft MPEG-4 (DivX 3) are mpeg4, MPEG-1 and MPEG-2 are mpeg2.
    static func detect(ffmpegName name: String) -> SourceCodec {
        switch name.lowercased() {
        case "h264": .h264
        case "mpeg4", "msmpeg4v1", "msmpeg4v2", "msmpeg4v3", "msmpeg4": .mpeg4
        case "mpeg1video", "mpeg2video": .mpeg2
        default: .unknown
        }
    }
}

/// A FiLM input behind the codec slots that the app sets with a slider. In training the degradation draws its value
/// (`DegradePlan.controls`), so a net trained with it lists it in `controls` of its config.
nonisolated enum FilmControl: String, CaseIterable, Identifiable, Sendable {
    /// How much blur the low got (Gaussian sigma in half-size pixels), the net undoes that much: sharpens.
    case sharpness
    /// How much edge enhancement the low got (unsharp mask amount), the net takes its halos out.
    case halo

    var id: String { rawValue }

    /// The controls of a config's `controls` list; unknown names are dropped.
    static func named(_ names: [String]?) -> [FilmControl] { (names ?? []).compactMap(FilmControl.init(rawValue:)) }

    var slot: Int { self == .sharpness ? 3 : 4 }
    /// Value at slot value 1; more is clamped.
    var maximum: Float { self == .sharpness ? 2 : 1.5 }
    var title: String { self == .sharpness ? "Schärfe" : "Halo entfernen" }
    /// Letter of the frame cache suffix: `s12` is sharpness 1.2.
    var letter: String { self == .sharpness ? "s" : "h" }

    var help: String {
        switch self {
        case .sharpness:
            "Wie viel das Modell schärfen soll. 0 entfernt nur Kompressionsartefakte, höhere Werte machen das Bild zusätzlich schärfer (Weichzeichner-Sigma 0 bis 2, das das Modell rückgängig macht). Wirkt nach dem Loslassen."
        case .halo:
            "Wie stark das Modell Kantenanhebung (dunkle und helle Säume an Kanten durch Nachschärfen) herausnehmen soll. 0 lässt sie, höhere Werte entfernen mehr. Wirkt nach dem Loslassen."
        }
    }
}

/// The codec menu: automatic follows the open film, the rest is fixed.
nonisolated enum CodecChoice: String, CaseIterable, Identifiable, Sendable {
    case auto, h264, mpeg4, mpeg2, unknown

    var id: String { rawValue }

    var fixed: SourceCodec? { SourceCodec(rawValue: rawValue) }

    var title: String { fixed?.title ?? "Automatisch" }

    func resolve(film: SourceCodec?) -> SourceCodec {
        fixed ?? film ?? .unknown
    }

    static func parse(_ text: String) -> CodecChoice? {
        switch text.lowercased() {
        case "auto", "automatisch": .auto
        case "h264", "avc", "x264": .h264
        case "mpeg4", "mpeg-4", "divx", "xvid": .mpeg4
        case "mpeg2", "mpeg-2", "mpeg1": .mpeg2
        case "unknown", "unbekannt": .unknown
        default: nil
        }
    }
}
