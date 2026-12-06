import Foundation

/// The codec a latent_up with FiLM is told about, in the order of the condition vector's one-hot slots.
/// Unknown is all slots zero, not a slot of its own.
nonisolated enum SourceCodec: String, CaseIterable, Identifiable, Sendable {
    case h264, mpeg4, mpeg2, unknown

    var id: String { rawValue }

    /// One-hot slots of the condition vector.
    static let slots: [SourceCodec] = [.h264, .mpeg4, .mpeg2]

    var title: String {
        switch self {
        case .h264: "h264"
        case .mpeg4: "MPEG-4"
        case .mpeg2: "MPEG-2"
        case .unknown: "unbekannt"
        }
    }

    /// The condition vector (`FilmCondition`): codec slots, the slot of every control (`value / maximum`, clamped),
    /// and the size of the whole low picture.
    func vector(controls: [FilmControl: Float], lowHeight: Int) -> [Float] {
        var values = [Float](repeating: 0, count: FilmCondition.size)
        if let index = Self.slots.firstIndex(of: self) {
            values[index] = 1
        }
        for (control, value) in controls {
            values[control.slot] = min(max(value, 0), control.maximum) / control.maximum
        }
        values[FilmCondition.heightSlot] = FilmCondition.height(lowHeight)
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

/// The FiLM condition vector of a net: 3 codec slots (h264, mpeg4, mpeg2; all zero is unknown), sharpness, halo,
/// and the height of the whole low picture as log2(height / 416). 416 is the middle of the trained 240...720 on the log
/// scale, so the value stays within about ±0.8 there. A net with a condition takes exactly this vector.
nonisolated enum FilmCondition {
    static let size = 6
    static let heightSlot = 5
    static let heightCenter: Float = 416

    static func height(_ lowHeight: Int) -> Float { log2(Float(max(lowHeight, 1)) / heightCenter) }

    /// Refuses a package whose condition vector is not this one (an older net without the size input).
    static func require(_ size: Int?) throws {
        guard let size, size > 0, size != Self.size else { return }
        throw CLIError("Dieses Modell kennt die Bildgröße als Eingang nicht (\(size) statt \(Self.size) Bedingungswerte) und lässt sich nicht mehr laden.")
    }
}

/// A FiLM input behind the codec slots that the app sets with a slider. In training the degradation draws its
/// physical value (`DegradePlan.controls`); the app stores and tags the slider position, and `setCondition`
/// turns that into the physical value the net was trained with.
nonisolated enum FilmControl: String, CaseIterable, Identifiable, Sendable {
    /// How much blur the low got (Gaussian sigma in half-size pixels), the net undoes that much: sharpens.
    /// The slider is 0...1 in 0.05 steps (21 values); the net sees sigma = maximum · r².
    case sharpness
    /// How much edge enhancement the low got (unsharp mask amount), the net takes its halos out.
    case halo

    var id: String { rawValue }

    /// The controls of a config's `controls` list; unknown names are dropped.
    static func named(_ names: [String]?) -> [FilmControl] { (names ?? []).compactMap(FilmControl.init(rawValue:)) }

    var slot: Int { self == .sharpness ? 3 : 4 }
    /// Value at slot value 1; more is clamped.
    var maximum: Float { self == .sharpness ? 2 : 0.75 }
    /// Upper end of the slider. Sharpness is 0...1 (quadratic mapping to sigma); halo is 0...maximum (linear).
    var sliderEnd: Float { self == .sharpness ? 1 : maximum }
    var title: String { self == .sharpness ? "Schärfe" : "Halo entfernen" }
    var shortTitle: String { self == .sharpness ? "Schärfe" : "Halo" }
    /// Letter of the frame cache suffix: `s7` is slider 0.7 (for sharpness, sigma 0.98).
    var letter: String { self == .sharpness ? "s" : "h" }

    /// The slider moves in these steps, so a control has few values and all of them can be computed ahead.
    static let step: Float = 0.05

    /// Every position of the slider, from 0 to `sliderEnd`.
    var grid: [Float] { (0...Int((sliderEnd / Self.step).rounded())).map { Float($0) * Self.step } }

    /// The nearest slider position on the grid.
    func snap(_ value: Float) -> Float {
        Float(min(max((value / Self.step).rounded(), 0), (sliderEnd / Self.step).rounded())) * Self.step
    }

    /// Physical value the net was trained with: blur sigma or sharpen amount.
    func physical(slider t: Float) -> Float {
        let s = min(max(t, 0), sliderEnd)
        return self == .sharpness ? maximum * s * s : s
    }

    var help: String {
        switch self {
        case .sharpness:
            "Wie viel das Modell schärfen soll. 0 entfernt nur Kompressionsartefakte, höhere Werte machen das Bild zusätzlich schärfer. Die Skala ist quadratisch: bei 1 ist das Weichzeichner-Sigma 2 Pixel, bei 0,5 ist es 0,5. Beim Anfassen werden alle 21 Stufen für das aktuelle Bild vorberechnet, danach ist der Regler live."
        case .halo:
            "Wie stark das Modell Kantenanhebung (dunkle und helle Säume an Kanten durch Nachschärfen) herausnehmen soll. 0 lässt sie, höhere Werte entfernen mehr. Beim Anfassen werden alle Stufen für das aktuelle Bild vorberechnet, danach ist der Regler live."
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
