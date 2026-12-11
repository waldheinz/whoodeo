import Foundation

/// The codec a latent_up with FiLM is told about, in the order of the condition vector's one-hot slots: always exactly one.
nonisolated enum SourceCodec: String, CaseIterable, Identifiable, Sendable {
    case h264, mpeg4, mpeg2

    var id: String { rawValue }

    /// One-hot slots of the condition vector.
    static let slots: [SourceCodec] = [.h264, .mpeg4, .mpeg2]

    var title: String {
        switch self {
        case .h264: "h264"
        case .mpeg4: "MPEG-4"
        case .mpeg2: "MPEG-2"
        }
    }

    /// The condition vector (`FilmCondition`): codec slots, the slot of every control (`FilmControl.slotValue` of its
    /// physical value; a missing control is neutral) and the size of the whole low picture.
    func vector(controls: [FilmControl: Float], lowHeight: Int) -> [Float] {
        var values = [Float](repeating: 0, count: FilmCondition.size)
        if let index = Self.slots.firstIndex(of: self) {
            values[index] = 1
        }
        for (control, value) in controls {
            values[control.slot] = control.slotValue(value)
        }
        values[FilmCondition.heightSlot] = FilmCondition.height(lowHeight)
        return values
    }

    /// Suffix of a `-cond` package's frame cache for this codec vector.
    var cacheTag: String { rawValue }

    /// FFmpeg's codec name of the picture stream. MPEG-4 Part 2 (DivX, XviD) and the
    /// older Microsoft MPEG-4 (DivX 3, msmpeg4) are mpeg4, MPEG-1 and MPEG-2 are mpeg2 (MPEG-1 is the earlier form of
    /// MPEG-2 and is not trained on its own). WMV has no codec of its own: WMV 7/8 (wmv1, wmv2) are MPEG-4 based and
    /// map to mpeg4, WMV 9 and VC-1 (wmv3, vc1) use a deblocking loop like H.264 and map to h264. Nil for a codec
    /// without a mapping: the user then picks the codec in the menu.
    static func detect(ffmpegName name: String) -> SourceCodec? {
        switch name.lowercased() {
        case "h264", "wmv3", "vc1": .h264
        case "mpeg4", "msmpeg4v1", "msmpeg4v2", "msmpeg4v3", "msmpeg4", "wmv1", "wmv2": .mpeg4
        case "mpeg1video", "mpeg2video": .mpeg2
        default: nil
        }
    }
}

/// The FiLM condition vector of a net: 3 codec slots (one-hot h264, mpeg4, mpeg2), the three blur controls
/// (`FilmControl`: sharpness, shape, boost; each 0 when neutral) and the height of the whole low picture as
/// log2(height / 416). 416 is the middle of the trained 240...720 on the log scale, so the value stays within about
/// ±0.8 there. A net with a condition takes exactly this vector.
nonisolated enum FilmCondition {
    static let size = 7
    static let heightSlot = 6
    static let heightCenter: Float = 416

    static func height(_ lowHeight: Int) -> Float { log2(Float(max(lowHeight, 1)) / heightCenter) }

    /// Refuses a package whose condition vector is not this one.
    static func require(_ size: Int?) throws {
        guard let size, size > 0, size != Self.size else { return }
        throw CLIError("Dieses Modell hat einen anderen Bedingungsvektor (\(size) statt \(Self.size) Werte) und lässt sich nicht mehr laden.")
    }
}

/// A FiLM input behind the codec slots that the app sets with a slider. They describe the blur stage of the degradation,
/// whose MTF is exp(−(f/fc)^p) · (1 + a·(1 − exp(−(f/fb)²))) with fb = f50 / 2 (`degrade_blur`). `b` is the peak of that
/// MTF above 1; a is found from (sigma, p, b) by bisection. In training the
/// degradation draws the physical values (`DegradePlan.controls`); the app stores and tags the slider position, and
/// `setCondition` turns that into the physical value the net was trained with.
nonisolated enum FilmControl: String, CaseIterable, Identifiable, Sendable {
    /// Sigma of the blur (the Gaussian sigma with the same MTF50, in half-size pixels): the net sharpens that much.
    /// Slider 0...1 in 0.025 steps, sigma = 1.6 · r (linear). Default 0.375 (sigma 0.6).
    case sharpness
    /// Shape p of the MTF: 2 is Gaussian, more is a steeper cut with ringing. Slider −1...1 in 0.1 steps, 0 is the
    /// neutral p 2.75, the ends are the ends of the training range, p 1.2 and 12 (log scale on each side).
    case shape
    /// Boost b: the MTF peak above 1 (max M(f) − 1, edge enhancement); the net takes it out. Slider 0...0.2 in 0.01 steps,
    /// the value is b itself.
    case boost

    var id: String { rawValue }

    /// The controls of a config's `controls` list; unknown names are dropped.
    static func named(_ names: [String]?) -> [FilmControl] { (names ?? []).compactMap(FilmControl.init(rawValue:)) }

    var slot: Int {
        switch self {
        case .sharpness: 3
        case .shape: 4
        case .boost: 5
        }
    }

    /// Physical range the net is trained on; recipes must stay inside, more is clamped.
    var range: ClosedRange<Float> {
        switch self {
        case .sharpness: 0...1.6
        case .shape: 1.2...12
        case .boost: 0...0.2
        }
    }

    /// The physical value of a neutral slider (0).
    var neutral: Float { self == .shape ? Self.neutralShape : 0 }
    static let neutralShape: Float = 2.75

    /// Slot value of a physical value: sigma / 1.6, ln(p / 2.75), b / 0.2. Neutral is 0.
    func slotValue(_ physical: Float) -> Float {
        let v = min(max(physical, range.lowerBound), range.upperBound)
        switch self {
        case .sharpness, .boost: return v / range.upperBound
        case .shape: return log(v / Self.neutralShape)
        }
    }

    /// The physical value behind a slot value (inverse of `slotValue`).
    func physical(slot value: Float) -> Float {
        self == .shape ? Self.neutralShape * exp(value) : value * range.upperBound
    }

    var sliderStart: Float { self == .shape ? -1 : 0 }
    var sliderEnd: Float { self == .boost ? range.upperBound : 1 }
    /// The slider moves in these steps, so a control has few values and all of them can be computed ahead.
    var step: Float { self == .shape ? 0.1 : self == .boost ? 0.01 : 0.025 }
    var title: String {
        switch self {
        case .sharpness: "Schärfe"
        case .shape: "Form"
        case .boost: "Anhebung"
        }
    }
    var shortTitle: String { title }
    /// Letter of the frame cache suffix: `s7` is sharpness slider 0.7, `fm3` shape slider −0.3.
    var letter: String {
        switch self {
        case .sharpness: "s"
        case .shape: "f"
        case .boost: "a"
        }
    }

    /// Slider position of a film without a stored value. Sharpness: the peak of the training distribution, sigma 0.6 = 1.6 · 0.375.
    var sliderDefault: Float { self == .sharpness ? 0.375 : 0 }

    /// Every position of the slider, from `sliderStart` to `sliderEnd`.
    var grid: [Float] {
        let n = Int(((sliderEnd - sliderStart) / step).rounded())
        return (0...n).map { sliderStart + Float($0) * step }
    }

    /// The nearest slider position on the grid.
    func snap(_ value: Float) -> Float {
        let n = ((sliderEnd - sliderStart) / step).rounded()
        let k = min(max(((value - sliderStart) / step).rounded(), 0), n)
        let snapped = sliderStart + k * step
        return abs(snapped) < step / 2 ? 0 : snapped
    }

    /// Physical value the net was trained with for a slider position.
    func physical(slider t: Float) -> Float {
        let s = min(max(t, sliderStart), sliderEnd)
        switch self {
        case .sharpness: return range.upperBound * s
        case .shape:
            let end = s < 0 ? range.lowerBound : range.upperBound
            return Self.neutralShape * pow(end / Self.neutralShape, abs(s))
        case .boost: return s
        }
    }

    var help: String {
        switch self {
        case .sharpness:
            "Wie viel Unschärfe das Modell herausrechnen soll. 0 entfernt nur Kompressionsartefakte, höhere Werte machen das Bild zusätzlich schärfer. Die Skala ist linear: bei 1 ist das Unschärfe-Sigma 1,6 Pixel, bei 0,5 ist es 0,8. Beim Anfassen werden alle 41 Stufen für das aktuelle Bild vorberechnet, danach ist der Regler live."
        case .shape:
            "Form der Unschärfe. 0 ist die übliche Form (p 2,75), links weicher auslaufend (bis p 1,2), rechts ein steiler Abfall mit leichtem Nachschwingen an Kanten (bis p 12). Wirkt nur zusammen mit Schärfe über 0. Beim Anfassen werden alle Stufen für das aktuelle Bild vorberechnet."
        case .boost:
            "Wie stark das Modell eine Kantenanhebung (Nachschärfen, helle und dunkle Säume an Kanten) herausnehmen soll. 0 lässt sie, der Wert ist die Spitze der MTF über 1 (bei 0,2 also MTF 1,2). Wirkt nur zusammen mit Schärfe über 0. Beim Anfassen werden alle 21 Stufen für das aktuelle Bild vorberechnet."
        }
    }
}

/// The codec menu: automatic follows the open film, the rest is fixed.
nonisolated enum CodecChoice: String, CaseIterable, Identifiable, Sendable {
    case auto, h264, mpeg4, mpeg2

    var id: String { rawValue }

    var fixed: SourceCodec? { SourceCodec(rawValue: rawValue) }

    var title: String { fixed?.title ?? "Automatisch" }

    /// Nil when automatic and the film's codec has no mapping (`SourceCodec.detect`).
    func resolve(film: SourceCodec?) -> SourceCodec? {
        fixed ?? film
    }

    static func parse(_ text: String) -> CodecChoice? {
        switch text.lowercased() {
        case "auto", "automatisch": .auto
        case "h264", "avc", "x264": .h264
        case "mpeg4", "mpeg-4", "divx", "xvid": .mpeg4
        case "mpeg2", "mpeg-2", "mpeg1": .mpeg2
        default: nil
        }
    }
}
