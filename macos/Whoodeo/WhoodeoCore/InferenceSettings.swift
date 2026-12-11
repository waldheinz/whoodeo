import Foundation

/// Everything that decides what the net computes for a film: the package and what goes into it besides the pictures.
/// The reference of a film is a frozen copy of this. New conditioning inputs are added here and then reach
/// the reference, its cache name and its label without a special case.
nonisolated struct InferenceSettings: Equatable, Sendable {
    var model: URL
    /// The codec fed to a FiLM package. Nil for a package without FiLM.
    var codec: SourceCodec?
    /// The values of the controls (`FilmControl`) the package was trained with. Empty for a package without any.
    var controls: [FilmControl: Float] = [:]

    /// Cache name suffix of this setting's archive, before the preprocessing: the inputs that change the pictures.
    var cacheTag: String? { Self.cacheTag(codec: codec, controls: controls) }

    /// `h264`, `h264-s7` for sharpness slider 0.7 (sigma 1.12), `h264-s7-fm3-ac15` with shape slider −0.3 and boost
    /// 0.15 too. A control at 0 adds nothing. The tag encodes the slider position, not the physical value. A value
    /// that is not a multiple of 0.1 is written in hundredths behind a `c` (`sc15` is 0.15, `ac15` is boost 0.15), a negative one gets an `m`.
    static func cacheTag(codec: SourceCodec?, controls: [FilmControl: Float]) -> String? {
        let levels = FilmControl.allCases.compactMap { control -> String? in
            let hundredths = Int(((controls[control] ?? control.sliderDefault) * 100).rounded())
            guard hundredths != 0 else { return nil }
            let sign = hundredths < 0 ? "m" : ""
            let size = abs(hundredths)
            return size % 10 == 0 ? "\(control.letter)\(sign)\(size / 10)" : "\(control.letter)\(sign)c\(size)"
        }
        let parts = [codec?.cacheTag].compactMap { $0 } + levels
        return parts.isEmpty ? nil : parts.joined(separator: "-")
    }

    /// Short text for the note next to a picture: the codec and the controls that are not 0.
    func label(title: String) -> String {
        var text = title
        if let codec { text += " · \(codec.title)" }
        for control in FilmControl.allCases {
            if let value = controls[control], value != 0 { text += String(format: " · %@ %.2f", control.title, value) }
        }
        return text
    }

    /// Stored form in the film list: control name to value. Nil or a missing name is 0.
    static func stored(_ controls: [FilmControl: Float]) -> [String: Float]? {
        let kept = Dictionary(uniqueKeysWithValues: controls.compactMap { key, value in
            value == key.sliderDefault ? nil : (key.rawValue, value)
        })
        return kept.isEmpty ? nil : kept
    }

    /// Reads a stored dictionary; unknown names are dropped, the values go to the slider grid.
    static func controls(from stored: [String: Float]?) -> [FilmControl: Float] {
        let stored = stored ?? [:]
        var values = Dictionary(uniqueKeysWithValues: FilmControl.allCases.map { ($0, $0.sliderDefault) })
        for (name, value) in stored {
            guard let control = FilmControl(rawValue: name) else { continue }
            values[control] = control.snap(value)
        }
        return values
    }
}
