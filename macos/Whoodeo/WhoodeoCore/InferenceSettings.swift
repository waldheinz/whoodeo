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

    /// `h264`, `h264-s12` for sharpness 1.2, `h264-s12-h5` with halo 0.5 too. A control at 0 adds nothing.
    static func cacheTag(codec: SourceCodec?, controls: [FilmControl: Float]) -> String? {
        let levels = FilmControl.allCases.compactMap { control -> String? in
            let value = controls[control] ?? 0
            return value > 0 ? "\(control.letter)\(Int((value * 10).rounded()))" : nil
        }
        let parts = [codec?.cacheTag].compactMap { $0 } + levels
        return parts.isEmpty ? nil : parts.joined(separator: "-")
    }

    /// Short text for the note next to a picture: the codec and the controls that are not 0.
    func label(title: String) -> String {
        var text = title
        if let codec { text += " · \(codec.title)" }
        for control in FilmControl.allCases {
            if let value = controls[control], value > 0 { text += String(format: " · %@ %.1f", control.title, value) }
        }
        return text
    }
}
