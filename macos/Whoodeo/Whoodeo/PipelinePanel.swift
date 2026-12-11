import SwiftUI

/// The right-hand panel: what happens to the film on its way to the screen, top to bottom.
/// Source and preprocessing feed the upscaler; light and color work on its output, live.
struct PipelinePanel: View {
    @EnvironmentObject private var session: Session
    @State private var showsPlan = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                source
                Divider()
                upscaler
                Divider()
                color
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 12)
        }
        .scrollIndicators(.automatic)
        .disabled(session.facts == nil)
    }

    private var source: some View {
        VStack(alignment: .leading, spacing: 8) {
            header("Quelle")
            Button("Automatisch einstellen") { session.detectTiming() }
                .controlSize(.small)
                .disabled(session.facts == nil || session.decimateProgress != nil)
                .help("Misst den Film einmal und belegt die Zeitstruktur so gut wir es können: doppelte Bilder (6er- oder 5er-Takt) werden verworfen, sodass 5 von 6 (4 von 5) Bildern bleiben. Ohne klaren Takt bleibt der Film, wie er ist. Modell und Farbe bleiben unangetastet.")
            Picker("Zeitstruktur", selection: Binding(
                get: { session.preprocess.timing },
                set: { session.setTiming($0) }
            )) {
                ForEach(TimingMode.allCases) { mode in
                    Text(mode.title).tag(mode)
                }
            }
            .pickerStyle(.segmented)
            .disabled(session.facts == nil)
            .help("An folgt dem erkannten Zeitplan. Aus zeigt die Originaldatei, der Plan bleibt erhalten.")
            if let progress = session.decimateProgress {
                ProgressView(value: progress) {
                    Text("Misst Zeitstruktur …")
                }
                .controlSize(.small)
                .font(.caption)
            } else if session.facts != nil {
                Text(sourceSummary)
                    .font(.caption)
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                if let warning = TimePlanSheet.warning(session.timePlan) {
                    Label(warning, systemImage: "exclamationmark.triangle")
                        .font(.caption)
                        .foregroundStyle(.orange)
                }
                if session.timePlan != nil {
                    Button("Zeitstruktur-Details …") { showsPlan = true }
                        .controlSize(.small)
                }
            }
        }
        .sheet(isPresented: $showsPlan) {
            TimePlanSheet()
                .environmentObject(session)
        }
    }

    private var upscaler: some View {
        let filmID = session.scriptCurrentFilmID
        return VStack(alignment: .leading, spacing: 8) {
            header("Upscaler")
            Picker("Modell", selection: Binding(
                get: { session.upscalerPath(for: filmID) },
                set: { session.chooseUpscaler(path: $0, filmID: filmID) }
            )) {
                Text("Kein Upscaler").tag("")
                ForEach(session.library) { model in
                    Text(model.title).tag(WhoodeoDB.relativeModelPath(of: model.url))
                }
                if let path = session.unresolvedUpscalerPath(for: filmID) {
                    Text("Modell wird geladen…").tag(path)
                }
            }
            .pickerStyle(.menu)
            .disabled(filmID.isEmpty || session.facts == nil)
            .id("upscaler-\(filmID)")
            .help("Das Modell, mit dem dieser Film hochskaliert wird. Kein Upscaler zeigt und exportiert den Film in Originalgröße, zum Beispiel nur mit reparierter Zeitstruktur.")
            Picker("Quell-Codec", selection: Binding(
                get: { session.codecChoice },
                set: { session.changeCodec($0) }
            )) {
                ForEach(CodecChoice.allCases) { choice in
                    Text(codecTitle(choice)).tag(choice)
                }
            }
            .pickerStyle(.menu)
            .disabled(!session.codecSelectable)
            .help(codecHelp)
            ForEach(FilmControl.allCases) { control in
                ControlSlider(control: control)
                    .id("\(control.rawValue)-\(filmID)")
            }
            HStack {
                Button("Als Referenz") { session.setReferenceToCurrent() }
                    .disabled(session.currentSettings == nil || session.referenceIsCurrent)
                    .help("Friert Modell, Quell-Codec und Regler, wie sie jetzt eingestellt sind, als Referenz dieses Films ein. Ein Klick ins Standbild zeigt dann deren Hochskalierung statt des Originals. Danach kannst du oben alles frei verstellen, die Referenz bleibt, wie sie ist.")
                Button("Referenz entfernen") { session.setReference(nil, filmID: filmID) }
                    .disabled(session.reference == nil)
            }
            .controlSize(.small)
            if session.reference != nil, !session.comparisonLabel.isEmpty {
                Text("Referenz: \(session.comparisonLabel)")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
            }
            if !session.modelLabel.isEmpty {
                Text(session.modelLabel)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
    }

    private var color: some View {
        VStack(alignment: .leading, spacing: 10) {
            header("Farbe & Licht")
            ToneCurveView(grade: $session.grade)
                .frame(maxWidth: .infinity)
            GradeSlider(title: "Schatten", value: $session.grade.shadows, range: ColorGrade.shadowRange,
                        help: "Hellt dunkle Bereiche auf (+) oder vertieft sie (−).")
            GradeSlider(title: "Lichter", value: $session.grade.highlightCorrection, range: ColorGrade.highlightRange,
                        help: "Holt Zeichnung in hellen Bereichen zurück. 0 lässt sie, wie sie sind.")
            GradeSlider(title: "Dynamik", value: $session.grade.vibrance, range: ColorGrade.vibranceRange,
                        help: "Natürliche Sättigung: hebt blasse Farben an und schont Hauttöne.")
            GradeSlider(title: "Wärme", value: $session.grade.warmth, range: ColorGrade.warmthRange, digits: 3,
                        help: "Weißabgleich über Hauttöne: + wärmer (orange), − kühler (blau).")
            GradeSlider(title: "Tönung", value: $session.grade.tint, range: ColorGrade.tintRange, digits: 3,
                        help: "Weißabgleich über Hauttöne: + Richtung Magenta, − Richtung Grün.")
            HStack {
                Button {
                    session.autoGrade()
                } label: {
                    if session.estimatingGrade {
                        ProgressView().controlSize(.small)
                    } else {
                        Text("Auto")
                    }
                }
                .disabled(session.facts == nil || session.estimatingGrade)
                .help("Apples automatische Bildverbesserung (wie in Fotos) für das gezeigte Bild, mit Gesichtserkennung. Die Werte landen exakt in Kurve und Reglern und lassen sich weiter verstellen.")
                Spacer()
                Button("Zurücksetzen") {
                    session.resetGrade()
                }
                .disabled(session.grade.isNeutral)
            }
            .controlSize(.small)
            Text("Wirkt auf Vorschau und Export. Der Bildercache bleibt, wie er ist.")
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    /// Section header in the type of the sidebar's section headers. The order is the flow, top to bottom.
    private func header(_ title: String) -> some View {
        Text(title)
            .font(.subheadline.weight(.semibold))
            .foregroundStyle(.secondary)
    }

    private var sourceSummary: String {
        guard let facts = session.facts else { return "–" }
        let rate = { (fps: Double) in fps.formatted(.number.precision(.fractionLength(0...3))) }
        let frames = facts.count.formatted(.number)
        var text = facts.cycle == nil && facts.fps == facts.sourceFps
            ? "\(rate(facts.fps)) fps · \(frames) Bilder"
            : "\(rate(facts.sourceFps)) → \(rate(facts.fps)) fps · \(frames) Bilder"
        if !session.decimateNote.isEmpty { text += " · \(session.decimateNote)" }
        return text
    }

    /// "Automatisch (h264)" names what automatic picks for the open film.
    private func codecTitle(_ choice: CodecChoice) -> String {
        guard choice == .auto else { return choice.title }
        return "Automatisch (\(session.automaticCodec?.title ?? "Codec wählen"))"
    }

    private var codecHelp: String {
        guard session.selectedModel != nil else {
            return "Ohne Upscaler gibt es keine Codec-Bedingung."
        }
        guard session.selectedModel?.hasCodecs == true else {
            return "Dieses Modell hat keine Codec-Bedingung."
        }
        let film = session.filmCodec.map { "Film: \($0.title)" } ?? "kein Film"
        let active = session.activeCodec.map { "aktiv: \($0.title)" } ?? "kein Codec"
        return "Codec, auf den der Upscaler eingestellt ist. \(film) · \(active)"
    }
}

/// One grade control: title, value, and a slider. A double-click on the value sets it back to 0.
private struct GradeSlider: View {
    var title: String
    @Binding var value: Double
    var range: ClosedRange<Double>
    var digits = 2
    var help: String

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(title)
                Spacer()
                Text(label)
                    .monospacedDigit()
                    .foregroundStyle(isNeutral ? .secondary : .primary)
                    .onTapGesture(count: 2) { value = 0 }
                    .help("Doppelklick setzt den Wert zurück.")
            }
            Slider(value: Binding(
                get: { min(max(value, range.lowerBound), range.upperBound) },
                set: { value = $0 }
            ), in: range)
            .controlSize(.small)
            .labelsHidden()
        }
        .help(help)
    }

    private var isNeutral: Bool { abs(value) < 0.0005 }

    private var label: String {
        let text = value.formatted(.number.precision(.fractionLength(digits)))
        if isNeutral { return 0.0.formatted(.number.precision(.fractionLength(digits))) }
        return value > 0 ? "+" + text : text
    }
}

/// Slider of a FiLM control (`FilmControl`), in grid steps. Only for a package trained with it. Touching it computes
/// the frame on screen for every value ahead into memory; each step shows its picture at once, or computed first in line.
/// A step changes the cache key, which makes the film a draft until it is applied.
private struct ControlSlider: View {
    @EnvironmentObject private var session: Session
    var control: FilmControl
    @State private var draft = 0.0
    @State private var dragging = false

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(control.title)
                Spacer()
                Text(draft, format: .number.precision(.fractionLength(2)))
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
            }
            Slider(value: $draft, in: Double(control.sliderStart)...Double(control.sliderEnd), step: Double(control.step)) { editing in
                dragging = editing
                if editing { session.beginPreload(control) }
            }
        }
        .disabled(!session.controlSelectable(control))
        .onAppear { draft = Double(session.controls[control] ?? control.sliderDefault) }
        .onChange(of: draft) { _, value in session.changeControl(control, Float(value)) }
        .onChange(of: session.controls[control]) { _, value in
            if !dragging { draft = Double(value ?? control.sliderDefault) }
        }
        .help(session.controlSelectable(control)
              ? control.help
              : "Dieses Modell hat diesen Regler nicht. Nur Modelle, die damit trainiert wurden, haben ihn.")
    }
}
