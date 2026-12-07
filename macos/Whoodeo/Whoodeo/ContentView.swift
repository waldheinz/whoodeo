import SwiftUI

struct ContentView: View {
    @EnvironmentObject private var session: Session
    @State private var swiftDrop = false
    @State private var viewDrop = false
    @State private var transportInset: CGFloat = 0
    @AppStorage("showPipeline") private var showPipeline = true
    @AppStorage("filmsExpanded") private var filmsExpanded = true
    @StateObject private var trainingBrowser = TrainingBrowser()

    var body: some View {
        Group {
            if session.mainPane == .models {
                TrainingView(browser: trainingBrowser)
            } else {
                filmSplit
            }
        }
        .toolbar {
            ToolbarItem(placement: .principal) {
                Picker("Ansicht", selection: $session.mainPane) {
                    Text("Filme").tag(MainPane.films)
                    Text("Modelle").tag(MainPane.models)
                }
                .pickerStyle(.segmented)
                .frame(minWidth: 180)
                .help("Filme oder Modelle")
            }
        }
        .onAppear { session.installKeys() }
        .onDrop(of: FilmDrop.dropTypes, isTargeted: $swiftDrop) { providers in
            FilmDrop.read(providers) { urls in
                Task { @MainActor in
                    _ = session.openFilms(urls)
                }
            }
            return true
        }
        .confirmationDialog(
            "„\(session.deleteName)“ in den Papierkorb legen?",
            isPresented: $session.confirmDelete,
            titleVisibility: .visible
        ) {
            Button("In den Papierkorb legen", role: .destructive) {
                session.deleteSelected()
            }
            Button("Abbrechen", role: .cancel) {}
        } message: {
            Text("Das Modell bleibt im Papierkorb, bis du es dort löschst.")
        }
        .confirmationDialog(
            "„\(session.removeName)“ aus der Liste entfernen?",
            isPresented: $session.confirmRemove,
            titleVisibility: .visible
        ) {
            Button("Entfernen", role: .destructive) {
                session.removeSelectedFilm()
            }
            Button("Abbrechen", role: .cancel) {}
        } message: {
            Text("Der Bildercache dieses Films wird gelöscht. Die Filmedatei bleibt.")
        }
    }

    private var filmSplit: some View {
        NavigationSplitView {
            sidebar
        } detail: {
            detail
        }
        .inspector(isPresented: $showPipeline) {
            // With its own toolbar item the inspector reaches up through the title bar like the
            // sidebar, and the toggle sits over it as a button of its own. The toolbar keeps the
            // item while the panel is closed, so it is the only toggle in both states.
            PipelinePanel()
                .inspectorColumnWidth(min: 260, ideal: 300, max: 400)
                .toolbar {
                    ToolbarSpacer(.flexible)
                    ToolbarItem {
                        pipelineToggle
                    }
                }
        }
        .navigationSplitViewStyle(.balanced)
        .toolbarBackgroundVisibility(.automatic, for: .windowToolbar)
    }

    private var sidebar: some View {
        VStack(spacing: 0) {
            currentModels
            List(selection: filmSelection) {
                Section(isExpanded: $filmsExpanded) {
                    FilmRows(
                        model: session.filmListModel,
                        onRetry: { session.retryExport(id: $0) },
                        onRemove: { session.askRemoveFilm($0) },
                        onMove: { session.moveFilms(from: $0, to: $1) }
                    )
                } header: {
                    Text("Filme")
                }
            }
            .listStyle(.sidebar)
            .onDeleteCommand {
                session.askRemoveFilm()
            }
            ScaleGauge(
                gauge: session.cacheGauge,
                session: session,
                realtime: session.realtimeRate,
                note: session.cacheNote
            )
        }
        .navigationSplitViewColumnWidth(min: 240, ideal: 280, max: 360)
    }

    /// Shows and hides the pipeline panel. Over the panel while it is open, at the right end otherwise.
    private var pipelineToggle: some View {
        Button {
            showPipeline.toggle()
        } label: {
            Label("Pipeline", systemImage: "sidebar.right")
        }
        .help("Pipeline ein- oder ausblenden: Quelle, Upscaler, Farbe & Licht")
    }

    private var currentModels: some View {
        VStack(spacing: 0) {
        Button {
            session.mainPane = .models
        } label: {
            VStack(alignment: .leading, spacing: 3) {
                Text(currentUpscalerTitle)
                    .font(.callout.weight(.medium))
                    .foregroundStyle(.primary)
                    .lineLimit(1)
                Text(currentUpscalerDetail)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                if let reference = session.selectedComparison {
                    Text("Referenz: \(session.comparisonLabel.isEmpty ? reference.detail : session.comparisonLabel)")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.horizontal, 14)
            .padding(.vertical, 10)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help("Zu Modelle wechseln")
        Divider()
        }
    }

    private var currentUpscalerTitle: String {
        if let model = session.selectedModel { return model.title }
        if session.facts != nil { return "Kein Upscaler" }
        return "Kein Film"
    }

    private var currentUpscalerDetail: String {
        if let model = session.selectedModel { return model.detail }
        if session.facts != nil { return "Ohne Hochskalierung" }
        return "Upscaler wird pro Film gewählt"
    }

    private var filmSelection: Binding<String?> {
        Binding(
            get: { session.filmSelection },
            set: { id in
                session.filmSelection = id
                if let id {
                    _ = session.showFilm(id: id)
                }
            }
        )
    }



    /// While the comparison is asked for: which model, or what keeps it from the screen.
    private var comparisonBadge: String? {
        guard session.wantedSource == .comparison else { return nil }
        let name = session.comparisonLabel
        if let error = session.comparisonError { return "Vergleich \(name): \(error)" }
        if session.screenSource == .comparison { return "Vergleich: \(name)" }
        if session.comparisonLoading { return "Vergleich \(name): Modell lädt …" }
        return "Vergleich \(name): rechnet Bild …"
    }

    private var detail: some View {
        GeometryReader { geo in
            let insets = geo.safeAreaInsets
            ZStack {
                if showsPicture {
                    ViewerHost(
                        zoom: session.zoomState,
                        pixelWidth: session.pixelWidth,
                        pixelHeight: session.pixelHeight,
                        fallbackTop: insets.top,
                        fallbackLeading: insets.leading,
                        fallbackBottom: max(insets.bottom, transportInset),
                        fallbackTrailing: insets.trailing,
                        onFilm: { _ = session.openFilms([$0]) },
                        onHover: { viewDrop = $0 },
                        onZoom: { fits, factor in
                            session.noteZoom(fits: fits, magnification: factor)
                        },
                        badge: comparisonBadge,
                        onAlternate: { session.showAlternate($0) },
                        onStage: { session.attachStage($0) }
                    )
                } else if session.loadingModel || (session.busy && !session.hasPicture) {
                    ProgressView(session.loadingModel ? "Modell wird geladen…" : "rechnet…")
                        .controlSize(.large)
                } else {
                    emptyState
                }
            }
            .frame(width: geo.size.width, height: geo.size.height)
        }
        .ignoresSafeArea()
        .overlay {
            if swiftDrop || viewDrop {
                dropHint
            }
        }
        .navigationTitle(session.filmTitle ?? "Whoodeo")
        .navigationSubtitle(session.modelLabel)
        .toolbar {
            ToolbarItem(placement: .primaryAction) {
                Toggle("Cache füllen", isOn: $session.fillCache)
                    .toggleStyle(.switch)
                    .controlSize(.small)
                    .padding(.horizontal, 6)
                    .help("Cache füllen für alle Filme. An: Der gezeigte Film wird mit seinen angewendeten Einstellungen komplett gerechnet, danach die Liste von oben nach unten. Aus: Nichts läuft im Hintergrund, nur das Abspielen eines angewendeten Films schreibt in den Cache. Entwürfe landen nie im Cache.")
            }
            ToolbarSpacer(.fixed)
            ToolbarItemGroup(placement: .primaryAction) {
                Button {
                    session.pickFilm()
                } label: {
                    Label("Film", systemImage: "film")
                }
                Button {
                    session.pickExport()
                } label: {
                    Label("Export", systemImage: "square.and.arrow.up")
                }
                .disabled(!session.canExport)
                if session.exporting {
                    Button {
                        session.cancelExport()
                    } label: {
                        Label("Abbrechen", systemImage: "xmark")
                    }
                }
            }
            // Film and export are one pill, the zoom another.
            ToolbarSpacer(.fixed)
            ToolbarItemGroup {
                ZoomSlider(zoom: session.zoomState, session: session, hasFilm: session.frameCount > 0)
                    .disabled(session.frameCount == 0)
            }
        }
        .safeAreaBar(edge: .bottom) {
            transportBar
                .padding(.horizontal, 14)
                .padding(.vertical, 8)
                .glassEffect(.regular, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
                .padding(.horizontal, 16)
                .padding(.bottom, 10)
                .background {
                    GeometryReader { proxy in
                        Color.clear.preference(key: TransportInsetKey.self, value: proxy.size.height)
                    }
                }
        }
        .onPreferenceChange(TransportInsetKey.self) { transportInset = $0 }
    }

    private var showsPicture: Bool {
        session.hasPicture
    }

    private var dropHint: some View {
        ZStack {
            Color.accentColor.opacity(0.14)
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(Color.accentColor, lineWidth: 2)
                .padding(8)
            Label("Film öffnen", systemImage: "film")
                .font(.title3)
                .padding(.horizontal, 14)
                .padding(.vertical, 8)
                .background(.regularMaterial, in: Capsule())
        }
        .allowsHitTesting(false)
    }

    private var emptyState: some View {
        ContentUnavailableView {
            Label(emptyHeading, systemImage: emptySymbol)
        } description: {
            Text(session.placeholder)
        } actions: {
            if session.failure == nil && session.frameCount == 0 {
                Button("Film öffnen…") { session.pickFilm() }
            }
        }
    }

    private var emptyHeading: String {
        if session.failure != nil { return "Das hat nicht geklappt" }
        if session.frameCount == 0 { return "Kein Film" }
        return "Whoodeo"
    }

    private var emptySymbol: String {
        if session.failure != nil { return "exclamationmark.triangle" }
        return "film"
    }

    private var transportBar: some View {
        HStack(spacing: 8) {
                transport("backward.end.fill") { session.scrub(session.inPoint) }
                transport("backward.frame.fill") { session.step(-1) }
                Button {
                    session.togglePlay()
                } label: {
                    Image(systemName: session.playing ? "pause.fill" : "play.fill")
                }
                .buttonStyle(.borderless)
                .disabled(session.frameCount == 0)
                transport("forward.frame.fill") { session.step(1) }
                transport("forward.end.fill") { session.scrub(session.outPoint) }
                TransportSlider(
                    playhead: session.playhead,
                    gauge: session.cacheGauge,
                    inPoint: session.inPoint,
                    count: session.frameCount == 0 ? 0 : session.outPoint - session.inPoint + 1,
                    onPreview: { session.preview($0 + session.inPoint) },
                    onCommit: { session.endPreview() }
                )
                TransportCounter(playhead: session.playhead, frameCount: session.frameCount)
                Divider()
                    .frame(height: 16)
                Button("Von hier") { session.markIn() }
                    .buttonStyle(.borderless)
                    .disabled(session.frameCount == 0)
                    .help("In-Punkt (I)")
                Button("Bis hier") { session.markOut() }
                    .buttonStyle(.borderless)
                    .disabled(session.frameCount == 0)
                    .help("Out-Punkt (O)")
                if session.hasRange {
                    Button {
                        session.clearRange()
                    } label: {
                        Label("Bereich \(session.inPoint + 1)–\(session.outPoint + 1)", systemImage: "xmark.circle.fill")
                            .font(.caption.monospacedDigit())
                    }
                    .buttonStyle(.borderless)
                    .foregroundStyle(.orange)
                    .help("Die Zeitleiste zeigt nur diesen Bereich, nicht den ganzen Film. Cache und Export arbeiten nur darin. Klicken hebt den Bereich auf.")
                } else {
                    Text("ganzer Film")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Divider()
                    .frame(height: 16)
                Button("Verwerfen") { session.discardSettings() }
                    .buttonStyle(.borderless)
                    .disabled(!session.canDiscard)
                    .help("Zurück zu den angewendeten Einstellungen. Ihr Cache bleibt erhalten.")
                Button("Anwenden") { session.applySettings() }
                    .disabled(!session.canApply)
                    .help(session.applyBlocker ?? "Legt Modell, Codec, Regler, Zeitstruktur und Bereich für diesen Film fest. Erst dann wird in den Cache gerechnet. Ein Cache mit anderen Einstellungen wird dabei gelöscht.")
        }
    }

    private func transport(_ symbol: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: symbol)
        }
        .buttonStyle(.borderless)
        .disabled(session.frameCount == 0)
    }
}

/// Rows of the film list. Observes only the list model, not the session's playhead or zoom.
private struct FilmRows: View {
    @ObservedObject var model: FilmListModel
    var onRetry: (String) -> Void
    var onRemove: (String) -> Void
    var onMove: (IndexSet, Int) -> Void

    var body: some View {
        ForEach(model.films) { film in
            filmRow(film)
        }
        .onMove { onMove($0, $1) }
    }

    private func filmRow(_ film: OpenFilm) -> some View {
        let state = model.rows[film.id] ?? .draft(applied: film.applied != nil)
        return HStack(alignment: .center, spacing: 6) {
            VStack(alignment: .leading, spacing: 2) {
                Text(film.name)
                    .lineLimit(1)
                Text(film.subtitle)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                if let fraction = state.fraction {
                    ProgressView(value: fraction)
                        .progressViewStyle(.linear)
                        .controlSize(.mini)
                        .padding(.top, 2)
                }
            }
            Spacer(minLength: 0)
            if let symbol = state.symbol {
                Image(systemName: symbol)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .help(state.help)
        .tag(film.id)
        .contextMenu {
            if film.exportError != nil {
                Button("Erneut exportieren") {
                    onRetry(film.id)
                }
            }
            Button("Aus der Liste entfernen", role: .destructive) {
                onRemove(film.id)
            }
        }
    }
}

/// Photos-style zoom slider. 100% is a system tick, so the mark and the thumb share one track.
private struct ZoomSlider: View {
    @ObservedObject var zoom: ZoomState
    let session: Session
    let hasFilm: Bool

    var body: some View {
        let percent = Int((zoom.magnification * 100).rounded())
        HStack(spacing: 6) {
            Button {
                session.chooseZoom(.fit)
            } label: {
                Image(systemName: "arrow.up.left.and.arrow.down.right")
            }
            .help("Einpassen")
            .accessibilityLabel("Einpassen")
            Text(zoomLabel(percent))
                .font(.caption.monospacedDigit())
                .foregroundStyle(zoom.zoomToFit ? .secondary : .primary)
                .frame(width: 64, alignment: .center)
            Slider(
                value: Binding(
                    get: { ZoomScale.position(for: zoom.magnification) },
                    set: { session.setSliderZoom($0) }
                ),
                in: 0...1
            ) {
                Text("Zoom")
            } ticks: {
                SliderTick(ZoomScale.hundred)
            }
            .controlSize(.small)
            .frame(width: 168)
            .help("Zoom. Der Strich ist 100 % und der Knopf rastet dort ein. Scrollrad und Trackpad zoomen und klicken beim Überqueren von 100 %. Ziehen verschiebt den Ausschnitt. Stillhalten zeigt das Original.")
        }
    }

    private func zoomLabel(_ percent: Int) -> String {
        if !hasFilm { return "–" }
        if zoom.zoomToFit { return "Passend" }
        return "\(percent) %"
    }
}

private struct TransportInsetKey: PreferenceKey {
    static var defaultValue: CGFloat = 0
    static func reduce(value: inout CGFloat, nextValue: () -> CGFloat) {
        value = max(value, nextValue())
    }
}

/// The picture. Observes the zoom, not the session: a slider step or a pinch updates this view and the zoom
/// control only, not the window.
private struct ViewerHost: View {
    @ObservedObject var zoom: ZoomState
    let pixelWidth: Int
    let pixelHeight: Int
    let fallbackTop: CGFloat
    let fallbackLeading: CGFloat
    let fallbackBottom: CGFloat
    let fallbackTrailing: CGFloat
    let onFilm: (URL) -> Void
    let onHover: (Bool) -> Void
    let onZoom: (Bool, CGFloat) -> Void
    let badge: String?
    let onAlternate: (Bool) -> Void
    let onStage: (PictureStage) -> Void

    var body: some View {
        Viewer(
            zoomToFit: zoom.zoomToFit,
            magnification: zoom.magnification,
            placement: zoom.placement,
            pixelWidth: pixelWidth,
            pixelHeight: pixelHeight,
            fallbackTop: fallbackTop,
            fallbackLeading: fallbackLeading,
            fallbackBottom: fallbackBottom,
            fallbackTrailing: fallbackTrailing,
            onFilm: onFilm,
            onHover: onHover,
            onZoom: onZoom,
            badge: badge,
            onAlternate: onAlternate,
            onStage: onStage
        )
    }
}

/// The frame slider with the playhead and the cache bar. Observes only those.
private struct TransportSlider: View {
    @ObservedObject var playhead: PlayheadState
    @ObservedObject var gauge: CacheGaugeState
    let inPoint: Int
    let count: Int
    let onPreview: (Int) -> Void
    let onCommit: () -> Void

    var body: some View {
        FrameSlider(
            index: playhead.index - inPoint,
            count: count,
            coverage: gauge.coverage,
            onPreview: onPreview,
            onCommit: onCommit
        )
    }
}

private struct TransportCounter: View {
    @ObservedObject var playhead: PlayheadState
    let frameCount: Int

    var body: some View {
        Text(frameCount == 0 ? "–" : "\(playhead.index + 1)/\(frameCount)")
            .font(.caption.monospacedDigit())
            .frame(width: 96, alignment: .trailing)
    }
}

/// The speed gauge in the sidebar. Observes the gauge, so the list and the panels stay as they are while it moves.
private struct ScaleGauge: View {
    @ObservedObject var gauge: CacheGaugeState
    let session: Session
    let realtime: Double
    let note: String?

    var body: some View {
        ScaleMeter(
            rate: gauge.scaleRate,
            realtime: realtime,
            remaining: session.scaleRemaining,
            work: "Cache",
            note: note
        )
    }
}

/// The track marks frames that are already in the archive. The thumb scrubs.
private struct FrameSlider: View {
    var index: Int
    var count: Int
    var coverage: Coverage
    var onPreview: (Int) -> Void
    var onCommit: () -> Void

    var body: some View {
        GeometryReader { geo in
            let width = geo.size.width
            let height = geo.size.height
            ZStack {
                Capsule()
                    .fill(Color.primary.opacity(0.16))
                    .frame(height: 4)
                CoverageBar(coverage: coverage)
                    .equatable()
                Circle()
                    .fill(Color.white)
                    .shadow(color: .black.opacity(0.35), radius: 0.5, y: 0.5)
                    .frame(width: 14, height: 14)
                    .position(x: thumbX(width: width), y: height / 2)
            }
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { value in
                        onPreview(frame(at: value.location.x, width: width))
                    }
                    .onEnded { _ in
                        onCommit()
                    }
            )
        }
        .frame(height: 22)
        .frame(maxWidth: .infinity)
        .opacity(count == 0 ? 0.4 : 1)
        .allowsHitTesting(count > 0)
        .accessibilityElement()
        .accessibilityLabel("Bild")
        .accessibilityValue("\(shownNumber) von \(max(count, 1))\(coverage.contains(index) ? ", im Cache" : "")")
        .help("Farbig hinterlegt ist schon gerechnet. Ziehen zeigt vorhandene Bilder. Liegt der Regler kurz still, wird das Bild gerechnet.")
        .accessibilityAdjustableAction { direction in
            switch direction {
            case .increment: onPreview(min(index + 1, max(count - 1, 0)))
            case .decrement: onPreview(max(index - 1, 0))
            default: break
            }
        }
    }

    private var shownNumber: Int { count == 0 ? 0 : index + 1 }

    private func thumbX(width: CGFloat) -> CGFloat {
        guard count > 1, width > 0 else { return width / 2 }
        let fraction = CGFloat(index) / CGFloat(count - 1)
        return min(max(fraction * width, 7), width - 7)
    }

    private func frame(at x: CGFloat, width: CGFloat) -> Int {
        guard count > 1, width > 0 else { return 0 }
        let fraction = min(max(x / width, 0), 1)
        return Int((fraction * CGFloat(count - 1)).rounded())
    }
}

/// The blue spans. Kept off the playhead, so moving through the film does not rebuild them.
private struct CoverageBar: View, Equatable {
    var coverage: Coverage

    var body: some View {
        Canvas { context, size in
            let path = cachedPath(width: size.width, height: size.height)
            context.fill(path, with: .color(.accentColor))
        }
        .frame(height: 4)
    }

    private func cachedPath(width: CGFloat, height: CGFloat) -> Path {
        var path = Path()
        let pixels = Int(width.rounded(.down))
        guard coverage.count > 0, pixels > 1 else { return path }
        let barY = (height - 4) / 2
        var x = 0
        while x < pixels {
            if coverage.any(from: frameIndex(x, pixels: pixels), until: frameIndex(x + 1, pixels: pixels)) {
                var end = x + 1
                while end < pixels {
                    let start = frameIndex(end, pixels: pixels)
                    let upper = frameIndex(end + 1, pixels: pixels)
                    if !coverage.any(from: start, until: upper) { break }
                    end += 1
                }
                path.addRoundedRect(
                    in: CGRect(x: CGFloat(x), y: barY, width: CGFloat(max(end - x, 1)), height: 4),
                    cornerSize: CGSize(width: 2, height: 2)
                )
                x = end
            } else {
                x += 1
            }
        }
        return path
    }

    private func frameIndex(_ pixel: Int, pixels: Int) -> Int {
        guard coverage.count > 0, pixels > 0 else { return 0 }
        return min(coverage.count, pixel * coverage.count / pixels)
    }
}

/// How a film's row looks: a small symbol at the right, a thin bar while work runs, the reason as a tooltip.
extension FilmState {
    var symbol: String? {
        switch self {
        case .draft, .computing, .exporting: nil
        case .waiting: "circle.dashed"
        case .computed: "checkmark.circle"
        case .exported: "checkmark.circle.fill"
        case .exportFailed: "exclamationmark.triangle"
        case .skipped: "exclamationmark.circle"
        }
    }

    var fraction: Double? {
        switch self {
        case .computing(let done), .exporting(let done): done
        default: nil
        }
    }

    var help: String {
        switch self {
        case .draft(let applied):
            applied
                ? "Entwurf: geänderte Einstellungen, noch nicht angewendet. Es wird nichts in den Cache gerechnet."
                : "Entwurf: Einstellungen noch nicht angewendet. Es wird nichts in den Cache gerechnet."
        case .waiting: "Angewendet, wartet auf die Berechnung."
        case .computing(let done): "Rechnet: \(min(99, Int(done * 100))) %"
        case .computed: "Fertig gerechnet."
        case .exporting(let done): "Exportiert: \(Int(done * 100)) %"
        case .exported: "Fertig gerechnet und exportiert."
        case .exportFailed(let reason): "Export fehlgeschlagen: \(reason). Rechtsklick: Erneut exportieren."
        case .skipped(let reason): "Übersprungen: \(reason)"
        }
    }
}
