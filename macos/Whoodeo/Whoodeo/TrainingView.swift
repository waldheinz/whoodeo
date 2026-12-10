import Charts
import Combine
import SwiftUI

/// Stammbaum der Läufe und Live-Trainingskurven, im Modelle-Modus des Hauptfensters.
struct TrainingView: View {
    @EnvironmentObject private var session: Session
    @ObservedObject var browser: TrainingBrowser
    @AppStorage("trainingMetric") private var metric = "total"
    @AppStorage("trainingEMA") private var smooth = true
    @AppStorage("trainingLogScale") private var logScale = false
    @State private var deleteTarget: CheckpointRecord?
    @State private var deleteOlderTarget: RunRecord?
    @State private var stopTarget: RunRecord?
    @State private var decayTarget: RunRecord?
    @State private var deleteRunTarget: RunRecord?
    @State private var startRequest: TrainStartRequest?
    @State private var renameTarget: RunRecord?
    @State private var renameText = ""

    var body: some View {
        NavigationSplitView {
            tree
                .navigationSplitViewColumnWidth(min: 280, ideal: 360, max: 520)
        } detail: {
            detail
        }
        .navigationSplitViewStyle(.balanced)
        .toolbar {
            ToolbarItem(placement: .automatic) {
                Button {
                    startRequest = newRunRequest()
                } label: {
                    Label("Neuer Lauf", systemImage: "plus")
                }
                .help("Neues Training von Grund auf starten")
            }
            ToolbarItem(placement: .automatic) {
                Button {
                    browser.refresh(immediately: true)
                } label: {
                    Label("Aktualisieren", systemImage: "arrow.clockwise")
                }
                .help("Jetzt aus der Datenbank lesen")
            }
        }
        .sheet(item: $startRequest) { request in
            TrainStartSheet(
                request: request,
                existingNames: browser.runNames,
                trainingRunning: browser.anyRunning,
                onLaunch: launch
            )
        }
        .onAppear { browser.start() }
        .onDisappear { browser.stop() }
        .onChange(of: browser.selection) { _, _ in
            browser.onSelectionChange()
        }
        .alert(
            "Checkpoint \(deleteTarget.map { "Schritt \($0.step)" } ?? "") löschen?",
            isPresented: Binding(
                get: { deleteTarget != nil },
                set: { if !$0 { deleteTarget = nil } }
            )
        ) {
            Button("Löschen", role: .destructive) {
                if let target = deleteTarget {
                    browser.deleteCheckpoint(target)
                }
                deleteTarget = nil
            }
            Button("Abbrechen", role: .cancel) { deleteTarget = nil }
        } message: {
            Text("Der Checkpoint, seine Dateien unter Models und die zugeordneten Caches werden gelöscht. Das lässt sich nicht rückgängig machen.")
        }
        .alert(
            deleteOlderTitle,
            isPresented: Binding(
                get: { deleteOlderTarget != nil },
                set: { if !$0 { deleteOlderTarget = nil } }
            )
        ) {
            Button("Löschen", role: .destructive) {
                if let run = deleteOlderTarget {
                    browser.deleteOlderCheckpoints(of: run.id)
                }
                deleteOlderTarget = nil
            }
            Button("Abbrechen", role: .cancel) { deleteOlderTarget = nil }
        } message: {
            Text(deleteOlderMessage)
        }
        .alert(
            "Lauf nach dem aktuellen Schritt pausieren und einen Checkpoint speichern?",
            isPresented: Binding(
                get: { stopTarget != nil },
                set: { if !$0 { stopTarget = nil } }
            )
        ) {
            Button("Lauf stoppen") {
                if let run = stopTarget {
                    browser.requestStop(run)
                }
                stopTarget = nil
            }
            Button("Abbrechen", role: .cancel) { stopTarget = nil }
        }
        .alert(
            "Lernrate ausklingen lassen und den Lauf danach beenden?",
            isPresented: Binding(
                get: { decayTarget != nil },
                set: { if !$0 { decayTarget = nil } }
            )
        ) {
            Button("Ausklingen lassen") {
                if let run = decayTarget {
                    browser.requestDecay(run)
                }
                decayTarget = nil
            }
            Button("Abbrechen", role: .cancel) { decayTarget = nil }
        }
        .alert(
            deleteRunTitle,
            isPresented: Binding(
                get: { deleteRunTarget != nil },
                set: { if !$0 { deleteRunTarget = nil } }
            )
        ) {
            if let run = deleteRunTarget, browser.childRuns(of: run.id).isEmpty {
                Button("Lauf löschen", role: .destructive) {
                    browser.deleteRun(run)
                    deleteRunTarget = nil
                }
            }
            Button("Abbrechen", role: .cancel) { deleteRunTarget = nil }
        } message: {
            Text(deleteRunMessage)
        }
        .alert(
            "Lauf umbenennen",
            isPresented: Binding(
                get: { renameTarget != nil },
                set: { if !$0 { renameTarget = nil } }
            )
        ) {
            TextField("Anzeigename", text: $renameText, prompt: Text(renameTarget?.inheritedName ?? ""))
            Button("Umbenennen") {
                if let run = renameTarget { browser.rename(run, label: renameText) }
                renameTarget = nil
            }
            .keyboardShortcut(.defaultAction)
            Button("Abbrechen", role: .cancel) { renameTarget = nil }
        } message: {
            if let run = renameTarget {
                Text("Technischer Name: \(run.name). Leer lassen, um „\(run.inheritedName)“ zu übernehmen.")
            }
        }
    }

    private func beginRename(_ run: RunRecord) {
        renameText = run.label ?? ""
        renameTarget = run
    }

    private var deleteRunTitle: String {
        guard let run = deleteRunTarget else { return "Lauf löschen?" }
        if !browser.childRuns(of: run.id).isEmpty {
            return "Lauf „\(run.displayName)“ kann nicht gelöscht werden"
        }
        return "Lauf „\(run.displayName)“ löschen?"
    }

    private var deleteRunMessage: String {
        guard let run = deleteRunTarget else { return "" }
        let children = browser.childRuns(of: run.id)
        if !children.isEmpty {
            let names = children.map(\.displayName).joined(separator: ", ")
            return "Dieser Lauf hat Kind-Läufe (\(names)). Bitte zuerst die Kind-Läufe löschen."
        }
        var text = "Der Lauf, alle seine Checkpoints, Optimizer-Dateien und zugehörigen Caches werden unwiderruflich gelöscht."
        if run.status == "imported" {
            text += " Der Lauf ist importiert."
        }
        return text
    }

    private var deleteOlderTitle: String {
        guard let run = deleteOlderTarget else { return "Ältere Checkpoints löschen?" }
        let count = browser.olderCheckpoints(of: run.id).count
        if count == 1 { return "1 älteren Checkpoint löschen?" }
        return "\(count) ältere Checkpoints löschen?"
    }

    private var deleteOlderMessage: String {
        guard let run = deleteOlderTarget, let keep = browser.lastCheckpointStep(of: run.id) else { return "" }
        return "Alle Checkpoints außer dem letzten (Schritt \(keep)) werden gelöscht, inklusive Dateien unter Models und zugehöriger Caches. Das lässt sich nicht rückgängig machen."
    }

    private var treeSelection: Binding<TrainingSelection?> {
        Binding(
            get: { browser.selection },
            set: { next in
                browser.selection = next
                if NSEvent.modifierFlags.contains(.option),
                   case .checkpoint(let id) = next,
                   let checkpoint = browser.checkpoint(id)
                {
                    applyCheckpoint(checkpoint, option: true)
                }
            }
        )
    }

    // MARK: Start training

    private func newRunRequest() -> TrainStartRequest {
        TrainStartRequest(
            mode: .new,
            base: TrainConfig(name: ""),
            title: "Neuer Lauf",
            subtitle: "Training von Grund auf. Die Architektur ist frei wählbar."
        )
    }

    private func fineTuneRequest(_ checkpoint: CheckpointRecord) -> TrainStartRequest? {
        guard let run = browser.run(id: checkpoint.runID) else { return nil }
        return TrainStartRequest(
            mode: .fineTune(checkpointID: checkpoint.id),
            base: TrainConfig.fineTuneBase(parent: run, checkpointID: checkpoint.id, name: ""),
            title: "Fine-Tune ab Checkpoint #\(checkpoint.id)",
            subtitle: "\(run.displayName), Schritt \(checkpoint.step). Die Architektur kommt vom Checkpoint, der Rest ist frei.",
            inheritedName: run.displayName,
            degradeRunName: run.name
        )
    }

    private func resumeRequest(_ run: RunRecord) -> TrainStartRequest {
        let step = browser.lastCheckpointStep(of: run.id).map { " ab Schritt \($0)" } ?? ""
        return TrainStartRequest(
            mode: .resume(runName: run.name),
            base: TrainConfig(run: run),
            title: "Lauf fortsetzen",
            subtitle: "\(run.displayName)\(step). Die Architektur bleibt, alles andere lässt sich ändern."
        )
    }

    private func launch(_ name: String, _ arguments: [String]) throws {
        let browser = browser
        try TrainLauncher.launch(arguments: arguments, runName: name) { code, _ in
            if code != 0 {
                let tail = TrainLauncher.logTail(runName: name)
                browser.launchNote = "whoodeo-train (\(name)) endete mit Code \(code)" + (tail.isEmpty ? "" : ": \(tail)")
            }
            browser.refresh(immediately: true)
        }
        browser.launchNote = nil
        browser.pendingSelectName = name
        for delay in [1.5, 5.0, 12.0] {
            DispatchQueue.main.asyncAfter(deadline: .now() + delay) { browser.refresh(immediately: true) }
        }
    }

    private func logButton(_ run: RunRecord) -> some View {
        let url = TrainLauncher.logURL(runName: run.name)
        return Group {
            if FileManager.default.fileExists(atPath: url.path) {
                Button("Log öffnen") { NSWorkspace.shared.open(url) }
                    .help("Öffnet Models/\(run.name)/train.log")
            }
        }
    }

    private func applyCheckpoint(_ checkpoint: CheckpointRecord, option: Bool) {
        guard let url = browser.packageURL(checkpoint) else { return }
        if option {
            if !session.isActiveModel(url) {
                session.toggleComparison(url)
            }
        } else if !session.isActiveModel(url) {
            session.chooseUpscaler(url)
        }
    }

    private func setReference(_ checkpoint: CheckpointRecord) {
        guard let url = browser.packageURL(checkpoint) else { return }
        if session.isReferenceModel(url) {
            session.setComparison(nil)
        } else if !session.isActiveModel(url) {
            session.setComparison(url)
        }
    }

    // MARK: Tree

    private var tree: some View {
        List(selection: treeSelection) {
            if browser.tree.isEmpty && !browser.loading {
                Text("Keine Läufe in der Datenbank.")
                    .foregroundStyle(.secondary)
            }
            ForEach(browser.flatRows) { row in
                treeRow(row)
                    .tag(row.id)
                    .listRowInsets(EdgeInsets(top: 2, leading: 8 + CGFloat(row.depth) * 14, bottom: 2, trailing: 8))
            }
        }
        .listStyle(.sidebar)
        .navigationTitle("Modelle")
        .safeAreaInset(edge: .bottom, spacing: 0) {
            if let note = browser.launchNote {
                Text(note)
                    .font(.caption)
                    .foregroundStyle(.red)
                    .padding(8)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .textSelection(.enabled)
            }
            if let error = browser.error {
                Text(error)
                    .font(.caption)
                    .foregroundStyle(.red)
                    .padding(8)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }

    @ViewBuilder
    private func treeRow(_ row: TrainingFlatRow) -> some View {
        switch row.id {
        case .run(let id):
            if let node = browser.node(id) {
                HStack(alignment: .top, spacing: 6) {
                    Button {
                        browser.toggleExpanded(id)
                    } label: {
                        Image(systemName: browser.expanded.contains(id) ? "chevron.down" : "chevron.right")
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(.secondary)
                            .frame(width: 12, height: 16)
                    }
                    .buttonStyle(.plain)
                    runRow(node)
                }
            }
        case .checkpoint(let id):
            if let checkpoint = browser.checkpoint(id) {
                checkpointRow(checkpoint)
            }
        }
    }

    private func runRow(_ node: RunTreeNode) -> some View {
        let run = node.run
        let loss = browser.headline(for: run.id)
        return VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 8) {
                Text(run.displayName)
                    .font(.body.weight(.medium))
                    .lineLimit(1)
                if run.displayName != run.name {
                    Text(run.name)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
                StatusBadge(status: run.status)
            }
            HStack(spacing: 8) {
                Text("\(run.channels) ch")
                Text(run.cropSize.map { "Crop \($0)" } ?? "Vollbild")
                if let step = loss.step {
                    Text("Schritt \(step)")
                }
                if let value = loss.loss {
                    Text(Self.lossText(value))
                        .monospacedDigit()
                }
            }
            .font(.caption)
            .foregroundStyle(.secondary)
            .lineLimit(1)
        }
        .padding(.vertical, 2)
        .contentShape(Rectangle())
        .simultaneousGesture(TapGesture(count: 2).onEnded { beginRename(run) })
        .contextMenu {
            Button("Umbenennen…") { beginRename(run) }
            Divider()
            Button("Ältere Checkpoints löschen…", role: .destructive) {
                deleteOlderTarget = run
            }
            .disabled(browser.olderCheckpoints(of: run.id).isEmpty)
        }
    }

    private func checkpointRow(_ checkpoint: CheckpointRecord) -> some View {
        let url = browser.packageURL(checkpoint)
        let active = url.map(session.isActiveModel) ?? false
        let reference = url.map(session.isReferenceModel) ?? false
        return VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 8) {
                Image(systemName: "cube")
                    .foregroundStyle(active ? Color.orange : Color.secondary)
                    .frame(width: 16)
                Text("Schritt \(checkpoint.step)")
                    .font(.body.weight(.medium))
                Text(checkpoint.exportDtype)
                    .foregroundStyle(.secondary)
                if active {
                    RoleBadge("Aktiv", color: .orange)
                }
                if reference {
                    RoleBadge("Referenz", color: .blue)
                }
                Spacer(minLength: 8)
            }
            HStack(spacing: 8) {
                if let loss = checkpoint.valLoss {
                    Text("Val \(Self.lossText(loss))")
                }
                if let psnr = checkpoint.valPSNR {
                    Text(String(format: "PSNR %.2f", psnr))
                }
                if let ssim = checkpoint.valSSIM {
                    Text(String(format: "SSIM %.3f", ssim))
                }
                if let bytes = browser.cacheBytes[checkpoint.id], bytes > 0 {
                    Text("Cache \(Self.bytesText(bytes))")
                } else if browser.cacheCount(for: checkpoint.id) > 0 {
                    Text("\(browser.cacheCount(for: checkpoint.id)) Caches")
                }
            }
            .font(.caption)
            .foregroundStyle(.secondary)
            .lineLimit(1)
        }
        .padding(.vertical, 2)
        .contextMenu {
            if url != nil, !active {
                Button("Aktivieren") { applyCheckpoint(checkpoint, option: false) }
            }
            if url != nil {
                Button(reference ? "Referenz entfernen" : "Als Referenz") {
                    setReference(checkpoint)
                }
            }
            if let run = browser.run(id: checkpoint.runID) {
                Button("Lauf umbenennen…") { beginRename(run) }
            }
            Divider()
            Button("Löschen…", role: .destructive) {
                deleteTarget = checkpoint
            }
        }
    }

    // MARK: Detail

    @ViewBuilder
    private var detail: some View {
        if let run = browser.selectedRun {
            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    header(run)
                    lossChart(run)
                    extras(run)
                    ValPreviewPane(
                        runName: run.name,
                        preferredStep: browser.selectedCheckpoint?.step,
                        steps: browser.valSteps[run.name] ?? []
                    )
                }
                .padding(20)
                .frame(maxWidth: 920, alignment: .leading)
                // Width limit stays inside; the scroll view itself fills the column so its scroller sits at the window edge.
                .frame(maxWidth: .infinity)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .navigationTitle(run.displayName)
        } else {
            ContentUnavailableView(
                "Einen Lauf wählen",
                systemImage: "chart.xyaxis.line",
                description: Text("Links steht der Stammbaum der Modelle. Ein Lauf zeigt hier seine Kurven.")
            )
        }
    }

    private func header(_ run: RunRecord) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .firstTextBaseline, spacing: 10) {
                Text(run.displayName)
                    .font(.title2.weight(.semibold))
                    .onTapGesture(count: 2) { beginRename(run) }
                    .help("Doppelklick zum Umbenennen")
                if run.displayName != run.name {
                    Text(run.name)
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)
                }
                Text("#\(run.id)")
                    .foregroundStyle(.tertiary)
                    .monospacedDigit()
                    .help("Lauf-ID für whoodeo-train")
                StatusBadge(status: run.status)
                Spacer()
                logButton(run)
                if run.status == "running" {
                    Button(browser.checkpointPending ? "Angefordert…" : "Checkpoint jetzt") {
                        browser.requestCheckpoint(run)
                    }
                    .disabled(browser.checkpointPending)
                    .help("Schreibt nach dem nächsten Schritt einen sichtbaren Checkpoint, ohne das Training zu stoppen")
                    Button(browser.stopPending ? "Stopp angefordert…" : "Lauf stoppen") {
                        stopTarget = run
                    }
                    .disabled(browser.stopPending)
                    .help("Pausiert nach dem aktuellen Schritt und schreibt einen Checkpoint")
                    let train = TrainConfig(run: run)
                    if train.schedule == "wsd" {
                        Button(browser.decayPending ? "Ausklingen angefordert…" : "Ausklingen lassen") {
                            decayTarget = run
                        }
                        .disabled(browser.decayPending || train.decayStart > 0)
                        .help(
                            train.decayStart > 0
                                ? "Der Lauf klingt bereits aus"
                                : "Senkt die Lernrate per Kosinus auf 0 und beendet den Lauf danach"
                        )
                    }
                } else {
                    if run.status != "imported", browser.lastCheckpointStep(of: run.id) != nil {
                        Button("Fortsetzen…") { startRequest = resumeRequest(run) }
                            .help("Lauf ab dem letzten Checkpoint weitertrainieren")
                    }
                    Button("Lauf löschen", role: .destructive) {
                        deleteRunTarget = run
                    }
                    .help("Löscht den Lauf, seine Checkpoints, Optimizer-Dateien und zugehörigen Caches")
                }
                Button("Ältere Checkpoints löschen…", role: .destructive) {
                    deleteOlderTarget = run
                }
                .disabled(browser.olderCheckpoints(of: run.id).isEmpty)
                .help("Löscht alle Checkpoints dieses Laufs außer dem letzten, inklusive Dateien und Caches")
            }
            FlowFacts(items: headerFacts(run))
            if let notes = run.notes, !notes.isEmpty {
                Text(notes)
                    .font(.callout)
                    .foregroundStyle(.secondary)
            }
            if let checkpoint = browser.selectedCheckpoint {
                Divider()
                checkpointHeader(checkpoint)
            }
        }
    }

    private func checkpointHeader(_ checkpoint: CheckpointRecord) -> some View {
        let url = browser.packageURL(checkpoint)
        let active = url.map(session.isActiveModel) ?? false
        let reference = url.map(session.isReferenceModel) ?? false
        return VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .firstTextBaseline, spacing: 10) {
                Text("Schritt \(checkpoint.step)")
                    .font(.headline)
                Text("#\(checkpoint.id)")
                    .foregroundStyle(.tertiary)
                    .monospacedDigit()
                    .help("Checkpoint-ID für whoodeo-train")
                if active { RoleBadge("Aktiv", color: .orange) }
                if reference { RoleBadge("Referenz", color: .blue) }
                Text(checkpoint.exportDtype)
                    .foregroundStyle(.secondary)
                Spacer()
                if url != nil {
                    if !active {
                        Button("Aktivieren") { applyCheckpoint(checkpoint, option: false) }
                    }
                    Button(reference ? "Referenz entfernen" : "Als Referenz") {
                        setReference(checkpoint)
                    }
                }
                Button("Fine-Tune…") { startRequest = fineTuneRequest(checkpoint) }
                    .help("Neuen Lauf ab diesem Checkpoint starten")
                Button("Checkpoint löschen…", role: .destructive) {
                    deleteTarget = checkpoint
                }
            }
            FlowFacts(items: [
                "Angelegt \(Self.dateText(checkpoint.createdAt))",
                checkpoint.relPath,
            ])
        }
    }

    private func headerFacts(_ run: RunRecord) -> [String] {
        var items: [String] = []
        items.append("\(run.channels) Kanäle")
        if let blocks = Self.blocksText(run.blocksJSON) {
            items.append("Blöcke \(blocks)")
        }
        items.append(run.cropSize.map { "Crop \($0)" } ?? "Vollbild")
        items.append(run.dtype.uppercased())
        if let parent = run.parentCheckpointID {
            if let step = browser.parentStep(of: run), let name = browser.parentName(of: run) {
                items.append("Fine-Tune von \(name), Schritt \(step)")
            } else {
                items.append("Fine-Tune von Checkpoint \(parent)")
            }
        } else {
            items.append("from scratch")
        }
        let sources = browser.sourceCounts
        if sources.train + sources.val > 0 {
            items.append("Titel \(sources.train) train / \(sources.val) val")
        }
        items.append("Start \(Self.dateText(run.startedAt))")
        if let finished = run.finishedAt {
            items.append("Ende \(Self.dateText(finished))")
        }
        if let config = Self.configBits(run.configJSON) {
            items.append(contentsOf: config)
        }
        return items
    }

    private func lossChart(_ run: RunRecord) -> some View {
        // The stored choice may name a term this run does not log (e.g. a GAN term); show the run's first term then.
        let names = browser.lossMetricNames
        let shown = names.contains(metric) ? metric : (names.first ?? metric)
        let series = browser.chartSeries(metric: shown, smooth: smooth)
        return VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 12) {
                Text("Verlust")
                    .font(.headline)
                Picker("Metrik", selection: Binding(get: { shown }, set: { metric = $0 })) {
                    ForEach(browser.lossMetricNames, id: \.self) { name in
                        Text(Self.metricTitle(name)).tag(name)
                    }
                }
                .pickerStyle(.menu)
                .frame(maxWidth: 200)
                .disabled(browser.lossMetricNames.isEmpty)
                Toggle("Glättung", isOn: $smooth)
                    .help("EMA über die Train-Kurve, nützlich bei verrauschten Step-Losses")
                    .disabled(series.train.isEmpty)
                Toggle("Log", isOn: $logScale)
                    .help("Logarithmische Senkrechte")
                    .disabled(series.train.isEmpty && series.val.isEmpty)
                Spacer()
            }
            if series.train.isEmpty && series.val.isEmpty {
                emptyChart
            } else {
                MetricChart(
                    series: series,
                    logScale: logScale,
                    height: 280,
                    yName: "Loss",
                    compareTrainAndVal: true,
                    resetKey: "\(run.id)-\(shown)-\(logScale)"
                )
                .padding(.top, 4)
            }
        }
    }

    private var emptyChart: some View {
        HStack(spacing: 12) {
            Image(systemName: "chart.xyaxis.line")
                .font(.title2)
                .foregroundStyle(.tertiary)
            VStack(alignment: .leading, spacing: 2) {
                Text("Keine Trainingskurve gespeichert")
                    .font(.callout.weight(.medium))
                Text("Importierte Modelle haben keine Step-Metriken. Ein neuer Lauf mit whoodeo-train schreibt sie hier live hinein.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
    }

    private func extras(_ run: RunRecord) -> some View {
        let tiles = browser.statTiles()
        let extra = browser.chartSeries(metric: browser.secondaryMetric, smooth: false)
        return Group {
            if !tiles.isEmpty || !extra.train.isEmpty || !extra.val.isEmpty {
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Text("Validierung & Tempo")
                            .font(.headline)
                        if !browser.secondaryNames.isEmpty {
                            Picker("Kennzahl", selection: $browser.secondaryMetric) {
                                ForEach(browser.secondaryNames, id: \.self) { name in
                                    Text(Self.metricTitle(name)).tag(name)
                                }
                            }
                            .pickerStyle(.menu)
                            .frame(maxWidth: 180)
                        }
                        Spacer()
                    }
                    if !tiles.isEmpty {
                        FlowFacts(items: tiles)
                    }
                    if !extra.train.isEmpty || !extra.val.isEmpty {
                        MetricChart(
                            series: extra,
                            height: 140,
                            yName: "Wert",
                            compareTrainAndVal: false,
                            resetKey: "\(run.id)-\(browser.secondaryMetric)"
                        )
                    }
                }
            }
        }
    }

    // MARK: Formatting

    static func lossText(_ value: Double) -> String {
        if value >= 10 { return String(format: "%.2f", value) }
        if value >= 1 { return String(format: "%.3f", value) }
        return String(format: "%.4f", value)
    }

    static func bytesText(_ bytes: Int64) -> String {
        let formatter = ByteCountFormatter()
        formatter.countStyle = .file
        formatter.allowedUnits = [.useGB, .useMB, .useKB]
        return formatter.string(fromByteCount: bytes)
    }

    static func dateText(_ raw: String) -> String {
        let berlin = TimeZone(identifier: "Europe/Berlin") ?? .current
        let out = DateFormatter()
        out.locale = Locale(identifier: "de_DE")
        out.timeZone = berlin
        out.dateFormat = "d.M.yyyy, HH:mm"
        let iso = ISO8601DateFormatter()
        iso.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        if let date = iso.date(from: raw) { return out.string(from: date) }
        iso.formatOptions = [.withInternetDateTime]
        if let date = iso.date(from: raw) { return out.string(from: date) }
        let local = DateFormatter()
        local.locale = Locale(identifier: "en_US_POSIX")
        local.timeZone = berlin
        for format in ["yyyy-MM-dd'T'HH:mm:ss", "yyyy-MM-dd'T'HH:mm", "yyyy-MM-dd HH:mm:ss"] {
            local.dateFormat = format
            if let date = local.date(from: raw) { return out.string(from: date) }
        }
        return raw
    }

    static func metricTitle(_ name: String) -> String {
        switch name {
        case "total": "Gesamt"
        case "latent_l1": "Latent L1"
        case "oklab": "Oklab"
        case "ms_ssim": "MS-SSIM"
        case "vgg": "VGG"
        case "psnr": "PSNR"
        case "ssim": "SSIM"
        case "bias": "Helligkeit (Ausgabe − Original, /255)"
        case "fp16_psnr": "fp16-Abweichung (PSNR gegen fp32)"
        case "fp16_maxdiff": "fp16-Abweichung (größter Pixelunterschied, /255)"
        case "fp16_dpsnr": "fp16-Abweichung (PSNR zum Original, fp16 − fp32)"
        case "lr": "Lernrate"
        case "seconds": "Sekunden / Schritt"
        case "samples_per_sec": "Samples / s"
        default: name.replacingOccurrences(of: "_", with: " ")
        }
    }

    static func blocksText(_ json: String) -> String? {
        guard let data = json.data(using: .utf8),
              let values = try? JSONSerialization.jsonObject(with: data) as? [Int],
              !values.isEmpty
        else { return nil }
        return values.map(String.init).joined(separator: "/")
    }

    static func configBits(_ json: String) -> [String]? {
        guard let data = json.data(using: .utf8),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return nil }
        var bits: [String] = []
        if let batch = object["batch"] as? Int, let accum = object["grad_accum"] as? Int {
            bits.append("Batch \(batch) × \(accum)")
        }
        if let lr = object["lr"] as? Double {
            bits.append(String(format: "lr %.1e", lr))
        } else if let lr = object["lr"] as? Int {
            bits.append("lr \(lr)")
        }
        if let schedule = object["schedule"] as? String, !schedule.isEmpty, schedule != "constant" {
            if schedule == "wsd", let start = object["decay_start"] as? Int, start > 0 {
                bits.append("wsd, klingt aus")
            } else {
                bits.append(schedule)
            }
        }
        if let seed = object["seed"] as? Int {
            bits.append("Seed \(seed)")
        }
        bits.append(TrainConfig.spynetLabel(from: json))
        if let workers = object["workers"] as? Int {
            bits.append(workers == 0 ? "Prefetch aus" : "Worker \(workers)")
        }
        return bits.isEmpty ? nil : bits
    }
}

// MARK: - Status and facts

private struct RoleBadge: View {
    var text: String
    var color: Color

    init(_ text: String, color: Color) {
        self.text = text
        self.color = color
    }

    var body: some View {
        Text(text)
            .font(.caption2.weight(.semibold))
            .padding(.horizontal, 6)
            .padding(.vertical, 1)
            .background(color.opacity(0.18), in: Capsule())
            .foregroundStyle(color)
    }
}

private struct StatusBadge: View {
    let status: String

    var body: some View {
        HStack(spacing: 4) {
            if status == "running" {
                ProgressView()
                    .controlSize(.mini)
            }
            Text(label)
        }
        .font(.caption.weight(.semibold))
        .padding(.horizontal, 7)
        .padding(.vertical, 2)
        .background(color.opacity(0.18), in: Capsule())
        .foregroundStyle(color)
        .accessibilityLabel(label)
    }

    private var label: String {
        switch status {
        case "running": "läuft"
        case "paused": "pausiert"
        case "finished": "fertig"
        case "imported": "importiert"
        case "failed": "fehlgeschlagen"
        default: status
        }
    }

    private var color: Color {
        switch status {
        case "running": .green
        case "paused": .orange
        case "finished": .blue
        case "failed": .red
        default: .secondary
        }
    }
}

private struct FlowFacts: View {
    let items: [String]

    var body: some View {
        Text(items.joined(separator: "  ·  "))
            .font(.callout)
            .foregroundStyle(.secondary)
            .textSelection(.enabled)
    }
}

// MARK: - Browser

enum TrainingSelection: Hashable {
    case run(Int)
    case checkpoint(Int)
}

struct TrainingFlatRow: Identifiable, Hashable {
    var id: TrainingSelection
    var depth: Int
}

struct ChartPoint: Identifiable, Hashable {
    var step: Int
    var value: Double
    var id: Int { step }
}

/// Vertical range that only grows in jumps, so a new sample does not make the whole curve twitch up or down.
struct ChartAxisSpan: Equatable {
    var yStart: Double = 0
    var yEnd: Double = 1
    var log = false
    /// False until the first fit; the defaults above are only placeholders.
    var fitted = false

    /// Always valid for the scale it was fitted for: a log axis never sees zero or negative bounds.
    var yDomain: ClosedRange<Double> {
        let lo = log ? max(yStart, 1e-12) : yStart
        let hi = yEnd > lo ? yEnd : (log ? lo * 10 : lo + 1)
        return lo...hi
    }

    mutating func fit(values: [Double], log: Bool) {
        if self.log != log { self = ChartAxisSpan(log: log) }
        let finite = values.filter { $0.isFinite && (!log || $0 > 0) }
        guard let dataMin = finite.min(), let dataMax = finite.max() else { return }
        defer { fitted = true }
        if log {
            let logLo = log10(dataMin)
            let logHi = log10(max(dataMax, dataMin))
            let pad = max((logHi - logLo) * 0.1, 0.05)
            let lo = pow(10, logLo - pad)
            let hi = pow(10, logHi + pad)
            if !fitted || lo < yStart || hi > yEnd {
                yStart = Self.niceFloor(lo)
                if yStart <= 0 { yStart = lo }
                yEnd = Self.niceCeil(hi)
                if yEnd <= yStart { yEnd = yStart * 10 }
            }
        } else {
            var lo = dataMin
            var hi = dataMax
            if lo == hi {
                let pad = max(abs(lo) * 0.1, 0.01)
                lo -= pad
                hi += pad
            } else {
                let pad = (hi - lo) * 0.1
                lo -= pad
                hi += pad
            }
            if !fitted || lo < yStart || hi > yEnd {
                yStart = Self.niceFloor(lo)
                yEnd = Self.niceCeil(hi)
                if yEnd <= yStart { yEnd = yStart + max(abs(yStart) * 0.1, 1) }
            }
        }
    }

    /// 1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10 times a power of ten.
    static func niceCeil(_ value: Double) -> Double {
        guard value.isFinite, value > 0 else { return 1 }
        let exp = floor(log10(value))
        let base = pow(10, exp)
        let mantissa = value / base
        let nice = Self.niceSteps.first { $0 >= mantissa - 1e-12 } ?? 10
        return nice * base
    }

    static func niceFloor(_ value: Double) -> Double {
        guard value.isFinite else { return 0 }
        if value < 0 { return -niceCeil(-value) }
        if value == 0 { return 0 }
        let exp = floor(log10(value))
        let base = pow(10, exp)
        let mantissa = value / base
        var nice = 1.0
        for step in Self.niceSteps where step <= mantissa + 1e-12 {
            nice = step
        }
        return nice * base
    }

    private static let niceSteps = [1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]

    /// About 3–6 labels inside `domain`. Starts with 1-2-5 per decade and gets finer when the range is tight.
    static func logTicks(in domain: ClosedRange<Double>) -> [Double] {
        let lo = domain.lowerBound, hi = domain.upperBound
        guard lo > 0, hi > lo, lo.isFinite, hi.isFinite else { return [] }
        let series: [[Double]] = [
            [1],
            [1, 5],
            [1, 2, 5],
            [1, 2, 3, 4, 5, 6, 8],
            [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8],
        ]
        var best: [Double] = []
        for mantissas in series {
            let ticks = logCandidates(mantissas, from: lo, to: hi)
            if ticks.count >= 3 { return ticks }
            if ticks.count > best.count { best = ticks }
        }
        if best.count >= 2 { return best }
        return [lo, sqrt(lo * hi), hi]
    }

    private static func logCandidates(_ mantissas: [Double], from lo: Double, to hi: Double) -> [Double] {
        let minExp = Int(floor(log10(lo))) - 1
        let maxExp = Int(ceil(log10(hi))) + 1
        var ticks: [Double] = []
        if minExp <= maxExp {
            for exp in minExp...maxExp {
                let base = pow(10, Double(exp))
                for m in mantissas {
                    let value = m * base
                    if value >= lo * (1 - 1e-9), value <= hi * (1 + 1e-9) {
                        ticks.append(value)
                    }
                }
            }
        }
        var unique: [Double] = []
        for value in ticks {
            if let last = unique.last, abs(last - value) / value < 1e-9 { continue }
            unique.append(value)
        }
        return unique
    }
}

/// Soft density cloud of a raw training curve: one y-histogram per step column, plus the column median.
/// Columns are anchored to multiples of `width` steps, so finished columns never change.
struct DensityCloud {
    var image: CGImage
    var columns: Int
    /// Step of the first and last column centre, where the image's outer pixel centres sit.
    var x0: Double
    var x1: Double
    var medians: [ChartPoint]
}

/// Histograms of finished columns, kept between updates. Only columns whose point count changed are recomputed.
final class DensityCache {
    struct Column {
        var count: Int
        var bins: [Float]
        var median: Double?
    }

    var key = ""
    var columns: [Int: Column] = [:]

    static let bins = 96
    static let columnTarget = 300.0
    private static let kernel: [Float] = {
        let sigma: Float = 1.5
        let raw = (-4...4).map { exp(-Float($0 * $0) / (2 * sigma * sigma)) }
        let sum = raw.reduce(0, +)
        return raw.map { $0 / sum }
    }()

    func cloud(raw: [ChartPoint], domain: ClosedRange<Double>, log: Bool, key: String, color: NSColor) -> DensityCloud? {
        guard let last = raw.last, raw.count > 1 else { return nil }
        let width = max(1, Int(ChartAxisSpan.niceCeil(Double(max(last.step, 1)) / Self.columnTarget)))
        let fullKey = "\(key)|\(width)|\(domain.lowerBound)|\(domain.upperBound)"
        if self.key != fullKey {
            self.key = fullKey
            columns = [:]
        }
        let lo = log ? log10(domain.lowerBound) : domain.lowerBound
        let hi = log ? log10(domain.upperBound) : domain.upperBound
        guard hi > lo, lo.isFinite, hi.isFinite else { return nil }

        var present: [Int] = []
        var i = 0
        while i < raw.count {
            let column = raw[i].step / width
            var j = i
            while j < raw.count, raw[j].step / width == column { j += 1 }
            if columns[column]?.count != j - i {
                columns[column] = makeColumn(raw[i..<j], lo: lo, hi: hi, log: log)
            }
            present.append(column)
            i = j
        }
        guard let first = present.first, let lastColumn = present.last, lastColumn > first else { return nil }

        let nb = Self.bins
        let count = lastColumn - first + 1
        var pixels = [UInt8](repeating: 0, count: count * nb * 4)
        let rgb = color.usingColorSpace(.sRGB) ?? color
        let (r, g, b) = (Float(rgb.redComponent), Float(rgb.greenComponent), Float(rgb.blueComponent))
        let empty = [Float](repeating: 0, count: nb)
        for c in 0..<count {
            let left = columns[first + c - 1]?.bins ?? empty
            let mid = columns[first + c]?.bins ?? empty
            let right = columns[first + c + 1]?.bins ?? empty
            for bin in 0..<nb {
                let density = 0.25 * left[bin] + 0.5 * mid[bin] + 0.25 * right[bin]
                let alpha = 0.6 * density.squareRoot()
                let row = nb - 1 - bin
                let at = (row * count + c) * 4
                pixels[at] = UInt8(min(255, r * alpha * 255))
                pixels[at + 1] = UInt8(min(255, g * alpha * 255))
                pixels[at + 2] = UInt8(min(255, b * alpha * 255))
                pixels[at + 3] = UInt8(min(255, alpha * 255))
            }
        }
        guard let provider = CGDataProvider(data: Data(pixels) as CFData),
              let space = CGColorSpace(name: CGColorSpace.sRGB),
              let image = CGImage(
                width: count, height: nb, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: count * 4,
                space: space, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent
              )
        else { return nil }

        let medians = present.compactMap { column in
            columns[column]?.median.map { ChartPoint(step: column * width + width / 2, value: $0) }
        }
        return DensityCloud(
            image: image, columns: count,
            x0: Double(first * width + width / 2), x1: Double(lastColumn * width + width / 2),
            medians: medians
        )
    }

    /// Histogram in the plotted scale (log10 for a log axis), blurred in y and scaled to peak 1.
    private func makeColumn(_ points: ArraySlice<ChartPoint>, lo: Double, hi: Double, log: Bool) -> Column {
        let nb = Self.bins
        var counts = [Float](repeating: 0, count: nb)
        var values: [Double] = []
        values.reserveCapacity(points.count)
        for point in points where point.value.isFinite && (!log || point.value > 0) {
            values.append(point.value)
            let v = log ? log10(point.value) : point.value
            guard v >= lo, v <= hi else { continue }
            counts[min(nb - 1, Int((v - lo) / (hi - lo) * Double(nb)))] += 1
        }
        values.sort()
        let median = values.isEmpty ? nil : values[values.count / 2]
        var blurred = [Float](repeating: 0, count: nb)
        for bin in 0..<nb where counts[bin] > 0 {
            for (k, weight) in Self.kernel.enumerated() {
                let to = bin + k - 4
                if to >= 0, to < nb { blurred[to] += counts[bin] * weight }
            }
        }
        if let peak = blurred.max(), peak > 0 {
            blurred = blurred.map { $0 / peak }
        }
        return Column(count: points.count, bins: blurred, median: median)
    }
}

/// Live metric plot that does not animate older points when a new sample arrives.
private struct MetricChart: View {
    let series: ChartSeries
    var logScale = false
    var height: CGFloat
    var yName: String
    var compareTrainAndVal = true
    var resetKey: String

    @State private var axis = ChartAxisSpan()
    @State private var cache = DensityCache()
    @State private var cloud: DensityCloud?

    /// What the y range is fitted to. With the cloud, rare spikes stay outside it (0.5 % to 99.5 %), so the bulk gets the room.
    private var fitValues: [Double] {
        guard compareTrainAndVal else { return plotted.map(\.value) }
        let sorted = series.raw.map(\.value).filter(\.isFinite).sorted()
        var values = series.val.map(\.value)
        if !sorted.isEmpty {
            values.append(sorted[Int(Double(sorted.count - 1) * 0.005)])
            values.append(sorted[Int(Double(sorted.count - 1) * 0.995)])
        }
        return values
    }

    private var plotted: [ChartPoint] {
        if compareTrainAndVal { return series.raw + series.val }
        return series.val.isEmpty ? series.train : series.val
    }

    /// Cheap change marker: new points, new val, other scale.
    private var plotSignature: String {
        let last = compareTrainAndVal ? series.raw.last : plotted.last
        let count = compareTrainAndVal ? series.raw.count + series.val.count : plotted.count
        return "\(count)-\(last?.step ?? 0)-\(last?.value ?? 0)-\(series.val.last?.value ?? 0)-\(logScale)"
    }

    /// The fitted range, or a fresh one while a scale switch has not reached `axis` yet.
    private var span: ChartAxisSpan {
        if axis.log == logScale { return axis }
        var fresh = ChartAxisSpan()
        fresh.fit(values: fitValues, log: logScale)
        return fresh
    }

    private func drawable(_ points: [ChartPoint]) -> [ChartPoint] {
        logScale ? points.filter { $0.value > 0 } : points
    }

    var body: some View {
        let domain = span.yDomain
        let val = drawable(series.val)
        let trainLine: [ChartPoint] = {
            guard let medians = cloud?.medians else { return drawable(series.train) }
            return drawable(series.smooth && medians.count >= 3 ? TrainingBrowser.ema(medians, alpha: 0.2) : medians)
        }()
        let chart = Chart {
            if compareTrainAndVal {
                ForEach(trainLine) { point in
                    LineMark(
                        x: .value("Schritt", point.step),
                        y: .value(yName, point.value),
                        series: .value("Kurve", series.trainLabel)
                    )
                    .foregroundStyle(by: .value("Kurve", series.trainLabel))
                    .lineStyle(StrokeStyle(lineWidth: 1.5))
                    .interpolationMethod(.monotone)
                }
                ForEach(val) { point in
                    LineMark(
                        x: .value("Schritt", point.step),
                        y: .value(yName, point.value),
                        series: .value("Kurve", "Val")
                    )
                    .foregroundStyle(by: .value("Kurve", "Val"))
                    .interpolationMethod(.monotone)
                }
                if val.count <= 48 {
                    ForEach(val) { point in
                        PointMark(
                            x: .value("Schritt", point.step),
                            y: .value(yName, point.value)
                        )
                        .foregroundStyle(by: .value("Kurve", "Val"))
                        .symbolSize(24)
                    }
                }
            } else {
                ForEach(drawable(plotted)) { point in
                    LineMark(
                        x: .value("Schritt", point.step),
                        y: .value(yName, point.value)
                    )
                    .foregroundStyle(Color.secondary)
                    .interpolationMethod(.monotone)
                }
                if plotted.count <= 48 {
                    ForEach(drawable(plotted)) { point in
                        PointMark(
                            x: .value("Schritt", point.step),
                            y: .value(yName, point.value)
                        )
                        .foregroundStyle(Color.secondary)
                        .symbolSize(20)
                    }
                }
            }
        }
        .chartXAxisLabel("Schritt")
        .chartYScale(domain: domain, type: logScale ? .log : .linear)
        .chartYAxis {
            if logScale {
                AxisMarks(values: ChartAxisSpan.logTicks(in: domain)) { _ in
                    AxisGridLine()
                    AxisTick()
                    AxisValueLabel()
                }
            } else {
                AxisMarks()
            }
        }
        .chartBackground { proxy in cloudLayer(proxy, domain: domain) }
        .frame(height: height)
        .transaction { $0.animation = nil }
        .onAppear { refit(reset: true) }
        .onChange(of: resetKey) { _, _ in refit(reset: true) }
        .onChange(of: plotSignature) { _, _ in refit(reset: false) }
        if compareTrainAndVal {
            chart.chartForegroundStyleScale([
                series.trainLabel: Color.accentColor,
                "Val": Color.orange,
            ])
        } else {
            chart
        }
    }

    /// The cloud image, stretched between the first and last column centre inside the plot area.
    @ViewBuilder
    private func cloudLayer(_ proxy: ChartProxy, domain: ClosedRange<Double>) -> some View {
        GeometryReader { geo in
            if let cloud, let frame = proxy.plotFrame,
               let left = proxy.position(forX: cloud.x0), let right = proxy.position(forX: cloud.x1),
               let top = proxy.position(forY: domain.upperBound), let bottom = proxy.position(forY: domain.lowerBound),
               cloud.columns > 1
            {
                let plot = geo[frame]
                let half = (right - left) / Double(cloud.columns - 1) / 2
                Image(decorative: cloud.image, scale: 1)
                    .resizable()
                    .interpolation(.high)
                    .frame(width: right - left + 2 * half, height: bottom - top)
                    .position(x: plot.minX + (left + right) / 2, y: plot.minY + (top + bottom) / 2)
            }
        }
    }

    private func refit(reset: Bool) {
        var next = reset ? ChartAxisSpan() : axis
        next.fit(values: fitValues, log: logScale)
        axis = next
        guard compareTrainAndVal else { return }
        cloud = cache.cloud(
            raw: series.raw, domain: next.yDomain, log: logScale,
            key: "\(resetKey)|\(logScale)", color: NSColor(Color.accentColor)
        )
    }
}

struct ChartSeries {
    var train: [ChartPoint]
    var val: [ChartPoint]
    var trainLabel: String
    /// Every train point, unsmoothed and not thinned out.
    var raw: [ChartPoint] = []
    var smooth = false
}

@MainActor
final class TrainingBrowser: ObservableObject {
    @Published var tree: [RunTreeNode] = []
    @Published var selection: TrainingSelection?
    @Published var metrics: [MetricPoint] = []
    @Published var cacheBytes: [Int: Int64] = [:]
    @Published var cacheCounts: [Int: Int] = [:]
    @Published var sourceCounts: (train: Int, val: Int) = (0, 0)
    @Published var headlines: [Int: (step: Int, loss: Double)] = [:]
    @Published var secondaryMetric = "psnr"
    @Published var error: String?
    @Published var valSteps: [String: [Int]] = [:]
    /// Until the first refresh has read the database.
    @Published var loading = true
    /// A refresh is on its way; further events wait for it.
    private var inFlight = false
    @Published var expanded: Set<Int> = []
    @Published var checkpointPending = false
    @Published var stopPending = false
    @Published var decayPending = false
    /// Exit note of a training the app started, shown under the tree.
    @Published var launchNote: String?
    /// Selected once the run shows up after a start from the app.
    var pendingSelectName: String?
    private var pendingRunID: Int?
    private var pendingAfterStep = 0

    private var timer: Timer?
    private var watch: ChangeWatch?
    private var lastSignature = ""
    private var cacheSignature = ""
    private var selectedRunID: Int?

    var selectedRun: RunRecord? {
        guard let id = runID(of: selection) else { return nil }
        return findRun(id, in: tree)
    }

    var selectedCheckpoint: CheckpointRecord? {
        guard case .checkpoint(let id) = selection else { return nil }
        return findCheckpoint(id, in: tree)
    }

    var lossMetricNames: [String] {
        let reserved: Set<String> = ["psnr", "ssim", "lr", "seconds", "samples_per_sec", "sources"]
        var names = Set(metrics.map(\.name).filter { !reserved.contains($0) && !$0.hasPrefix("_") && !$0.hasPrefix("bias") && !$0.hasPrefix("fp16_") })
        if names.contains("total") || !names.isEmpty {
            // Keep a stable order: total first, then known terms, then the rest.
            let preferred = ["total", "latent_l1", "oklab", "ms_ssim", "vgg"]
            let ordered = preferred.filter { names.contains($0) } + names.subtracting(preferred).sorted()
            return ordered
        }
        return []
    }

    var secondaryNames: [String] {
        let wanted = ["psnr", "ssim", "bias", "fp16_psnr", "fp16_maxdiff", "fp16_dpsnr", "lr", "seconds", "samples_per_sec"]
        return wanted.filter { name in metrics.contains { $0.name == name } }
    }

    func start() {
        refresh(immediately: true)
        timer?.invalidate()
        timer = Timer.scheduledTimer(withTimeInterval: 2.5, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.refresh(immediately: false) }
        }
        if let timer { RunLoop.main.add(timer, forMode: .common) }
        startWatch()
    }

    func stop() {
        timer?.invalidate()
        timer = nil
        watch = nil
    }

    func refresh(immediately: Bool) {
        if inFlight && !immediately { return }
        inFlight = true
        let current = selectedRunID
        let keepExpanded = expanded
        let knownCacheSignature = cacheSignature
        DispatchQueue.global(qos: .utility).async { [weak self] in
            do {
                guard let db = WhoodeoDB.shared else {
                    throw WhoodeoDBError("Datenbank nicht geöffnet")
                }
                _ = try db.reapDeadRuns()
                let tree = try db.runTree()
                var headlines: [Int: (step: Int, loss: Double)] = [:]
                for id in tree.flatMap(\.allRunIDs) {
                    let train = try db.lastMetrics(runID: id, split: "train")
                    if let total = train["total"] {
                        headlines[id] = (Int(train["_step"] ?? 0), total)
                    }
                }
                var valSteps: [String: [Int]] = [:]
                for run in tree.flatMap(\.allRuns) {
                    valSteps[run.name] = ValPreview.steps(forRun: run.name)
                }
                var stopPending = false
                var decayPending = false
                if let current, tree.containsRun(current) {
                    let status = Self.status(of: current, in: tree)
                    if status == "running" {
                        stopPending = try db.hasStopRequest(runID: current)
                        decayPending = try db.hasDecayRequest(runID: current)
                    }
                }
                // Show the tree before walking cache folders on the external volume.
                DispatchQueue.main.async {
                    guard let self else { return }
                    self.applyTree(
                        tree, headlines: headlines, keepExpanded: keepExpanded,
                        valSteps: valSteps, stopPending: stopPending,
                        decayPending: decayPending
                    )
                }

                let cacheSig = try db.counts().cacheFiles.description
                    + tree.flatMap(\.allCheckpoints).map { "\($0.id):\($0.step)" }.joined()
                do {
                    if cacheSig != knownCacheSignature {
                        let sizes = try db.cacheBytesByCheckpoint()
                        let recount = try db.cacheCountsByCheckpoint()
                        DispatchQueue.main.async {
                            guard let self else { return }
                            self.cacheBytes = sizes
                            self.cacheCounts = recount
                            self.cacheSignature = cacheSig
                            self.inFlight = false
                        }
                    } else {
                        DispatchQueue.main.async { self?.inFlight = false }
                    }
                } catch {
                    DispatchQueue.main.async { self?.inFlight = false }
                }
            } catch {
                DispatchQueue.main.async {
                    self?.error = error.localizedDescription
                    self?.inFlight = false
                    self?.loading = false
                }
            }
        }
    }

    /// Puts the cheap tree data on screen. Cache folder sizes arrive in a later hop.
    private func applyTree(
        _ tree: [RunTreeNode],
        headlines: [Int: (step: Int, loss: Double)],
        keepExpanded: Set<Int>,
        valSteps: [String: [Int]],
        stopPending: Bool,
        decayPending: Bool
    ) {
        set(\.error, nil)
        set(\.tree, tree)
        if !Self.same(self.headlines, headlines) { self.headlines = headlines }
        let allIDs = Set(tree.flatMap(\.allRunIDs))
        set(\.expanded, keepExpanded.isEmpty ? allIDs : expanded.union(allIDs.subtracting(keepExpanded)))
        if let name = pendingSelectName,
           let run = Self.flattenRuns(tree).first(where: { $0.name == name })
        {
            selection = .run(run.id)
            expanded.insert(run.id)
            pendingSelectName = nil
        }
        if selection == nil, let first = tree.first {
            selection = .run(first.run.id)
        } else if let sel = selection, !tree.contains(sel) {
            selection = tree.first.map { .run($0.run.id) }
        }
        lastSignature = Self.signature(tree)
        set(\.loading, false)
        set(\.valSteps, valSteps)
        set(\.stopPending, stopPending)
        set(\.decayPending, decayPending)
        clearCheckpointPendingIfReady()
        reloadDetails(runID: runID(of: selection))
    }

    func reloadDetails(runID: Int?) {
        selectedRunID = runID
        guard let runID else {
            metrics = []
            sourceCounts = (0, 0)
            return
        }
        DispatchQueue.global(qos: .utility).async { [weak self] in
            do {
                guard let db = WhoodeoDB.shared else { return }
                let metrics = try db.metrics(runID: runID)
                let sources = try db.runSourceCounts(runID: runID) ?? (0, 0)
                DispatchQueue.main.async {
                    guard let self, self.selectedRunID == runID else { return }
                    self.set(\.metrics, metrics)
                    if self.sourceCounts != sources { self.sourceCounts = sources }
                    if !self.secondaryNames.contains(self.secondaryMetric) {
                        self.secondaryMetric = self.secondaryNames.first ?? "psnr"
                    }
                }
            } catch {
                DispatchQueue.main.async { self?.error = error.localizedDescription }
            }
        }
    }

    var flatRows: [TrainingFlatRow] {
        flatten(tree, depth: 0)
    }

    func toggleExpanded(_ runID: Int) {
        if expanded.contains(runID) { expanded.remove(runID) } else { expanded.insert(runID) }
    }

    func node(_ id: Int) -> RunTreeNode? { findNode(id, in: tree) }

    func run(id: Int) -> RunRecord? { findRun(id, in: tree) }

    var runNames: Set<String> { Set(Self.flattenRuns(tree).map(\.name)) }

    var anyRunning: Bool { Self.flattenRuns(tree).contains { $0.status == "running" } }

    func lastCheckpointStep(of runID: Int) -> Int? {
        node(runID)?.checkpoints.map(\.step).max()
    }

    func checkpoint(_ id: Int) -> CheckpointRecord? { findCheckpoint(id, in: tree) }

    func expandedBinding(_ runID: Int) -> Binding<Bool> {
        Binding(
            get: { self.expanded.contains(runID) },
            set: { open in
                if open { self.expanded.insert(runID) } else { self.expanded.remove(runID) }
            }
        )
    }

    private func flatten(_ nodes: [RunTreeNode], depth: Int) -> [TrainingFlatRow] {
        var rows: [TrainingFlatRow] = []
        for node in nodes {
            rows.append(TrainingFlatRow(id: .run(node.run.id), depth: depth))
            if expanded.contains(node.run.id) {
                for checkpoint in node.checkpoints {
                    rows.append(TrainingFlatRow(id: .checkpoint(checkpoint.id), depth: depth + 1))
                }
                rows.append(contentsOf: flatten(node.children, depth: depth + 1))
            }
        }
        return rows
    }

    func requestCheckpoint(_ run: RunRecord) {
        do {
            let db = try WhoodeoDB.openDefault()
            try db.requestCheckpoint(runID: run.id)
            pendingRunID = run.id
            pendingAfterStep = findNode(run.id, in: tree)?.checkpoints.map(\.step).max() ?? 0
            checkpointPending = true
            error = nil
        } catch {
            self.error = error.localizedDescription
        }
    }

    private func clearCheckpointPendingIfReady() {
        guard checkpointPending, let id = pendingRunID else { return }
        let step = findNode(id, in: tree)?.checkpoints.map(\.step).max() ?? 0
        if step > pendingAfterStep {
            checkpointPending = false
            pendingRunID = nil
        }
    }

    func requestStop(_ run: RunRecord) {
        do {
            let db = try WhoodeoDB.openDefault()
            try db.requestStop(runID: run.id)
            stopPending = true
            error = nil
        } catch {
            self.error = error.localizedDescription
        }
    }

    func requestDecay(_ run: RunRecord) {
        do {
            let db = try WhoodeoDB.openDefault()
            try db.requestDecay(runID: run.id)
            decayPending = true
            error = nil
        } catch {
            self.error = error.localizedDescription
        }
    }

    func deleteRun(_ run: RunRecord) {
        DispatchQueue.global(qos: .utility).async { [weak self] in
            do {
                guard let db = WhoodeoDB.shared else { throw WhoodeoDBError("Datenbank nicht geöffnet") }
                try db.deleteRun(id: run.id, removeFiles: true)
                DispatchQueue.main.async {
                    if self?.runID(of: self?.selection) == run.id {
                        self?.selection = nil
                    }
                    self?.refresh(immediately: true)
                }
            } catch {
                DispatchQueue.main.async { self?.error = error.localizedDescription }
            }
        }
    }

    func childRuns(of runID: Int) -> [RunRecord] {
        guard let node = findNode(runID, in: tree) else { return [] }
        return Self.flattenRuns(node.children)
    }

    func deleteCheckpoint(_ checkpoint: CheckpointRecord) {
        DispatchQueue.global(qos: .utility).async { [weak self] in
            do {
                guard let db = WhoodeoDB.shared else { throw WhoodeoDBError("Datenbank nicht geöffnet") }
                try db.deleteCheckpoint(id: checkpoint.id, removeFiles: true)
                DispatchQueue.main.async {
                    if self?.selection == .checkpoint(checkpoint.id) {
                        self?.selection = .run(checkpoint.runID)
                    }
                    self?.refresh(immediately: true)
                }
            } catch {
                DispatchQueue.main.async { self?.error = error.localizedDescription }
            }
        }
    }

    func olderCheckpoints(of runID: Int) -> [CheckpointRecord] {
        guard let checkpoints = node(runID)?.checkpoints, let latest = checkpoints.map(\.step).max() else { return [] }
        return checkpoints.filter { $0.step < latest }
    }

    func deleteOlderCheckpoints(of runID: Int) {
        let targets = olderCheckpoints(of: runID)
        guard !targets.isEmpty else { return }
        let ids = Set(targets.map(\.id))
        DispatchQueue.global(qos: .utility).async { [weak self] in
            do {
                guard let db = WhoodeoDB.shared else { throw WhoodeoDBError("Datenbank nicht geöffnet") }
                for checkpoint in targets {
                    try db.deleteCheckpoint(id: checkpoint.id, removeFiles: true)
                }
                DispatchQueue.main.async {
                    if case .checkpoint(let id) = self?.selection, ids.contains(id) {
                        self?.selection = .run(runID)
                    }
                    self?.refresh(immediately: true)
                }
            } catch {
                DispatchQueue.main.async { self?.error = error.localizedDescription }
            }
        }
    }

    func headline(for runID: Int) -> (step: Int?, loss: Double?) {
        if selectedRunID == runID {
            let train = metrics.filter { $0.split == "train" && $0.name == "total" }.sorted { $0.step < $1.step }
            if let last = train.last {
                return (last.step, last.value)
            }
        }
        if let held = headlines[runID] {
            return (held.step, held.loss)
        }
        if let run = findNode(runID, in: tree) {
            let step = run.checkpoints.map(\.step).max()
            let loss = run.checkpoints.last(where: { $0.valLoss != nil })?.valLoss
            return (step, loss)
        }
        return (nil, nil)
    }

    func chartSeries(metric: String, smooth: Bool) -> ChartSeries {
        var train = metrics.filter { $0.split == "train" && $0.name == metric }
            .map { ChartPoint(step: $0.step, value: $0.value) }
            .sorted { $0.step < $1.step }
        let raw = train
        let val = metrics.filter { $0.split == "val" && $0.name == metric }
            .map { ChartPoint(step: $0.step, value: $0.value) }
            .sorted { $0.step < $1.step }
        if smooth, train.count >= 3 {
            train = Self.ema(train, alpha: 0.2)
        }
        train = Self.downsample(train)
        return ChartSeries(train: train, val: val, trainLabel: smooth ? "Median (EMA)" : "Median", raw: raw, smooth: smooth)
    }

    func statTiles() -> [String] {
        var tiles: [String] = []
        if let last = metrics.filter({ $0.split == "val" && $0.name == "psnr" }).max(by: { $0.step < $1.step }) {
            tiles.append(String(format: "Val-PSNR %.2f", last.value))
        }
        if let last = metrics.filter({ $0.split == "val" && $0.name == "ssim" }).max(by: { $0.step < $1.step }) {
            tiles.append(String(format: "Val-SSIM %.3f", last.value))
        }
        if let last = metrics.filter({ $0.split == "train" && $0.name == "lr" }).max(by: { $0.step < $1.step }) {
            tiles.append(String(format: "lr %.2e", last.value))
        }
        if let last = metrics.filter({ $0.split == "train" && $0.name == "seconds" }).max(by: { $0.step < $1.step }), last.value > 0 {
            tiles.append(String(format: "%.1f s / Schritt", last.value))
            tiles.append(String(format: "%.2f Schritte / s", 1 / last.value))
        }
        if let last = metrics.filter({ $0.split == "train" && $0.name == "samples_per_sec" }).max(by: { $0.step < $1.step }) {
            tiles.append(String(format: "%.1f Samples / s", last.value))
        }
        return tiles
    }

    func cacheCount(for id: Int) -> Int { cacheCounts[id] ?? 0 }

    func packageURL(_ checkpoint: CheckpointRecord) -> URL? {
        let url = WhoodeoPaths.modelsDirectory.appendingPathComponent(checkpoint.relPath)
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }

    func parentStep(of run: RunRecord) -> Int? {
        guard let parent = run.parentCheckpointID else { return nil }
        return findCheckpoint(parent, in: tree)?.step
    }

    func parentName(of run: RunRecord) -> String? {
        guard let parent = run.parentCheckpointID else { return nil }
        return findCheckpoint(parent, in: tree)?.runDisplayName
    }

    func rename(_ run: RunRecord, label: String) {
        do {
            guard let db = WhoodeoDB.shared else { throw WhoodeoDBError("Datenbank nicht geöffnet") }
            try db.setRunLabel(runID: run.id, label: label)
            error = nil
        } catch {
            self.error = error.localizedDescription
        }
        refresh(immediately: true)
    }

    // Called when selection changes
    func onSelectionChange() {
        let id = runID(of: selection)
        if id != selectedRunID {
            reloadDetails(runID: id)
        }
    }

    private func startWatch() {
        watch = ChangeWatch(ChangeWatch.databaseFiles) { [weak self] in
            self?.refresh(immediately: false)
        }
    }

    static func same(_ a: [Int: (step: Int, loss: Double)], _ b: [Int: (step: Int, loss: Double)]) -> Bool {
        a.count == b.count && a.allSatisfy { key, value in b[key].map { $0 == value } ?? false }
    }

    /// Assigns only a different value, so an unchanged refresh does not redraw the view.
    private func set<T: Equatable>(_ path: ReferenceWritableKeyPath<TrainingBrowser, T>, _ value: T) {
        if self[keyPath: path] != value { self[keyPath: path] = value }
    }

    private func runID(of selection: TrainingSelection?) -> Int? {
        switch selection {
        case .run(let id): id
        case .checkpoint(let id): findCheckpoint(id, in: tree)?.runID
        case nil: nil
        }
    }

    private func findRun(_ id: Int, in nodes: [RunTreeNode]) -> RunRecord? {
        findNode(id, in: nodes)?.run
    }

    private static func status(of runID: Int, in nodes: [RunTreeNode]) -> String? {
        for node in nodes {
            if node.run.id == runID { return node.run.status }
            if let found = status(of: runID, in: node.children) { return found }
        }
        return nil
    }

    private static func flattenRuns(_ nodes: [RunTreeNode]) -> [RunRecord] {
        nodes.flatMap { [$0.run] + flattenRuns($0.children) }
    }

    private func findNode(_ id: Int, in nodes: [RunTreeNode]) -> RunTreeNode? {
        for node in nodes {
            if node.run.id == id { return node }
            if let found = findNode(id, in: node.children) { return found }
        }
        return nil
    }

    private func findCheckpoint(_ id: Int, in nodes: [RunTreeNode]) -> CheckpointRecord? {
        for node in nodes {
            if let found = node.checkpoints.first(where: { $0.id == id }) { return found }
            if let found = findCheckpoint(id, in: node.children) { return found }
        }
        return nil
    }

    private func metricsOf(runID: Int, split: String, name: String) -> [MetricPoint] {
        guard selectedRunID == runID else { return [] }
        return metrics.filter { $0.split == split && $0.name == name }.sorted { $0.step < $1.step }
    }

    /// Caps a train curve at `limit` points so Swift Charts stays fluid. Each bucket keeps
    /// its minimum and maximum, so spikes remain visible. Bucket edges follow a sticky
    /// step width so a new point does not shift the whole line.
    static func downsample(_ points: [ChartPoint], limit: Int = 800) -> [ChartPoint] {
        let count = points.count
        guard count > limit, limit >= 2 else { return points }
        let buckets = limit / 2
        let maxStep = max(points[count - 1].step, 1)
        let rawWidth = max(1, (maxStep + buckets - 1) / buckets)
        let width = max(1, Int(ChartAxisSpan.niceCeil(Double(rawWidth))))
        var result: [ChartPoint] = []
        result.reserveCapacity(limit)
        var i = 0
        while i < count {
            let edge = (points[i].step / width) * width
            let endEdge = edge + width
            var lo = points[i], hi = points[i]
            var j = i
            while j < count, points[j].step < endEdge {
                let point = points[j]
                if point.value < lo.value || (point.value == lo.value && point.step < lo.step) { lo = point }
                if point.value > hi.value || (point.value == hi.value && point.step > hi.step) { hi = point }
                j += 1
            }
            if lo.step <= hi.step {
                result.append(lo)
                if hi.step != lo.step { result.append(hi) }
            } else {
                result.append(hi)
                result.append(lo)
            }
            i = j
        }
        if let last = points.last, result.last?.step != last.step {
            result.append(last)
        }
        return result
    }

    static func ema(_ points: [ChartPoint], alpha: Double) -> [ChartPoint] {
        var value = points[0].value
        return points.map { point in
            value = alpha * point.value + (1 - alpha) * value
            return ChartPoint(step: point.step, value: value)
        }
    }

    private static func signature(_ tree: [RunTreeNode]) -> String {
        tree.map { node in
            let checks = node.checkpoints.map { "\($0.id):\($0.step):\($0.visibleInApp):\($0.valLoss ?? -1)" }.joined(separator: ",")
            return "\(node.run.id):\(node.run.status):\(node.run.finishedAt ?? ""):[\(checks)]{\(signature(node.children))}"
        }.joined(separator: "|")
    }

    private static func cacheCounts(in tree: [RunTreeNode]) -> [Int: Int] {
        var found: [Int: Int] = [:]
        func walk(_ nodes: [RunTreeNode]) {
            for node in nodes {
                // cacheCount is a run total; split later if needed. We fill per-run equally? No:
                // we'll just leave per-checkpoint counts to be computed separately.
                walk(node.children)
            }
        }
        walk(tree)
        return found
    }
}

private extension Array where Element == RunTreeNode {
    var allRunIDs: [Int] { flatMap(\.allRunIDs) }

    func containsRun(_ id: Int) -> Bool {
        contains { $0.run.id == id || $0.children.containsRun(id) }
    }

    func contains(_ selection: TrainingSelection) -> Bool {
        switch selection {
        case .run(let id): containsRun(id)
        case .checkpoint(let id): contains(where: { $0.checkpoints.contains { $0.id == id } || $0.children.contains(.checkpoint(id)) })
        }
    }
}

private extension RunTreeNode {
    var allRunIDs: [Int] { [run.id] + children.flatMap(\.allRunIDs) }
    var allCheckpoints: [CheckpointRecord] { checkpoints + children.flatMap(\.allCheckpoints) }
    var allRuns: [RunRecord] { [run] + children.flatMap(\.allRuns) }
}

// Reload details when the selection changes.
extension TrainingView {
    // Hook is applied via onChange in body; kept here so the browser stays simple.
}

