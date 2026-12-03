import SwiftUI

/// The time plan of the open film: how many copies it drops, and the few frames dropped without being
/// a copy (so the rate stays constant), listed by time. A click shows the frame in the window.
struct TimePlanSheet: View {
    @EnvironmentObject private var session: Session
    @Environment(\.dismiss) private var dismiss
    @State private var selection: Int?

    private struct Extra: Identifiable {
        var frame: Int
        var id: Int { frame }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            if let plan = session.timePlan {
                summary(plan)
                if plan.extras.isEmpty {
                    Spacer()
                } else {
                    Text("Verworfene Bilder ohne Dublette").font(.subheadline.weight(.semibold))
                    Table(plan.extras.map(Extra.init), selection: $selection) {
                        TableColumn("Zeit") { Text(Self.clock($0.frame, plan.sourceFps)).monospacedDigit() }
                            .width(min: 90, ideal: 110)
                        TableColumn("Quellbild") { Text(String($0.frame + 1)).monospacedDigit() }
                    }
                    .onChange(of: selection) { _, next in
                        if let next { session.showSourceFrame(next) }
                    }
                }
            } else {
                Text("Kein Zeitplan. Automatisch einstellen, um den Film zu messen.")
                    .foregroundStyle(.secondary)
            }
            HStack {
                Spacer()
                Button("Fertig") { dismiss() }
                    .keyboardShortcut(.defaultAction)
            }
        }
        .padding(16)
        .frame(minWidth: 480, minHeight: 360)
    }

    private func summary(_ plan: TimePlan) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Zeitstruktur").font(.headline)
            Text(plan.note).font(.callout)
            if plan.accepted {
                let share = Double(plan.copies) / Double(max(plan.usable, 1)) * 100
                Text("\(plan.copies) verworfene Kopien (\(share.formatted(.number.precision(.fractionLength(1)))) % der Bilder) · \(plan.extras.count) ohne Dublette · \(plan.cycle - 1) von \(plan.cycle) Bildern bleiben · Plan \(plan.hash)")
                    .font(.caption)
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
            } else {
                Text("nicht übernommen · Plan \(plan.hash)")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            if let warning = Self.warning(plan) {
                Label(warning, systemImage: "exclamationmark.triangle")
                    .font(.caption)
                    .foregroundStyle(.orange)
            }
        }
    }

    /// One line for the panel when many frames had no copy to drop or the file is short.
    static func warning(_ plan: TimePlan?) -> String? {
        guard let plan, plan.accepted else { return nil }
        var parts: [String] = []
        if plan.drops.count > 0, plan.extras.count * 20 > plan.drops.count {
            parts.append("\(Int((Double(plan.extras.count) / Double(plan.drops.count) * 100).rounded())) % der verworfenen Bilder sind keine Kopien")
        }
        if plan.truncated { parts.append("Datei endet nach Bild \(plan.usable)\(plan.declared > plan.usable ? " von \(plan.declared)" : "")") }
        return parts.isEmpty ? nil : parts.joined(separator: " · ")
    }

    static func clock(_ frame: Int, _ fps: Double) -> String {
        let seconds = Double(frame) / max(fps, 1)
        let whole = Int(seconds)
        return String(format: "%d:%02d:%02d.%02d", whole / 3600, whole / 60 % 60, whole % 60, Int((seconds - Double(whole)) * 100))
    }
}
