import AppKit
import Charts
import ImageIO
import SwiftUI

/// Val pictures of the selected run, shown under the charts in Modelle: a gallery of all samples of one
/// step, a large view of one sample, and a slider over the steps to watch it learn.
struct ValPreviewPane: View {
    let runName: String
    let preferredStep: Int?
    let steps: [Int]

    @State private var step: Int?
    /// `meta.json` of every step, read once in the background.
    @State private var pages: [Int: ValPreview.Page] = [:]
    /// Sample shown large, nil for the gallery.
    @State private var opened: Int?
    @State private var kind: ValPreview.Kind = .pred
    @State private var output = 0
    @State private var playing = false
    @State private var blinking = false

    private struct PagesKey: Hashable {
        var run: String
        var steps: [Int]
    }

    private struct PrefetchKey: Hashable {
        var run: String
        var step: Int?
        var opened: Int?
        var kind: ValPreview.Kind
        var output: Int
        var ready: Bool
    }

    private var page: ValPreview.Page? { step.flatMap { pages[$0] } }
    /// A leftover B from a step or run that has only one output.
    private var shownOutput: Int { min(output, (page?.meta.samples.first?.outputCount ?? 1) - 1) }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Validierungsbilder")
                .font(.headline)
            if steps.isEmpty {
                Text("Noch keine Validierungsbilder gespeichert — erscheinen automatisch beim nächsten Val-Schritt oder per `whoodeo-train val-preview <ckpt-id>`.")
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
            } else {
                stepBar
                if let page {
                    toolbar(page)
                    if let opened, let row = page.meta.samples.first(where: { $0.index == opened }) {
                        ValViewer(
                            page: page, row: row, kind: kind, output: shownOutput,
                            curve: curve(sample: row.index)
                        )
                    } else {
                        ValGallery(page: page, kind: kind, output: shownOutput) { opened = $0 }
                    }
                } else {
                    Text("Dieser Val-Schritt hat keine lesbaren Bilder.")
                        .foregroundStyle(.secondary)
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .onAppear { reconcile() }
        .onChange(of: runName) { _, _ in
            pages = [:]
            step = nil
            opened = nil
            playing = false
            blinking = false
            reconcile()
        }
        .onChange(of: steps) { _, _ in reconcile() }
        .onChange(of: preferredStep) { _, new in
            if let new, steps.contains(new) { step = new }
        }
        .task(id: PagesKey(run: runName, steps: steps)) {
            await loadPages()
        }
        .task(id: PrefetchKey(run: runName, step: step, opened: opened, kind: kind, output: shownOutput, ready: step.flatMap { pages[$0] } != nil)) {
            await prefetch()
        }
        .task(id: playing) {
            while playing, !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(150))
                advance()
            }
        }
        .task(id: blinking) {
            // About 25 Hz: the two outputs alternate like the fields they stand for.
            while blinking, !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(40))
                output = 1 - output
            }
        }
    }

    // MARK: Controls

    private var stepBar: some View {
        let list = steps
        let index = step.flatMap { list.firstIndex(of: $0) } ?? 0
        return HStack(spacing: 10) {
            Button {
                playing.toggle()
            } label: {
                Image(systemName: playing ? "pause.fill" : "play.fill")
                    .frame(width: 16)
            }
            .disabled(list.count < 2)
            .help("Die Schritte nacheinander abspielen")
            if list.count > 1 {
                Slider(
                    value: Binding(
                        get: { Double(index) },
                        set: { step = list[min(max(Int($0.rounded()), 0), list.count - 1)] }
                    ),
                    in: 0...Double(list.count - 1), step: 1
                )
            } else {
                Spacer()
            }
            Text(step.map { "Schritt \($0)" } ?? "")
                .font(.callout.monospacedDigit())
                .foregroundStyle(.secondary)
                .frame(minWidth: 96, alignment: .trailing)
        }
        .controlSize(.small)
    }

    private func toolbar(_ page: ValPreview.Page) -> some View {
        let outputs = page.meta.samples.first?.outputCount ?? 1
        return HStack(spacing: 12) {
            if opened != nil {
                Button {
                    opened = nil
                    blinking = false
                } label: {
                    Label("Alle Bilder", systemImage: "square.grid.2x2")
                }
                .buttonStyle(.bordered)
            }
            Picker("Bild", selection: $kind) {
                ForEach(ValPreview.Kind.allCases, id: \.self) { item in
                    Text(item.title).tag(item)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .frame(maxWidth: 300)
            if outputs > 1 {
                Picker("Ausgabe", selection: $output) {
                    Text("A").tag(0)
                    Text("B").tag(1)
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .frame(maxWidth: 90)
                .disabled(blinking)
                .help("Erstes oder zweites Ausgabebild des Fensters")
                if opened != nil {
                    Toggle(isOn: $blinking) {
                        Label("A/B", systemImage: "arrow.left.arrow.right")
                    }
                    .toggleStyle(.button)
                    .help("A und B mit etwa 25 Hz abwechseln")
                }
            }
            Spacer()
        }
        .controlSize(.small)
    }

    // MARK: State

    private func reconcile() {
        let list = steps
        if let step, list.contains(step) { return }
        if let preferredStep, list.contains(preferredStep) {
            step = preferredStep
        } else {
            step = list.last
        }
    }


    private func advance() {
        let list = steps
        guard list.count > 1 else {
            playing = false
            return
        }
        let index = step.flatMap { list.firstIndex(of: $0) } ?? -1
        step = list[(index + 1) % list.count]
    }

    private func loadPages() async {
        let run = runName
        let missing = steps.filter { pages[$0] == nil }
        guard !missing.isEmpty else { return }
        let loaded = await Task.detached(priority: .userInitiated) {
            missing.compactMap { ValPreview.load(runName: run, step: $0) }
        }.value
        guard !Task.isCancelled else { return }
        for page in loaded { pages[page.meta.step] = page }
    }

    /// Decodes what the slider is about to show: this step's thumbnails, or a few neighbouring full pictures.
    private func prefetch() async {
        guard let step else { return }
        let urls: [URL]
        let thumb: Bool
        let pages = pages
        let output = shownOutput
        let near = steps.sorted { abs($0 - step) < abs($1 - step) }
        if let opened {
            thumb = false
            urls = near.prefix(8).compactMap { pages[$0] }.map { $0.url(sample: opened, kind: kind, output: output) }
        } else if let page = pages[step] {
            thumb = true
            urls = page.meta.samples.map { page.url(sample: $0.index, kind: kind, output: output) }
        } else {
            return
        }
        await Task.detached(priority: .utility) {
            for url in urls {
                if Task.isCancelled { return }
                if thumb { _ = ValImage.thumbnail(at: url) } else { _ = ValImage.image(at: url) }
            }
        }.value
    }

    /// PSNR of one sample over the steps.
    private func curve(sample: Int) -> [ValCurvePoint] {
        steps.compactMap { value in
            guard let row = pages[value]?.meta.samples.first(where: { $0.index == sample }),
                  let psnr = row.psnr(output: shownOutput) else { return nil }
            return ValCurvePoint(step: value, psnr: psnr)
        }
    }
}

private struct ValCurvePoint: Identifiable {
    var step: Int
    var psnr: Double
    var id: Int { step }
}

// MARK: Gallery

private struct ValGallery: View {
    let page: ValPreview.Page
    let kind: ValPreview.Kind
    let output: Int
    let open: (Int) -> Void

    var body: some View {
        LazyVGrid(columns: [GridItem(.adaptive(minimum: 200), spacing: 12, alignment: .top)], spacing: 12) {
            ForEach(page.meta.samples) { row in
                Button {
                    open(row.index)
                } label: {
                    VStack(alignment: .leading, spacing: 4) {
                        AsyncValImage(url: page.url(sample: row.index, kind: kind, output: output), thumbnail: true)
                            .frame(maxWidth: .infinity)
                            .aspectRatio(16.0 / 9.0, contentMode: .fit)
                            .background(Color.secondary.opacity(0.08))
                            .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                        Text(row.caption(output: output))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .lineLimit(2)
                            .multilineTextAlignment(.leading)
                    }
                }
                .buttonStyle(.plain)
            }
        }
    }
}

// MARK: Large view

/// One sample, large. Zoom and section stay while step, input/output/target and A/B change; only another
/// sample starts at fit again.
private struct ValViewer: View {
    let page: ValPreview.Page
    let row: ValPreview.Sample
    let kind: ValPreview.Kind
    let output: Int
    let curve: [ValCurvePoint]

    @State private var zoom: CGFloat = 1
    @State private var offset: CGSize = .zero
    @State private var followFit = true
    @State private var viewport = CGSize(width: 800, height: 520)
    @State private var imageSize: CGSize = .zero

    private var url: URL { page.url(sample: row.index, kind: kind, output: output) }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            zoomBar
            Text(row.caption(output: output))
                .font(.callout)
                .foregroundStyle(.secondary)
            pane
                .frame(maxWidth: .infinity)
                .frame(height: 520)
                .background(Color.secondary.opacity(0.08), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
            if curve.count > 1 {
                Chart(curve) { point in
                    LineMark(x: .value("Schritt", point.step), y: .value("PSNR", point.psnr))
                        .foregroundStyle(Color.secondary)
                    PointMark(x: .value("Schritt", point.step), y: .value("PSNR", point.psnr))
                        .foregroundStyle(point.step == page.meta.step ? Color.accentColor : Color.secondary)
                        .symbolSize(point.step == page.meta.step ? 60 : 16)
                }
                .chartYScale(domain: .automatic(includesZero: false))
                .chartXAxisLabel("Schritt")
                .chartYAxisLabel("PSNR dieses Bildes")
                .frame(height: 110)
            }
        }
        .task(id: row.index) {
            let source = page.url(sample: row.index, kind: .pred, output: 0)
            imageSize = await Task.detached(priority: .userInitiated) { ValImage.pixelSize(of: source) }.value
            applyFit()
        }
    }

    private var zoomBar: some View {
        HStack(spacing: 8) {
            Button("Einpassen") { applyFit() }
            Button("100 %") { setZoom(1) }
            Button("200 %") { setZoom(2) }
            Button("400 %") { setZoom(4) }
            Text("\(Int((zoom * 100).rounded())) %")
                .font(.caption.monospacedDigit())
                .foregroundStyle(.secondary)
                .frame(minWidth: 56, alignment: .leading)
            Spacer()
            Text("Pinch oder ⌘-Scroll zum Zoomen, Ziehen oder Scrollen zum Verschieben. Zoom und Ausschnitt bleiben beim Umschalten erhalten.")
                .font(.caption)
                .foregroundStyle(.secondary)
                .lineLimit(2)
        }
        .controlSize(.small)
        .buttonStyle(.bordered)
    }

    private var pane: some View {
        GeometryReader { geo in
            ZStack {
                Color.clear
                AsyncValImage(url: url)
                    .frame(width: imageSize.width * zoom, height: imageSize.height * zoom)
                    .offset(offset)
            }
            .frame(width: geo.size.width, height: geo.size.height)
            .clipped()
            .contentShape(Rectangle())
            .overlay {
                WheelCatcher(
                    onMagnify: { factor, point in
                        zoom(by: factor, around: point, in: geo.size)
                    },
                    onScroll: { delta, point, asZoom in
                        if asZoom {
                            let factor = pow(1.0015, Double(-delta.height))
                            zoom(by: factor, around: point, in: geo.size)
                            return true
                        }
                        // Only pans when the zoomed image has room in that direction; otherwise the page scrolls.
                        return pan(by: CGSize(width: delta.width, height: -delta.height), in: geo.size)
                    },
                    onDrag: { delta in
                        pan(by: delta, in: geo.size)
                    }
                )
            }
            .onAppear {
                viewport = geo.size
                if followFit { applyFit() }
            }
            .onChange(of: geo.size) { _, new in
                viewport = new
                if followFit { applyFit() } else { clampOffset(in: new) }
            }
        }
    }

    private func fitScale(in size: CGSize = .zero) -> CGFloat {
        let view = size == .zero ? viewport : size
        guard imageSize.width > 0, imageSize.height > 0, view.width > 0, view.height > 0 else { return 1 }
        return min(view.width / imageSize.width, view.height / imageSize.height)
    }

    private func applyFit() {
        followFit = true
        zoom = max(fitScale(), 0.05)
        offset = .zero
    }

    private func setZoom(_ value: CGFloat) {
        followFit = false
        zoom(to: value, around: CGPoint(x: viewport.width / 2, y: viewport.height / 2), in: viewport)
    }

    private func zoom(by factor: CGFloat, around point: CGPoint, in size: CGSize) {
        zoom(to: zoom * factor, around: point, in: size)
    }

    private func zoom(to target: CGFloat, around point: CGPoint, in size: CGSize) {
        guard imageSize.width > 0, imageSize.height > 0 else { return }
        let minimum = min(fitScale(in: size) * 0.5, 0.25)
        let next = min(max(target, minimum), 16)
        let origin = imageOrigin(zoom: zoom, offset: offset, in: size)
        let imagePoint = CGPoint(x: (point.x - origin.x) / zoom, y: (point.y - origin.y) / zoom)
        let newOrigin = CGPoint(x: point.x - imagePoint.x * next, y: point.y - imagePoint.y * next)
        let centered = CGPoint(
            x: (size.width - imageSize.width * next) / 2,
            y: (size.height - imageSize.height * next) / 2
        )
        followFit = false
        zoom = next
        offset = CGSize(width: newOrigin.x - centered.x, height: newOrigin.y - centered.y)
        clampOffset(in: size)
    }

    /// Returns whether the image actually moved (false at the edge or when it fits).
    @discardableResult
    private func pan(by delta: CGSize, in size: CGSize) -> Bool {
        let before = offset
        offset = CGSize(width: offset.width + delta.width, height: offset.height + delta.height)
        clampOffset(in: size)
        let moved = abs(offset.width - before.width) + abs(offset.height - before.height) > 0.01
        if moved { followFit = false }
        return moved
    }

    private func imageOrigin(zoom: CGFloat, offset: CGSize, in size: CGSize) -> CGPoint {
        CGPoint(
            x: (size.width - imageSize.width * zoom) / 2 + offset.width,
            y: (size.height - imageSize.height * zoom) / 2 + offset.height
        )
    }

    private func clampOffset(in size: CGSize) {
        let scaled = CGSize(width: imageSize.width * zoom, height: imageSize.height * zoom)
        // If the image is smaller than the viewport on an axis, keep it centered on that axis.
        let maxW = scaled.width <= size.width ? 0 : (scaled.width - size.width) / 2
        let maxH = scaled.height <= size.height ? 0 : (scaled.height - size.height) / 2
        offset = CGSize(
            width: min(max(offset.width, -maxW), maxW),
            height: min(max(offset.height, -maxH), maxH)
        )
    }
}

/// Pinch and ⌘/⌥-scroll zoom the preview; plain scrolling pans a zoomed image. When there is nothing
/// to pan (image fits, or at its edge), the scroll goes on to the outer detail ScrollView, so the page
/// stays scrollable with the pointer over the pictures. One gesture (incl. momentum) keeps one target.
private struct WheelCatcher: NSViewRepresentable {
    var onMagnify: (CGFloat, CGPoint) -> Void
    /// delta, point, zoom; returns whether the preview used the event.
    var onScroll: (CGSize, CGPoint, Bool) -> Bool
    var onDrag: (CGSize) -> Void

    func makeNSView(context: Context) -> CatcherView {
        let view = CatcherView()
        view.onMagnify = onMagnify
        view.onScroll = onScroll
        view.onDrag = onDrag
        return view
    }

    func updateNSView(_ view: CatcherView, context: Context) {
        view.onMagnify = onMagnify
        view.onScroll = onScroll
        view.onDrag = onDrag
    }

    final class CatcherView: NSView {
        var onMagnify: ((CGFloat, CGPoint) -> Void)?
        var onScroll: ((CGSize, CGPoint, Bool) -> Bool)?
        var onDrag: ((CGSize) -> Void)?
        private var lastDrag: CGPoint?
        /// Target of the current trackpad gesture: true = page, false = preview, nil = not decided.
        private var gestureToPage: Bool?

        override var acceptsFirstResponder: Bool { true }
        override var isFlipped: Bool { true }

        override func magnify(with event: NSEvent) {
            onMagnify?(1 + event.magnification, convert(event.locationInWindow, from: nil))
        }

        override func scrollWheel(with event: NSEvent) {
            let point = convert(event.locationInWindow, from: nil)
            let zoomKeys = event.modifierFlags.contains(.command) || event.modifierFlags.contains(.option)
            let precise = event.hasPreciseScrollingDeltas
            if zoomKeys {
                let delta = precise ? event.scrollingDeltaY : event.scrollingDeltaY * 20
                _ = onScroll?(CGSize(width: 0, height: delta), point, true)
                return
            }
            let scale: CGFloat = precise ? 1 : 20
            let delta = CGSize(width: event.scrollingDeltaX * scale, height: event.scrollingDeltaY * scale)
            let starts = event.phase.contains(.began) || (event.phase.isEmpty && event.momentumPhase.isEmpty)
            if starts || gestureToPage == nil {
                let used = onScroll?(delta, point, false) ?? false
                gestureToPage = !used
                if !used { super.scrollWheel(with: event) }
            } else if gestureToPage == true {
                super.scrollWheel(with: event)
            } else {
                _ = onScroll?(delta, point, false)
            }
            if event.momentumPhase.contains(.ended) || event.phase.contains(.cancelled) {
                gestureToPage = nil
            }
        }

        override func mouseDown(with event: NSEvent) {
            lastDrag = convert(event.locationInWindow, from: nil)
        }

        override func mouseDragged(with event: NSEvent) {
            let point = convert(event.locationInWindow, from: nil)
            if let lastDrag {
                let delta = CGSize(width: point.x - lastDrag.x, height: point.y - lastDrag.y)
                onDrag?(delta)
            }
            lastDrag = point
        }

        override func mouseUp(with event: NSEvent) {
            lastDrag = nil
        }

        override func resetCursorRects() {
            addCursorRect(bounds, cursor: .openHand)
        }
    }
}

/// Decoded val PNGs. The caches hold finished bitmaps, so showing one is a lookup and the decoding happens
/// in the background, ahead of the slider.
private enum ValImage {
    private static let full: NSCache<NSURL, NSImage> = {
        let cache = NSCache<NSURL, NSImage>()
        cache.totalCostLimit = 600 << 20
        return cache
    }()
    private static let small: NSCache<NSURL, NSImage> = {
        let cache = NSCache<NSURL, NSImage>()
        cache.totalCostLimit = 64 << 20
        return cache
    }()
    static let thumbnailPixels = 480

    static func cached(_ url: URL, thumbnail: Bool) -> NSImage? {
        (thumbnail ? small : full).object(forKey: url as NSURL)
    }

    static func image(at url: URL) -> NSImage? {
        if let hit = full.object(forKey: url as NSURL) { return hit }
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let bitmap = CGImageSourceCreateImageAtIndex(
                source, 0, [kCGImageSourceShouldCacheImmediately: true] as CFDictionary
              )
        else { return nil }
        return store(bitmap, in: full, key: url)
    }

    static func thumbnail(at url: URL) -> NSImage? {
        if let hit = small.object(forKey: url as NSURL) { return hit }
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceShouldCacheImmediately: true,
            kCGImageSourceThumbnailMaxPixelSize: thumbnailPixels,
        ]
        guard let bitmap = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary)
        else { return nil }
        return store(bitmap, in: small, key: url)
    }

    private static func store(_ bitmap: CGImage, in cache: NSCache<NSURL, NSImage>, key: URL) -> NSImage {
        let image = NSImage(cgImage: bitmap, size: NSSize(width: bitmap.width, height: bitmap.height))
        cache.setObject(image, forKey: key as NSURL, cost: bitmap.width * bitmap.height * 4)
        return image
    }

    /// Width and height from the PNG header, without decoding the pixels.
    static func pixelSize(of url: URL) -> CGSize {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let width = props[kCGImagePropertyPixelWidth] as? NSNumber,
              let height = props[kCGImagePropertyPixelHeight] as? NSNumber
        else { return .zero }
        return CGSize(width: width.doubleValue, height: height.doubleValue)
    }
}

/// Shows the cached bitmap at once, otherwise decodes in the background; the previous picture stays until then.
private struct AsyncValImage: View {
    let url: URL
    var thumbnail = false
    @State private var loaded: NSImage?
    @State private var loadedURL: URL?

    var body: some View {
        Group {
            if let shown = ValImage.cached(url, thumbnail: thumbnail) ?? (loadedURL == url ? loaded : nil) {
                Image(nsImage: shown)
                    .resizable()
                    .interpolation(thumbnail ? .medium : .none)
                    .antialiased(false)
                    .scaledToFit()
            } else {
                Color.clear
            }
        }
        .task(id: url) {
            if ValImage.cached(url, thumbnail: thumbnail) != nil { return }
            let thumb = thumbnail
            let image = await Task.detached(priority: .userInitiated) {
                thumb ? ValImage.thumbnail(at: url) : ValImage.image(at: url)
            }.value
            loaded = image
            loadedURL = url
        }
    }
}
