// dispatch-latency, Core ML on the Apple Neural Engine: the round trip of one
// prediction, and its cost per op, for chains of 1, 2, 4, ... dependent adds.
//
//   dispatch-coreml MODELDIR [--units ane|cpu|gpu|all] [--samples N] [--warmup N]
//
// MODELDIR holds the addK.mlpackage models of coreml_models.py. --units picks Core
// ML's compute units (ane: CPU and Neural Engine, the default). Core ML chooses the
// device per op and can keep ops on the CPU, so each model's row says which devices
// its compute plan chose: only the rows planned on the neural engine measure it.
import CoreML
import Foundation

func usage() -> Never {
    FileHandle.standardError.write("usage: dispatch-coreml MODELDIR [--units ane|cpu|gpu|all] [--samples N] [--warmup N]\n".data(using: .utf8)!)
    exit(2)
}

var args = Array(CommandLine.arguments.dropFirst())
guard let dir = args.first else { usage() }
args.removeFirst()
var samples = 2000, warmup = 200
var units = MLComputeUnits.cpuAndNeuralEngine, unitsName = "ane"
var i = 0
while i < args.count {
    guard i + 1 < args.count else { usage() }
    let v = args[i + 1]
    switch args[i] {
    case "--samples": samples = Int(v) ?? 0
    case "--warmup": warmup = Int(v) ?? -1
    case "--units":
        unitsName = v
        switch v {
        case "ane": units = .cpuAndNeuralEngine
        case "cpu": units = .cpuOnly
        case "gpu": units = .cpuAndGPU
        case "all": units = .all
        default: usage()
        }
    default: usage()
    }
    i += 2
}
if samples <= 0 || warmup < 0 { usage() }

func pct(_ v: [Double]) -> (Double, Double, Double) {
    let s = v.sorted()
    func at(_ q: Double) -> Double { s[Int(q * Double(s.count - 1) + 0.5)] }
    return (at(0.1), at(0.5), at(0.99))
}
func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e3 }

// The models, by chain length.
let fm = FileManager.default
let names = ((try? fm.contentsOfDirectory(atPath: dir)) ?? [])
    .filter { $0.hasPrefix("add") && $0.hasSuffix(".mlpackage") }
    .compactMap { n -> (Int, String)? in
        // add, digits only, .mlpackage: the names coreml_models.py writes and removes
        // (Int alone would also take "+1").
        let k = n.dropFirst(3).dropLast(".mlpackage".count)
        guard !k.isEmpty, k.allSatisfy({ ("0"..."9").contains($0) }) else { return nil }
        return Int(k).map { ($0, n) }
    }
    .sorted { $0.0 < $1.0 }
if names.isEmpty {
    FileHandle.standardError.write("dispatch-latency: no addK.mlpackage in \(dir)\n".data(using: .utf8)!)
    exit(1)
}

// The devices Core ML planned for a model's adds: "neural engine x N, cpu x M".
func plan(_ compiled: URL) async -> String {
    let cfg = MLModelConfiguration()
    cfg.computeUnits = units
    guard let p = try? await MLComputePlan.load(contentsOf: compiled, configuration: cfg),
          case let .program(program) = p.modelStructure,
          let main = program.functions["main"] else { return "unknown" }
    var counts: [String: Int] = [:]
    for op in main.block.operations where op.operatorName.hasSuffix("add") {
        let name: String
        switch p.deviceUsage(for: op)?.preferred {
        case .some(.neuralEngine): name = "neural engine"
        case .some(.gpu): name = "gpu"
        case .some(.cpu): name = "cpu"
        default: name = "unknown"
        }
        counts[name, default: 0] += 1
    }
    return counts.sorted { $0.key < $1.key }.map { "\($0.key) x \($0.value)" }.joined(separator: ", ")
}

func plans(_ urls: [URL]) -> [String] {
    let sema = DispatchSemaphore(value: 0)
    var out: [String] = []
    Task {
        for u in urls { out.append(await plan(u)) }
        sema.signal()
    }
    sema.wait()
    return out
}

// An input of the model's own shape, all zeros.
func input(_ m: MLModel) throws -> (MLFeatureProvider, Int) {
    guard let c = m.modelDescription.inputDescriptionsByName["x"]?.multiArrayConstraint else {
        throw NSError(domain: "dispatch-latency", code: 1, userInfo: [NSLocalizedDescriptionKey: "no input x"])
    }
    let x = try MLMultiArray(shape: c.shape, dataType: .float16)
    let n = c.shape.reduce(1) { $0 * $1.intValue }
    for k in 0..<n { x[k] = 0 }
    return (try MLDictionaryFeatureProvider(dictionary: ["x": x]), n)
}

// Synchronous timing: in an async context Swift would pick the async prediction,
// whose task hops would be timed too.
func time(_ m: MLModel, _ x: MLFeatureProvider, _ n: Int) throws -> [Double] {
    var v: [Double] = []
    for k in 0..<(warmup + n) {
        let t0 = now()
        _ = try m.prediction(from: x)
        let t1 = now()
        if k >= warmup { v.append(t1 - t0) }
    }
    return v
}

do {
    let cfg = MLModelConfiguration()
    cfg.computeUnits = units
    let compiled = try names.map { try MLModel.compileModel(at: URL(fileURLWithPath: dir).appendingPathComponent($0.1)) }
    let planned = plans(compiled)
    let models = try compiled.map { try MLModel(contentsOf: $0, configuration: cfg) }
    let (x, elems) = try input(models[0])
    print("api: Core ML (compute units: \(unitsName))")
    print("device: macOS \(ProcessInfo.processInfo.operatingSystemVersionString)")
    print("operation: a chain of K dependent fp16 adds of \(elems) elements; per model \(samples) samples (fewer for long chains) after \(warmup) warm-up")
    var fit: [String: [(Double, Double)]] = [:]   // by planned device: (K, median)
    for (j, (k, _)) in names.enumerated() {
        let n = max(20, samples / max(1, k / 8))
        let (p10, med, p99) = pct(try time(models[j], x, n))
        print(String(format: "  K = %4d: one prediction median %9.2f us (p10 %9.2f, p99 %9.2f), per add %8.3f us; planned: ",
                     k, med, p10, p99, med / Double(k)) + planned[j])
        if !planned[j].contains(",") {   // one device: its name, without the count
            let device = planned[j].replacingOccurrences(of: " x \\d+$", with: "", options: .regularExpression)
            fit[device, default: []].append((Double(k), med))
        }
    }
    // A least-squares line through the medians of the models planned wholly on one
    // device: its intercept is the round trip, its slope the cost of one add there.
    for (device, pts) in fit.sorted(by: { $0.key < $1.key }) where pts.count >= 2 {
        let n = Double(pts.count)
        let sx = pts.reduce(0) { $0 + $1.0 }, sy = pts.reduce(0) { $0 + $1.1 }
        let sxx = pts.reduce(0) { $0 + $1.0 * $1.0 }, sxy = pts.reduce(0) { $0 + $1.0 * $1.1 }
        let slope = (n * sxy - sx * sy) / (n * sxx - sx * sx)
        let icept = (sy - slope * sx) / n
        print(String(format: "  fit over the %d models on the %@: %9.2f us per prediction + %8.3f us per add",
                     pts.count, device, icept, slope))
    }
} catch {
    FileHandle.standardError.write("dispatch-latency: \(error)\n".data(using: .utf8)!)
    exit(1)
}
