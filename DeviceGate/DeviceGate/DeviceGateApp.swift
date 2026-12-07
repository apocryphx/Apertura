//  DeviceGate — runs the AperturaResearch gates on an iOS device.
//  Launch arguments are forwarded to the research tool's main() (compiled into
//  libaperturagate.a as apertura_gate_main, see Tools/build_ios_gate.sh). "@DOCS" in an
//  argument expands to the app's Documents directory, where the model bundle is copied.
//  With no arguments the app idles and shows how to launch it.

import SwiftUI
import os

@_silgen_name("_Z18apertura_gate_mainiPPKc")
nonisolated func apertura_gate_main(_ argc: Int32, _ argv: UnsafePointer<UnsafePointer<CChar>?>) -> Int32

@main
struct DeviceGateApp: App {
    @State private var status = "idle — launch with gate arguments (devicectl … -- @DOCS/<bundle>.apml --swa-verify)"

    var body: some Scene {
        WindowGroup {
            Text(status).font(.footnote.monospaced()).padding()
                .task { await run() }
        }
    }

    private func run() async {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].path
        let args = CommandLine.arguments.dropFirst().map { $0.replacingOccurrences(of: "@DOCS", with: docs) }
        guard !args.isEmpty else { return }
        status = "running: " + args.joined(separator: " ")
        if ProcessInfo.processInfo.environment["DEVICEGATE_MEMTRACE"] != nil {
            // Memory headroom trace: how close the run gets to the per-app limit before a kill.
            Thread.detachNewThread {
                while true {
                    print(String(format: "[mem] available %.0f MB", Double(os_proc_available_memory()) / 1048576))
                    fflush(stdout); usleep(250_000)
                }
            }
        }
        let code: Int32 = await Task.detached(priority: .userInitiated) {
            setvbuf(stdout, nil, _IOLBF, 0)
            var cargs: [UnsafePointer<CChar>?] = (["DeviceGate"] + args).map { UnsafePointer(strdup($0)) }
            cargs.append(nil)
            let rc = apertura_gate_main(Int32(cargs.count - 1), cargs)
            fflush(stdout); fflush(stderr)
            return rc
        }.value
        print("DEVICEGATE EXIT \(code)")
        fflush(stdout)
        exit(code)
    }
}
