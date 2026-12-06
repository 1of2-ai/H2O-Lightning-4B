import Dispatch
import Foundation

/// Non-blocking Swift 6 lifecycle helpers for `H2OMetalDecider`.
///
/// Offloads synchronous `mmap` / tokenizer / PSO pipeline initialization and transient memory
/// reclamation onto a dedicated GCD worker queue so callers never stall Swift's cooperative pool
/// or the MainActor, with cooperative `Task` cancellation checks before starting work.
extension H2OMetalDecider {
    private static let lifecycleQueue = DispatchQueue(
        label: "com.h2olightning.metal.lifecycle",
        qos: .userInitiated,
        attributes: .concurrent
    )

    private static func runOffCooperativePool<T: Sendable>(
        _ body: @escaping @Sendable () throws -> T
    ) async throws -> T {
        try Task.checkCancellation()
        return try await withCheckedThrowingContinuation { continuation in
            Self.lifecycleQueue.async {
                if Task.isCancelled {
                    continuation.resume(throwing: CancellationError())
                    return
                }
                do {
                    continuation.resume(returning: try body())
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    /// Asynchronously load an `H2OMetalDecider` from a packaged release bundle directory without
    /// blocking Swift's cooperative thread pool.
    public static func loadAsync(
        bundleDir: URL,
        initialMaxSeq: Int? = nil,
        boxCtx: Int = 4096,
        profile: MetalDeviceProfile? = nil,
        naxMode: MetalDeviceProfile.NAXKernelMode = .auto,
        metallibURL: URL? = nil
    ) async throws -> H2OMetalDecider {
        try await runOffCooperativePool {
            try H2OMetalDecider(
                bundleDir: bundleDir,
                initialMaxSeq: initialMaxSeq,
                boxCtx: boxCtx,
                profile: profile,
                naxMode: naxMode,
                metallibURL: metallibURL
            )
        }
    }

    /// Asynchronously load an `H2OMetalDecider` from explicit `modelDir` and `.h2ometal` weights URL
    /// without blocking Swift's cooperative thread pool.
    public static func loadAsync(
        modelDir: URL,
        weightsURL: URL,
        initialMaxSeq: Int? = nil,
        boxCtx: Int = 4096,
        profile: MetalDeviceProfile? = nil,
        naxMode: MetalDeviceProfile.NAXKernelMode = .auto,
        metallibURL: URL? = nil
    ) async throws -> H2OMetalDecider {
        try await runOffCooperativePool {
            try H2OMetalDecider(
                modelDir: modelDir,
                weightsURL: weightsURL,
                initialMaxSeq: initialMaxSeq,
                boxCtx: boxCtx,
                profile: profile,
                naxMode: naxMode,
                metallibURL: metallibURL
            )
        }
    }

    /// Non-blocking Swift Concurrency variant of `releaseTransientMemory(includeStatefulCaches:)`.
    public func releaseTransientMemoryAsync(includeStatefulCaches: Bool = false) async throws {
        try Task.checkCancellation()
        try await gpuGate.withLockAsync {
            try Task.checkCancellation()
            try arena.releaseTransientMemory(includeStatefulCaches: includeStatefulCaches)
            visionEncoder.releaseScratchMemory()
        }
    }
}
