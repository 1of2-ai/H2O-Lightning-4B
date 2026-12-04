import Dispatch
import Foundation

/// Internal FIFO serialization gate for GPU staging, command-buffer encoding, and readback.
///
/// Supports both synchronous callers (suspending on a `DispatchSemaphore` only when contended)
/// and Swift Concurrency `async` callers (suspending on a `CheckedContinuation`, never blocking
/// Swift's cooperative thread pool), with strict FIFO handoff and direct ownership transfer.
internal final class GPUExecutionGate: @unchecked Sendable {
    private enum Waiter {
        case sync(DispatchSemaphore)
        case async(CheckedContinuation<Void, Never>)
    }

    private let lock = NSLock()
    private var isLocked = false
    private var waiters: [Waiter] = []
    private var waiterHead = 0

    private func tryAcquire() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        if !isLocked {
            isLocked = true
            return true
        }
        return false
    }

    private func acquireSync() {
        lock.lock()
        if !isLocked {
            isLocked = true
            lock.unlock()
            return
        }
        let sem = DispatchSemaphore(value: 0)
        waiters.append(.sync(sem))
        lock.unlock()
        sem.wait()
    }

    private func enqueueAsync(_ continuation: CheckedContinuation<Void, Never>) {
        lock.lock()
        if !isLocked {
            isLocked = true
            lock.unlock()
            continuation.resume()
            return
        }
        waiters.append(.async(continuation))
        lock.unlock()
    }

    private func acquireAsync() async {
        if tryAcquire() { return }
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            enqueueAsync(continuation)
        }
    }

    private func release() {
        lock.lock()
        if waiterHead < waiters.count {
            let next = waiters[waiterHead]
            waiterHead += 1
            if waiterHead == waiters.count {
                waiters.removeAll(keepingCapacity: true)
                waiterHead = 0
            } else if waiterHead >= 64 && waiterHead * 2 >= waiters.count {
                waiters.removeFirst(waiterHead)
                waiterHead = 0
            }
            // Ownership transfers directly to `next` while `isLocked` remains `true` (no barging).
            lock.unlock()
            switch next {
            case .sync(let sem):
                sem.signal()
            case .async(let cont):
                cont.resume()
            }
        } else {
            isLocked = false
            lock.unlock()
        }
    }

    func withLockSync<T>(_ body: () throws -> T) rethrows -> T {
        acquireSync()
        defer { release() }
        return try body()
    }

    func withLockAsync<T>(_ body: () async throws -> T) async rethrows -> T {
        await acquireAsync()
        defer { release() }
        return try await body()
    }
}
