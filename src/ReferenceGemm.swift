import Foundation

/**
 * Reference CPU implementation of GEMM.
 * C = alpha * (A * B) + beta * C
 */
public func referenceGemm(
    M: Int32, N: Int32, K: Int32,
    alpha: Float,
    A: UnsafePointer<Float>,
    B: UnsafePointer<Float>,
    beta: Float,
    C: UnsafeMutablePointer<Float>
) {
    for i in 0..<Int(M) {
        for j in 0..<Int(N) {
            var sum: Float = 0.0
            for k in 0..<Int(K) {
                sum += A[i * Int(K) + k] * B[k * Int(N) + j]
            }
            C[i * Int(N) + j] = alpha * sum + beta * C[i * Int(N) + j]
        }
    }
}
