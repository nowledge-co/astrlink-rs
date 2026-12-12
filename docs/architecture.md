# Architecture contract

The crate executes one hash-pinned INT8 BERT graph. It is not a general ONNX executor. The loader verifies buffers before protobuf decoding. The tensor loader checks names, dimensions and quantization metadata before constructing the network.

## Numerical execution

The tokenizer loads the publisher's tokenizer JSON without truncation or padding. The scanner adds start and end tokens to each window. `scan.rs` owns the window length and overlap. Each window starts its position IDs at zero and has its own dynamic activation quantization range.

The integer dot products use widened accumulation. GELU uses the erf definition. Weight packing changes memory layout without changing quantized values. Each distinct uncached window takes a worker turn before it enters the pool; repeated identical window sequences share one evaluation. Among current waiters, the scan with the fewest windows left to start goes next. Ties use the order in which callers joined the queue for this turn. Running windows are not preempted. A scan’s last distinct uncached window can reserve the whole pool if all workers are free and nobody else is waiting. It can then split independent outputs across workers without changing the arithmetic order of any output.

For each overlap token, the scanner chooses the prediction farthest from a window edge. Ties use the earlier window. BIO decoding runs over the complete selected token sequence. An unmatched I tag starts a span. Zero-width tokens do not start or end spans. A span score is the minimum selected token probability.

## Ownership and bounds

A `Model` owns immutable weights, a tokenizer, a compute pool and an admission counter. Its clones share those resources. Each `Session` owns its cache and requires exclusive mutable access for a scan. A cache key is the complete window token sequence. The session cannot change models. Thresholds apply after cache lookup and decoding.

A scan follows these states:

| State | Next state or terminal result | Owner |
| --- | --- | --- |
| Requested | Admitted, Busy, Cancelled, invalid configuration | Calling thread |
| Admitted | Tokenized, input error, Cancelled | RAII permit |
| Tokenized | Computing, input error, Cancelled | Calling thread |
| Computing | Selected, inference error, Cancelled | Shared pool; caller hands out windows by turn and waits |
| Selected | Complete | Calling thread |

The permit remains held until workers settle and the call returns. No task detaches. Admission has no waiter queue. Only admitted scans wait for worker turns, so at most `max_in_flight` scans wait. Waiters recheck cancellation on wake-up and poll at 20 ms intervals; this is not a deadline. A steady stream of short scans can delay a long one. `Options` limits input bytes before tokenization and tokens after tokenization. Cache capacity limits both keys and predictions because every entry has a fixed maximum window length. FIFO eviction avoids a second recency policy.

Successful scans cover every content token. Errors contain no partial `Scan`. Cancellation is cooperative; a running tokenizer operation or model layer finishes before the next check. Cache updates occur only after complete inference and a final cancellation check. A cancellation that races with completion can arrive after that check.

The cache retains token IDs, which can reveal input. It has no disk format, global registry or cross-session lookup. Clear or drop it when the data owner changes. Allocation release does not guarantee memory zeroization.

## Port boundary

The port retains fixed model windows, quantized weights, overlap selection and shared CPU budgets from Magpie. It uses Hugging Face's Rust tokenizer and Rust resource ownership. See [Magpie CPU compatibility](upstream.md) for the corresponding implementations and their differences.

Outer text chunks, cross-text batching, value propagation and masking policies are application concerns. Fixed token windows can lose cache hits after an early edit; an unchanged window always has the same result. CoreML and Intel NPU execution require separate backends and hardware qualification.
