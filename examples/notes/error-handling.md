# Error Handling
Rust models recoverable errors with Result<T, E> and the ? operator for propagation.
There are no exceptions; failure is a value the caller must handle.
Panics are for unrecoverable bugs, not ordinary control flow.
