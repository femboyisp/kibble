# Async
Futures in Rust are lazy state machines that do nothing until awaited.
An async runtime like tokio drives them on a work-stealing thread pool.
Awaiting a future yields control back to the runtime until the future is ready.
