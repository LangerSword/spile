//! Full attention for the 10 non-recurrent Qwen4 blocks: GQA with partial
//! rotary, q/k RMS norms, and the sparse indexer that picks which cached keys
//! to attend to.
