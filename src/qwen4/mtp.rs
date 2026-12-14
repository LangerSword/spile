//! One-step Qwen4 NextN draft. The proposer has independent KV history and
//! sees only committed input tokens and the preceding decoder residual.
use super::{attention, hc, moe, Hc, Qwen4Model};
use crate::{ops::rmsnorm, spec::AcceptStats};

pub(super) struct Draft {
    kv: attention::AttnCache,
    head: Hc,
    previous: Vec<f32>,
    pub stats: AcceptStats,
}
// The multi-token API (`propose_chain`, `*_kv`) is called by block.rs's
// batched verification loop, which lands separately; until then only tests
// exercise the chain helper, so silence the "never used" lint for this impl.
#[allow(dead_code)]
impl Draft {
    pub fn new(m: &Qwen4Model, ctx: usize, half: bool) -> Result<Self, &'static str> {
        let c = &m.cfg;
        let n = m.nextn.as_ref().ok_or("checkpoint has no NextN head")?;
        if c.n_nextn != 1
            || m.layers.last().is_none_or(|l| l.full.is_none())
            || n.enorm.len() != c.hidden
            || n.hnorm.len() != c.hidden * c.hc_count
            || n.eh_proj.cols() != 2 * c.hidden
            || n.eh_proj.rows() != c.hidden
        {
            return Err("unsupported NextN layout");
        }
        Ok(Self {
            kv: attention::AttnCache::for_layer(c, ctx, c.n_layers - 1, half),
            head: Hc {
                norm: n.hc_head_norm.clone(),
                down_inject: n.hc_head_down.clone(),
                up: n.hc_head_up.clone(),
            },
            previous: Vec::new(),
            stats: AcceptStats::new(),
        })
    }
    pub fn commit(&mut self, stream: Vec<f32>) {
        self.previous = stream;
    }
    pub fn propose(&mut self, m: &Qwen4Model, token: u32, project: bool) -> Option<u32> {
        self.propose_step(m, token, project).map(|(next, _)| next)
    }

    /// Draft `depth` tokens in a row, each NextN step consuming the token the
    /// previous step produced.
    ///
    /// The first step reads the committed decoder stream (as [`propose`] does);
    /// after each step the draft block's own output stream is committed, so
    /// step `i + 1` sees the stream step `i` produced. Stops early - returning
    /// fewer than `depth` tokens - when the committed stream is missing or the
    /// draft KV history has no room left for another position.
    pub fn propose_chain(&mut self, m: &Qwen4Model, token: u32, depth: usize) -> Vec<u32> {
        let depth = depth.min(self.kv.room());
        chain_tokens(token, depth, |t| self.propose_chained_step(m, t))
    }

    /// One chained step: propose, then hand the block's output stream to the
    /// next step by committing it.
    fn propose_chained_step(&mut self, m: &Qwen4Model, token: u32) -> Option<u32> {
        let (next, stream) = self.propose_step(m, token, true)?;
        self.commit(stream);
        Some(next)
    }

    /// The draft KV history's position, for tests and capacity checks.
    pub fn kv_len(&self) -> usize {
        self.kv.len()
    }

    /// Capture the draft history so [`restore_kv`](Self::restore_kv) can rewind
    /// it after a rejected draft.
    ///
    /// Besides the KV rows this saves the committed stream, because
    /// [`propose_chain`](Self::propose_chain) replaces it with each draft
    /// step's own stream: a rollback that left that stale would feed the next
    /// chain a stream from a token the target never accepted.
    pub fn snapshot_kv(&self) -> KvSnapshot {
        KvSnapshot {
            kv: self.kv.snapshot(),
            previous: self.previous.clone(),
        }
    }

    /// Rewind the draft history to a [`snapshot_kv`](Self::snapshot_kv).
    pub fn restore_kv(&mut self, snap: &KvSnapshot) {
        self.kv.restore(&snap.kv);
        self.previous.clone_from(&snap.previous);
    }

    /// Rewind only the KV history, keeping the latest committed stream.
    ///
    /// The decode-loop verification this supports runs target steps between
    /// drafting and rejecting, and each of those commits a newer stream;
    /// restoring the snapshot's stream would feed the next chain a stale one.
    pub fn restore_kv_history(&mut self, snap: &KvSnapshot) {
        self.kv.restore(&snap.kv);
    }

    /// Advance the draft history over one committed token without proposing.
    ///
    /// The sequential path gets this for free: every prefill step runs inside
    /// the block flow. A batched verify consumes the accepted tokens in one
    /// target forward, so the draft's own history has to be walked afterwards
    /// by exactly the number of positions the target kept.
    pub fn advance(&mut self, m: &Qwen4Model, token: u32) {
        self.propose_step(m, token, false);
    }

    /// One NextN step, also returning the draft block's output stream (the
    /// value `commit` would store) so a chained step can feed the next one.
    fn propose_step(
        &mut self,
        m: &Qwen4Model,
        token: u32,
        project: bool,
    ) -> Option<(u32, Vec<f32>)> {
        if self.previous.is_empty() {
            return None;
        }
        let c = &m.cfg;
        let n = m.nextn.as_ref().unwrap();
        let layer = m.layers.last().unwrap();
        let h = c.hidden;
        let mut emb = vec![0.; h];
        m.token_embd.row(token as usize, &mut emb);
        let mut pair = vec![0.; 2 * h];
        rmsnorm(&emb, &n.enorm, c.eps, &mut pair[..h]);
        let mut hn = vec![0.; self.previous.len()];
        rmsnorm(&self.previous, &n.hnorm, c.eps, &mut hn);
        let mut stream = vec![0.; hn.len()];
        for (src, dst) in hn.chunks_exact(h).zip(stream.chunks_exact_mut(h)) {
            pair[h..].copy_from_slice(src);
            n.eh_proj.matvec(&pair, dst);
        }
        let x = hc::mix(c, &layer.hc_attn, &stream);
        let pos = self.kv.len();
        let y = attention::forward(c, layer.full.as_ref().unwrap(), &x, pos, &mut self.kv);
        // Only the attention cache must advance during prompt ingestion.
        if !project {
            return None;
        }
        stream = hc::apply(c, &layer.hc_attn, &stream, &y);
        let x = hc::mix(c, &layer.hc_ffn, &stream);
        let y = moe::forward(c, &layer.moe, &x);
        stream = hc::apply(c, &layer.hc_ffn, &stream, &y);
        let x = hc::mix(c, &self.head, &stream);
        let mut scores = vec![0.; c.vocab];
        m.output.matvec(&x, &mut scores);
        Some((crate::model::argmax(&scores) as u32, stream))
    }
}

/// A draft rollback point: the KV history plus the stream the last accepted
/// decoder position committed.
#[allow(dead_code)] // Returned to block.rs's verification loop; see the impl note.
pub struct KvSnapshot {
    kv: attention::Snapshot,
    previous: Vec<f32>,
}

/// Chain `depth` drafting steps: each step gets the token the previous step
/// produced, and a step that cannot propose ends the chain early.
#[allow(dead_code)] // Only propose_chain and the tests call it; see the impl note.
fn chain_tokens<F>(token: u32, depth: usize, mut step: F) -> Vec<u32>
where
    F: FnMut(u32) -> Option<u32>,
{
    let mut out = Vec::with_capacity(depth);
    let mut tok = token;
    for _ in 0..depth {
        let Some(next) = step(tok) else { break };
        out.push(next);
        tok = next;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::chain_tokens;

    #[test]
    fn each_step_is_fed_the_token_the_previous_step_produced() {
        let mut seen = Vec::new();
        let out = chain_tokens(7, 4, |t| {
            seen.push(t);
            Some(t * 2 + 1)
        });
        // Step 0 sees the caller's token; every later step sees the draft output.
        assert_eq!(seen, vec![7, 15, 31, 63]);
        assert_eq!(out, vec![15, 31, 63, 127]);
    }

    #[test]
    fn a_step_that_cannot_propose_ends_the_chain_early() {
        let out = chain_tokens(1, 5, |t| if t == 3 { None } else { Some(t + 1) });
        // 1 -> 2, 2 -> 3, then the step for token 3 declines.
        assert_eq!(out, vec![2, 3]);
    }

    #[test]
    fn zero_depth_proposes_nothing_and_calls_no_step() {
        let mut calls = 0;
        let out = chain_tokens(9, 0, |_| {
            calls += 1;
            Some(0)
        });
        assert!(out.is_empty());
        assert_eq!(calls, 0);
    }

    #[test]
    fn a_chain_is_exactly_depth_steps_when_every_step_proposes() {
        let mut calls = 0;
        let out = chain_tokens(0, 3, |t| {
            calls += 1;
            Some(t + 1)
        });
        assert_eq!(calls, 3);
        assert_eq!(out, vec![1, 2, 3]);
    }
}
