//! The shared thread-pool handle (`Pool`).
//!
//! Moved from `littlebit-kernels` in Phase 3 so every sibling crate
//! (`littlebit-kernels`, `littlebit-format`, `littlebit-models`) can gate its
//! row-parallel kernels behind the **same** `parallel` feature and the same
//! pool type — e.g. the 128k–152k-row `lm_head` matvec in
//! `littlebit-format` and the LittleBit layer kernels in
//! `littlebit-kernels` share one pool during single-token decode.
//!
//! Without the `parallel` feature (or with `pool: None`) every kernel that
//! accepts `Option<&Pool>` degrades gracefully to serial execution.

/// Thread-pool handle. Constructed once (e.g. sized to the physical cores)
/// and shared by reference across all parallel kernels of the engine.
pub struct Pool {
    #[cfg(feature = "parallel")]
    inner: std::sync::Arc<rayon::ThreadPool>,
    #[cfg(not(feature = "parallel"))]
    _serial: (),
}

impl Pool {
    /// Build a pool with `n` threads (`n < 2` or unsupported builds fall
    /// back to serial execution).
    pub fn new(n: usize) -> Pool {
        #[cfg(feature = "parallel")]
        {
            if n >= 2 {
                match rayon::ThreadPoolBuilder::new().num_threads(n).build() {
                    Ok(p) => {
                        return Pool {
                            inner: std::sync::Arc::new(p),
                        };
                    }
                    Err(_) => {
                        return Pool {
                            inner: std::sync::Arc::new(dummy_pool()),
                        };
                    }
                }
            }
            Pool {
                inner: std::sync::Arc::new(dummy_pool()),
            }
        }
        #[cfg(not(feature = "parallel"))]
        {
            let _ = n;
            Pool { _serial: () }
        }
    }

    /// Number of worker threads actually backing this pool (1 = serial).
    pub fn n_threads(&self) -> usize {
        #[cfg(feature = "parallel")]
        {
            if is_dummy(&self.inner) {
                1
            } else {
                self.inner.current_num_threads().max(1)
            }
        }
        #[cfg(not(feature = "parallel"))]
        {
            1
        }
    }

    /// Run `f` inside this pool (on one of its worker threads), returning
    /// `f`'s result to the caller. This is the one sanctioned entry point for
    /// sibling kernel crates that hold a `&Pool` and want to run their own
    /// rayon parallel iterators under it.
    ///
    /// Serial builds simply call `f()` (and drop the `Send` bounds).
    #[cfg(feature = "parallel")]
    pub fn install<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        self.inner.install(f)
    }

    /// Serial twin of [`Self::install`] (identical call sites compile under
    /// both feature configurations).
    #[cfg(not(feature = "parallel"))]
    pub fn install<R>(&self, f: impl FnOnce() -> R) -> R {
        f()
    }
}

#[cfg(feature = "parallel")]
impl Clone for Pool {
    fn clone(&self) -> Self {
        Pool {
            inner: self.inner.clone(),
        }
    }
}

#[cfg(feature = "parallel")]
fn dummy_pool() -> rayon::ThreadPool {
    // Single-thread "pool": every install() call just runs inline.
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("1-thread pool")
}

#[cfg(feature = "parallel")]
fn is_dummy(p: &rayon::ThreadPool) -> bool {
    p.current_num_threads() <= 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_constructs_and_installs() {
        let p = Pool::new(2);
        assert!(p.n_threads() >= 1);
        let v = p.install(|| vec![1u32, 2, 3]);
        assert_eq!(v, vec![1, 2, 3]);
    }
}
