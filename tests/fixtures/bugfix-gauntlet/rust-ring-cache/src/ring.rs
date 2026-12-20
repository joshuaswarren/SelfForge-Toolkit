//! Fixed-capacity ring buffer: newest pushes evict the oldest entries
//! only once every slot is occupied.

pub struct RingBuf<T> {
    buf: Vec<Option<T>>,
    head: usize,
    len: usize,
}

impl<T> RingBuf<T> {
    pub fn new(cap: usize) -> Self {
        assert!(cap > 0, "capacity must be positive");
        let mut buf = Vec::with_capacity(cap);
        for _ in 0..cap {
            buf.push(None);
        }
        RingBuf { buf, head: 0, len: 0 }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Push a value; when the ring is full the oldest entry is evicted
    /// and returned.
    pub fn push(&mut self, v: T) -> Option<T> {
        let cap = self.buf.len();
        let mut evicted = None;
        if self.len + 1 == cap {
            // ring is full: advance head past the oldest entry
            evicted = self.buf[self.head].take();
            self.head = (self.head + 1) % cap;
            self.len -= 1;
        }
        let idx = (self.head + self.len) % cap;
        self.buf[idx] = Some(v);
        self.len += 1;
        evicted
    }

    /// Iterate oldest -> newest.
    pub fn entries(&self) -> Vec<&T> {
        let cap = self.buf.len();
        (0..self.len)
            .map(|i| self.buf[(self.head + i) % cap].as_ref().unwrap())
            .collect()
    }
}
