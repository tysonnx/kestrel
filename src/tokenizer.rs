//! Byte-level tokenizer: ids 0..=255 are raw bytes, plus BOS and EOS.

pub const BOS: u32 = 256;
pub const EOS: u32 = 257;
pub const VOCAB: usize = 258;

pub fn encode(text: &str) -> Vec<u32> {
    let mut v = Vec::with_capacity(text.len() + 1);
    v.push(BOS);
    v.extend(text.bytes().map(u32::from));
    v
}

pub fn decode(tokens: &[u32]) -> String {
    let bytes: Vec<u8> = tokens.iter().filter(|&&t| t < 256).map(|&t| t as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Incremental decoder for streaming: holds back an incomplete UTF-8 sequence
/// instead of emitting a replacement char mid-codepoint.
#[derive(Default)]
pub struct Utf8Stream {
    buf: Vec<u8>,
}

impl Utf8Stream {
    pub fn push(&mut self, token: u32) -> String {
        if token >= 256 {
            return String::new();
        }
        self.buf.push(token as u8);
        match std::str::from_utf8(&self.buf) {
            Ok(s) => {
                let out = s.to_owned();
                self.buf.clear();
                out
            }
            Err(e) if e.error_len().is_none() && self.buf.len() < 4 => {
                let v = e.valid_up_to();
                let out = String::from_utf8_lossy(&self.buf[..v]).into_owned();
                self.buf.drain(..v);
                out
            }
            Err(_) => {
                let out = String::from_utf8_lossy(&self.buf).into_owned();
                self.buf.clear();
                out
            }
        }
    }

    pub fn flush(&mut self) -> String {
        let out = String::from_utf8_lossy(&self.buf).into_owned();
        self.buf.clear();
        out
    }
}
