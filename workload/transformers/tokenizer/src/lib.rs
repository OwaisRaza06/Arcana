#![forbid(unsafe_code)]

//! Safe Rust implementation of a byte-level BPE tokenizer.
//!
//! Training uses frequency-compressed pre-tokenized pieces. When a merge is
//! selected, only pieces containing that pair are revisited. Encoding uses a
//! rank-priority heap over a linked sequence, avoiding repeated whole-piece
//! scans.

use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyModule, PySet, PyType};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs;
use std::io::BufRead;
use std::sync::OnceLock;

const BASE_VOCAB_SIZE: usize = 256;
const FORMAT_VERSION: u32 = 1;
const PRETOKENIZER_NAME: &str = "gpt2-lite-v1";
const PRETOKENIZER_PATTERN: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)| ?\p{L}+| ?\p{N}{1,3}| ?[^\s\p{L}\p{N}]+|\s+";

type Pair = (u32, u32);

static PRETOKENIZER: OnceLock<Regex> = OnceLock::new();

fn pretokenizer() -> &'static Regex {
    PRETOKENIZER.get_or_init(|| {
        Regex::new(PRETOKENIZER_PATTERN)
            .expect("the built-in pre-tokenizer regular expression must be valid")
    })
}

#[derive(Debug)]
struct Word {
    tokens: Vec<u32>,
    frequency: u64,
}

#[derive(Serialize, Deserialize)]
struct TokenizerFile {
    format_version: u32,
    pretokenizer: String,
    merges: Vec<[u32; 2]>,
}

#[pyclass(frozen, module = "rust_bpe._rust_bpe")]
struct BPETokenizer {
    /// Token ID -> byte sequence. IDs 0..255 are the individual byte values.
    vocab: Vec<Vec<u8>>,
    /// Merge order. The token created by merges[i] has ID 256 + i.
    merges: Vec<Pair>,
    /// (left token, right token) -> resulting token ID.
    merge_ranks: HashMap<Pair, u32>,
}

impl BPETokenizer {
    fn check_vocab_size(vocab_size: usize) -> Result<(), String> {
        if vocab_size < BASE_VOCAB_SIZE {
            return Err(format!(
                "vocab_size must be at least {BASE_VOCAB_SIZE} for byte-level BPE"
            ));
        }
        if (vocab_size as u128) > (u32::MAX as u128) + 1 {
            return Err("vocab_size exceeds the supported token ID range".to_owned());
        }
        Ok(())
    }

    fn add_text_pieces(
        text: &str,
        piece_frequencies: &mut HashMap<Vec<u8>, u64>,
    ) -> Result<(), String> {
        for matched in pretokenizer().find_iter(text) {
            let piece = matched.as_str().as_bytes().to_vec();
            let count = piece_frequencies.entry(piece).or_insert(0);
            *count = count
                .checked_add(1)
                .ok_or_else(|| "corpus frequency overflowed u64".to_owned())?;
        }
        Ok(())
    }

    fn train_inner(
        text: &str,
        vocab_size: usize,
        min_frequency: u64,
    ) -> Result<Self, String> {
        Self::check_vocab_size(vocab_size)?;
        if min_frequency == 0 {
            return Err("min_frequency must be at least 1".to_owned());
        }

        let mut piece_frequencies = HashMap::<Vec<u8>, u64>::new();
        Self::add_text_pieces(text, &mut piece_frequencies)?;
        Self::train_from_piece_frequencies(piece_frequencies, vocab_size, min_frequency)
    }

    fn train_from_piece_frequencies(
        piece_frequencies: HashMap<Vec<u8>, u64>,
        vocab_size: usize,
        min_frequency: u64,
    ) -> Result<Self, String> {
        Self::check_vocab_size(vocab_size)?;
        if min_frequency == 0 {
            return Err("min_frequency must be at least 1".to_owned());
        }

        // Identical pre-tokenized pieces share one token sequence and a count.
        let mut words = Vec::<Word>::with_capacity(piece_frequencies.len());
        for (piece, frequency) in piece_frequencies {
            if frequency == 0 || piece.is_empty() {
                continue;
            }
            words.push(Word {
                tokens: piece.into_iter().map(u32::from).collect(),
                frequency,
            });
        }

        // A merge reduces at least one token in each unique piece it touches,
        // so this is an upper bound on the number of useful merge steps. It
        // also avoids reserving an enormous target vocabulary for a tiny corpus.
        let max_possible_merges = words.iter().try_fold(0_usize, |total, word| {
            total.checked_add(word.tokens.len().saturating_sub(1))
        }).ok_or_else(|| "training corpus is too large to index on this platform".to_owned())?;
        let merge_capacity = (vocab_size - BASE_VOCAB_SIZE).min(max_possible_merges);
        let vocab_capacity = BASE_VOCAB_SIZE
            .checked_add(merge_capacity)
            .ok_or_else(|| "training vocabulary size overflows this platform".to_owned())?;
        let mut vocab = Vec::with_capacity(vocab_capacity);
        for byte in 0_u16..=255 {
            vocab.push(vec![byte as u8]);
        }

        // Pair frequency is weighted by how often its pre-tokenized piece
        // occurs in the corpus. pair_words lets us revisit only affected pieces.
        let mut pair_counts = HashMap::<Pair, u64>::new();
        let mut pair_words = HashMap::<Pair, HashSet<usize>>::new();

        for (word_id, word) in words.iter().enumerate() {
            for window in word.tokens.windows(2) {
                let pair = (window[0], window[1]);
                let count = pair_counts.entry(pair).or_insert(0);
                *count = count
                    .checked_add(word.frequency)
                    .ok_or_else(|| "pair frequency overflowed u64".to_owned())?;
                pair_words.entry(pair).or_default().insert(word_id);
            }
        }

        // Highest frequency wins. Reverse(pair) makes ties deterministic by
        // choosing the lexicographically smallest pair of token IDs.
        let mut candidates = BinaryHeap::<(u64, Reverse<Pair>)>::new();
        for (&pair, &count) in &pair_counts {
            candidates.push((count, Reverse(pair)));
        }

        let mut merges = Vec::<Pair>::with_capacity(merge_capacity);
        let mut merge_ranks = HashMap::<Pair, u32>::with_capacity(merge_capacity);

        while vocab.len() < vocab_size {
            let Some((frequency, Reverse(pair))) = candidates.pop() else {
                break;
            };

            // Discard stale heap entries left behind by earlier pair updates.
            if pair_counts.get(&pair).copied() != Some(frequency) {
                continue;
            }
            if frequency < min_frequency {
                break;
            }

            let Some(affected_words) = pair_words.remove(&pair) else {
                pair_counts.remove(&pair);
                continue;
            };
            if affected_words.is_empty() {
                pair_counts.remove(&pair);
                continue;
            }

            let new_id = u32::try_from(vocab.len())
                .map_err(|_| "vocabulary exhausted the u32 token ID range".to_owned())?;
            let (left_token, right_token) = pair;

            let left_bytes = vocab
                .get(left_token as usize)
                .ok_or_else(|| "internal error: invalid left token ID".to_owned())?;
            let right_bytes = vocab
                .get(right_token as usize)
                .ok_or_else(|| "internal error: invalid right token ID".to_owned())?;
            let mut merged_bytes = Vec::with_capacity(left_bytes.len() + right_bytes.len());
            merged_bytes.extend_from_slice(left_bytes);
            merged_bytes.extend_from_slice(right_bytes);
            vocab.push(merged_bytes);
            merges.push(pair);
            merge_ranks.insert(pair, new_id);

            let mut changed_pairs = HashSet::<Pair>::new();

            for word_id in affected_words {
                let frequency_for_word = words[word_id].frequency;
                let old_tokens = std::mem::take(&mut words[word_id].tokens);
                let mut old_unique_pairs = HashSet::<Pair>::new();

                // Remove the old adjacent-pair contributions for this word.
                for window in old_tokens.windows(2) {
                    let old_pair = (window[0], window[1]);
                    let remove_pair_count = {
                        let old_count = pair_counts
                            .get_mut(&old_pair)
                            .ok_or_else(|| "internal error: missing pair count".to_owned())?;
                        *old_count = old_count
                            .checked_sub(frequency_for_word)
                            .ok_or_else(|| "internal error: pair count underflow".to_owned())?;
                        *old_count == 0
                    };
                    if remove_pair_count {
                        pair_counts.remove(&old_pair);
                    }
                    old_unique_pairs.insert(old_pair);
                    changed_pairs.insert(old_pair);
                }

                // Remove this word from each old pair's reverse index.
                for old_pair in old_unique_pairs {
                    let remove_entry = if let Some(word_ids) = pair_words.get_mut(&old_pair) {
                        word_ids.remove(&word_id);
                        word_ids.is_empty()
                    } else {
                        false
                    };
                    if remove_entry {
                        pair_words.remove(&old_pair);
                    }
                }

                // Apply the selected merge left-to-right, matching ordinary BPE
                // behavior for overlapping occurrences such as (a, a, a).
                let mut new_tokens = Vec::with_capacity(old_tokens.len());
                let mut index = 0;
                while index < old_tokens.len() {
                    if index + 1 < old_tokens.len()
                        && old_tokens[index] == left_token
                        && old_tokens[index + 1] == right_token
                    {
                        new_tokens.push(new_id);
                        index += 2;
                    } else {
                        new_tokens.push(old_tokens[index]);
                        index += 1;
                    }
                }

                // Add the new adjacent-pair contributions and reverse indexes.
                for window in new_tokens.windows(2) {
                    let new_pair = (window[0], window[1]);
                    let count = pair_counts.entry(new_pair).or_insert(0);
                    *count = count
                        .checked_add(frequency_for_word)
                        .ok_or_else(|| "pair frequency overflowed u64".to_owned())?;
                    pair_words.entry(new_pair).or_default().insert(word_id);
                    changed_pairs.insert(new_pair);
                }

                words[word_id].tokens = new_tokens;
            }

            // Push fresh counts. Old heap entries remain and are ignored lazily.
            for changed_pair in changed_pairs {
                if let Some(&count) = pair_counts.get(&changed_pair) {
                    candidates.push((count, Reverse(changed_pair)));
                }
            }
        }

        Ok(Self {
            vocab,
            merges,
            merge_ranks,
        })
    }

    fn encode_piece(&self, piece: &str, output: &mut Vec<u32>) {
        let bytes = piece.as_bytes();
        if bytes.is_empty() {
            return;
        }
        if bytes.len() == 1 {
            output.push(u32::from(bytes[0]));
            return;
        }

        // Each original byte is a node. Merges delete right-hand nodes and
        // relink the surviving left-hand node, so heap candidates can be
        // invalidated with constant-time neighbor checks.
        let length = bytes.len();
        let mut tokens: Vec<u32> = bytes.iter().copied().map(u32::from).collect();
        let mut previous: Vec<Option<usize>> = (0..length)
            .map(|index| index.checked_sub(1))
            .collect();
        let mut next: Vec<Option<usize>> = (0..length)
            .map(|index| (index + 1 < length).then_some(index + 1))
            .collect();
        let mut alive = vec![true; length];

        // Min-heap by merge rank, then by left position for deterministic
        // left-to-right resolution of equal-rank overlapping candidates.
        let mut heap = BinaryHeap::<Reverse<(u32, usize, usize, u32)>>::new();
        for left in 0..(length - 1) {
            self.push_encode_candidate(left, left + 1, &tokens, &mut heap);
        }

        while let Some(Reverse((rank, left, right, new_id))) = heap.pop() {
            if !alive[left] || !alive[right] || next[left] != Some(right) {
                continue;
            }
            if self.merge_ranks.get(&(tokens[left], tokens[right])).copied() != Some(new_id)
                || new_id as usize != BASE_VOCAB_SIZE + rank as usize
            {
                continue;
            }

            tokens[left] = new_id;
            alive[right] = false;
            let after = next[right];
            next[left] = after;
            if let Some(after_index) = after {
                previous[after_index] = Some(left);
            }

            if let Some(before) = previous[left] {
                self.push_encode_candidate(before, left, &tokens, &mut heap);
            }
            if let Some(after_index) = next[left] {
                self.push_encode_candidate(left, after_index, &tokens, &mut heap);
            }
        }

        // Node zero is never deleted: merges always retain their left node.
        let mut current = Some(0_usize);
        while let Some(index) = current {
            if alive[index] {
                output.push(tokens[index]);
            }
            current = next[index];
        }
    }

    fn push_encode_candidate(
        &self,
        left: usize,
        right: usize,
        tokens: &[u32],
        heap: &mut BinaryHeap<Reverse<(u32, usize, usize, u32)>>,
    ) {
        if let Some(&new_id) = self.merge_ranks.get(&(tokens[left], tokens[right])) {
            let rank = new_id - BASE_VOCAB_SIZE as u32;
            heap.push(Reverse((rank, left, right, new_id)));
        }
    }

    fn encode_inner(&self, text: &str) -> Vec<u32> {
        let mut encoded = Vec::with_capacity(text.len());
        for matched in pretokenizer().find_iter(text) {
            self.encode_piece(matched.as_str(), &mut encoded);
        }
        encoded
    }

    fn decode_bytes_inner(&self, tokens: &[u32]) -> Result<Vec<u8>, String> {
        let mut decoded = Vec::<u8>::new();
        for &token_id in tokens {
            let token = self
                .vocab
                .get(token_id as usize)
                .ok_or_else(|| format!("token ID {token_id} is outside this vocabulary"))?;
            decoded.extend_from_slice(token);
        }
        Ok(decoded)
    }

    fn from_model_file(model: TokenizerFile) -> Result<Self, String> {
        if model.format_version != FORMAT_VERSION {
            return Err(format!(
                "unsupported tokenizer file version {}; expected {}",
                model.format_version, FORMAT_VERSION
            ));
        }
        if model.pretokenizer != PRETOKENIZER_NAME {
            return Err(format!(
                "unsupported pre-tokenizer {}; expected {}",
                model.pretokenizer, PRETOKENIZER_NAME
            ));
        }
        if (model.merges.len() as u128)
            > ((u32::MAX as u128) + 1 - BASE_VOCAB_SIZE as u128)
        {
            return Err("tokenizer file contains too many merges".to_owned());
        }

        let total_vocab_size = BASE_VOCAB_SIZE
            .checked_add(model.merges.len())
            .ok_or_else(|| "tokenizer vocabulary size overflows this platform".to_owned())?;
        let mut vocab = Vec::<Vec<u8>>::with_capacity(total_vocab_size);
        for byte in 0_u16..=255 {
            vocab.push(vec![byte as u8]);
        }
        let mut merge_ranks = HashMap::<Pair, u32>::with_capacity(model.merges.len());
        let mut merges = Vec::<Pair>::with_capacity(model.merges.len());

        for (index, pair_array) in model.merges.into_iter().enumerate() {
            let pair = (pair_array[0], pair_array[1]);
            let expected_id = BASE_VOCAB_SIZE + index;
            if pair.0 as usize >= expected_id || pair.1 as usize >= expected_id {
                return Err(format!(
                    "invalid merge at index {index}: merge inputs must refer to earlier tokens"
                ));
            }
            if merge_ranks.contains_key(&pair) {
                return Err(format!("duplicate merge pair at index {index}"));
            }

            let left = vocab[pair.0 as usize].clone();
            let right = vocab[pair.1 as usize].clone();
            let mut merged = Vec::with_capacity(left.len() + right.len());
            merged.extend_from_slice(&left);
            merged.extend_from_slice(&right);
            vocab.push(merged);
            merge_ranks.insert(pair, expected_id as u32);
            merges.push(pair);
        }

        Ok(Self {
            vocab,
            merges,
            merge_ranks,
        })
    }

    fn model_file(&self) -> TokenizerFile {
        TokenizerFile {
            format_version: FORMAT_VERSION,
            pretokenizer: PRETOKENIZER_NAME.to_owned(),
            merges: self.merges.iter().map(|&(a, b)| [a, b]).collect(),
        }
    }
}

#[pymethods]
impl BPETokenizer {
    /// Train a tokenizer from a Python string.
    ///
    /// `vocab_size` includes the 256 base byte tokens. `min_frequency=1`
    /// allows the trainer to use every available pair until the target size
    /// is reached or no pairs remain.
    #[classmethod]
    #[pyo3(signature = (text, vocab_size, min_frequency=1))]
    fn train(
        _class: &Bound<'_, PyType>,
        py: Python<'_>,
        text: &str,
        vocab_size: usize,
        min_frequency: u64,
    ) -> PyResult<Self> {
        py.detach(|| Self::train_inner(text, vocab_size, min_frequency))
            .map_err(PyValueError::new_err)
    }

    /// Train from a UTF-8 text file. The file is read and processed in Rust.
    #[classmethod]
    #[pyo3(signature = (path, vocab_size, min_frequency=1))]
    fn train_from_file(
        _class: &Bound<'_, PyType>,
        py: Python<'_>,
        path: String,
        vocab_size: usize,
        min_frequency: u64,
    ) -> PyResult<Self> {
        let result = py.detach(move || {
            BPETokenizer::check_vocab_size(vocab_size).map_err(|error| (false, error))?;
            if min_frequency == 0 {
                return Err((false, "min_frequency must be at least 1".to_owned()));
            }

            let file = fs::File::open(&path).map_err(|error| (true, error.to_string()))?;
            let mut reader = std::io::BufReader::new(file);
            let mut line = String::new();
            let mut piece_frequencies = HashMap::<Vec<u8>, u64>::new();

            loop {
                line.clear();
                let bytes_read = reader
                    .read_line(&mut line)
                    .map_err(|error| (true, error.to_string()))?;
                if bytes_read == 0 {
                    break;
                }
                BPETokenizer::add_text_pieces(&line, &mut piece_frequencies)
                    .map_err(|error| (false, error))?;
            }

            BPETokenizer::train_from_piece_frequencies(
                piece_frequencies,
                vocab_size,
                min_frequency,
            )
            .map_err(|error| (false, error))
        });
        result.map_err(|(is_io_error, message)| {
            if is_io_error {
                PyIOError::new_err(message)
            } else {
                PyValueError::new_err(message)
            }
        })
    }

    /// Train from an iterable of strings, such as a generator of documents.
    /// Each yielded string is processed independently; the iterable itself is
    /// never materialized as a Python list.
    #[classmethod]
    #[pyo3(signature = (texts, vocab_size, min_frequency=1))]
    fn train_from_iterator(
        _class: &Bound<'_, PyType>,
        py: Python<'_>,
        texts: &Bound<'_, PyAny>,
        vocab_size: usize,
        min_frequency: u64,
    ) -> PyResult<Self> {
        Self::check_vocab_size(vocab_size).map_err(PyValueError::new_err)?;
        if min_frequency == 0 {
            return Err(PyValueError::new_err("min_frequency must be at least 1"));
        }

        let iterator = texts.try_iter()?;
        let mut piece_frequencies = HashMap::<Vec<u8>, u64>::new();
        for item in &iterator {
            let text: String = item?.extract()?;
            Self::add_text_pieces(&text, &mut piece_frequencies)
                .map_err(PyValueError::new_err)?;
        }

        py.detach(move || {
            Self::train_from_piece_frequencies(piece_frequencies, vocab_size, min_frequency)
        })
        .map_err(PyValueError::new_err)
    }

    /// Load a tokenizer previously saved with `.save()`.
    #[classmethod]
    fn load(_class: &Bound<'_, PyType>, path: String) -> PyResult<Self> {
        let bytes = fs::read(&path).map_err(|error| PyIOError::new_err(error.to_string()))?;
        let model: TokenizerFile = serde_json::from_slice(&bytes)
            .map_err(|error| PyValueError::new_err(format!("invalid tokenizer file: {error}")))?;
        Self::from_model_file(model).map_err(PyValueError::new_err)
    }

    /// Encode text into token IDs.
    fn encode(&self, py: Python<'_>, text: &str) -> Vec<u32> {
        py.detach(|| self.encode_inner(text))
    }

    /// Alias for `.encode()`, matching the ordinary-text API exposed by tiktoken.
    fn encode_ordinary(&self, py: Python<'_>, text: &str) -> Vec<u32> {
        py.detach(|| self.encode_inner(text))
    }

    /// Encode several strings in one Python/Rust boundary crossing.
    fn encode_batch(&self, py: Python<'_>, texts: Vec<String>) -> Vec<Vec<u32>> {
        py.detach(|| {
            texts
                .iter()
                .map(|text| self.encode_inner(text))
                .collect()
        })
    }

    /// Decode token IDs to UTF-8 text, replacing invalid byte sequences.
    fn decode(&self, tokens: Vec<u32>) -> PyResult<String> {
        let bytes = self
            .decode_bytes_inner(&tokens)
            .map_err(PyValueError::new_err)?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// Decode token IDs to their exact concatenated bytes.
    fn decode_bytes<'py>(
        &self,
        py: Python<'py>,
        tokens: Vec<u32>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self
            .decode_bytes_inner(&tokens)
            .map_err(PyValueError::new_err)?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Return the byte sequence represented by one token ID.
    fn decode_single_token_bytes<'py>(
        &self,
        py: Python<'py>,
        token_id: u32,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let token = self
            .vocab
            .get(token_id as usize)
            .ok_or_else(|| PyValueError::new_err(format!("unknown token ID {token_id}")))?;
        Ok(PyBytes::new(py, token))
    }

    /// Convenience alias for `.decode_single_token_bytes()`.
    fn token_bytes<'py>(
        &self,
        py: Python<'py>,
        token_id: u32,
    ) -> PyResult<Bound<'py, PyBytes>> {
        self.decode_single_token_bytes(py, token_id)
    }

    /// Save merge rules. The 256 base byte tokens are reconstructed on load.
    fn save(&self, path: String) -> PyResult<()> {
        let json = serde_json::to_vec_pretty(&self.model_file())
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        fs::write(path, json).map_err(|error| PyIOError::new_err(error.to_string()))
    }

    /// Return a dict mapping token bytes to token IDs, similar to tiktoken's
    /// `mergeable_ranks`. Keys are bytes because arbitrary BPE tokens need not
    /// be valid UTF-8 strings.
    #[getter]
    fn mergeable_ranks<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let result = PyDict::new(py);
        for (token_id, token_bytes) in self.vocab.iter().enumerate() {
            result.set_item(PyBytes::new(py, token_bytes), token_id)?;
        }
        Ok(result)
    }

    /// Alias for `.mergeable_ranks`.
    fn get_vocab<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.mergeable_ranks(py)
    }

    /// The total number of tokens in this vocabulary.
    #[getter]
    fn n_vocab(&self) -> usize {
        self.vocab.len()
    }

    /// Alias for `.n_vocab`.
    #[getter]
    fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Highest valid token ID (`n_vocab - 1`).
    #[getter]
    fn max_token_value(&self) -> usize {
        self.vocab.len().saturating_sub(1)
    }

    /// This implementation does not reserve special tokens.
    #[getter]
    fn special_tokens_set<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PySet>> {
        PySet::empty(py)
    }

    /// The ordered list of merge input pairs, useful for inspection/debugging.
    #[getter]
    fn merges(&self) -> Vec<Pair> {
        self.merges.clone()
    }

    fn __len__(&self) -> usize {
        self.vocab.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "BPETokenizer(n_vocab={}, merges={}, byte_level=True)",
            self.vocab.len(),
            self.merges.len()
        )
    }
}

#[pymodule]
fn _my_bpe(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<BPETokenizer>()?;
    Ok(())
}
