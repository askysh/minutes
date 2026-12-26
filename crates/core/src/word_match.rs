//! Compare the words of two texts of the same speech.
//!
//! Two decodes of one piece of audio seldom agree on punctuation, case or
//! every word. So these functions compare words, not characters, and say how
//! much two texts share. The caller decides how much is enough.

fn is_cjk_char(c: char) -> bool {
    matches!(
        c as u32,
        // CJK Unified Ideographs + Extension A + Compatibility Ideographs
        0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFAFF
            // CJK Unified Ideographs Extensions B-G
            | 0x20000..=0x3FFFF
            // Hiragana, Katakana, Katakana Phonetic Extensions, Halfwidth Katakana
            | 0x3040..=0x309F
            | 0x30A0..=0x30FF
            | 0x31F0..=0x31FF
            | 0xFF66..=0xFF9F
            // Hangul Jamo, Compatibility Jamo, Syllables
            | 0x1100..=0x11FF
            | 0x3130..=0x318F
            | 0xAC00..=0xD7AF
    )
}

/// The words of `text` in lower case, without punctuation at their edges.
/// Chinese, Japanese and Korean give one word for each character.
pub(crate) fn normalized_words(text: &str) -> Vec<String> {
    let mut words = Vec::new();
    for chunk in text.split_whitespace() {
        if !chunk.chars().any(is_cjk_char) {
            let normalized = chunk
                .trim_matches(|c: char| !c.is_alphanumeric())
                .to_lowercase();
            if !normalized.is_empty() {
                words.push(normalized);
            }
            continue;
        }
        // CJK transcripts omit spaces between words, so emit one token per
        // CJK/Kana/Hangul character while keeping contiguous non-CJK runs
        // (e.g. "Zoom", "Q3") intact (#1496).
        let mut run = String::new();
        for c in chunk.chars() {
            if is_cjk_char(c) {
                if !run.is_empty() {
                    words.push(std::mem::take(&mut run));
                }
                words.push(c.to_string());
            } else if c.is_alphanumeric() {
                for lc in c.to_lowercase() {
                    run.push(lc);
                }
            } else if !run.is_empty() {
                words.push(std::mem::take(&mut run));
            }
        }
        if !run.is_empty() {
            words.push(run);
        }
    }
    words
}

/// The length of the longest row of words that is in both texts.
pub(crate) fn longest_run(a: &[String], b: &[String]) -> usize {
    let mut longest = 0;
    // `ending[j]` is the length of the row that ends at `b[j - 1]`.
    let mut ending = vec![0usize; b.len() + 1];
    for word in a {
        for j in (0..b.len()).rev() {
            ending[j + 1] = if *word == b[j] { ending[j] + 1 } else { 0 };
            longest = longest.max(ending[j + 1]);
        }
    }
    longest
}

/// How many words of `a` are in `b` in the same order, with any words between
/// them.
pub(crate) fn words_in_order(a: &[String], b: &[String]) -> usize {
    let mut previous = vec![0usize; b.len() + 1];
    let mut current = previous.clone();
    for word in a {
        for j in 0..b.len() {
            current[j + 1] = if *word == b[j] {
                previous[j] + 1
            } else {
                previous[j + 1].max(current[j])
            };
        }
        std::mem::swap(&mut previous, &mut current);
    }
    previous[b.len()]
}

/// Whether a transcript line has no words outside `()` or `[]`, as in
/// "(phone ringing)" or "- [music]". Such a line describes a sound. It says
/// nothing about the meeting, so it gives no title and no project.
pub(crate) fn is_bracketed_only(line: &str) -> bool {
    let mut closing = None;
    let mut bracketed = false;
    for c in line.chars() {
        match closing {
            Some(end) if c == end => closing = None,
            Some(_) => {}
            None if c == '(' || c == '[' => {
                closing = Some(if c == '(' { ')' } else { ']' });
                bracketed = true;
            }
            None if c.is_alphanumeric() => return false,
            None => {}
        }
    }
    bracketed && closing.is_none()
}

/// Whether `text` is mostly the same few words. A loop of six words is too
/// short for [`whisper_guard::find_repetition_loop`].
pub(crate) fn has_few_different_words(text: &str) -> bool {
    let words = normalized_words(text);
    let different: std::collections::HashSet<&String> = words.iter().collect();
    words.len() >= 6 && different.len() * 3 <= words.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compare(a: &str, b: &str) -> (usize, usize) {
        let (a, b) = (normalized_words(a), normalized_words(b));
        assert_eq!(longest_run(&a, &b), longest_run(&b, &a));
        assert_eq!(words_in_order(&a, &b), words_in_order(&b, &a));
        (longest_run(&a, &b), words_in_order(&a, &b))
    }

    #[test]
    fn words_are_compared_without_case_and_punctuation() {
        assert_eq!(compare("The gate, please!", "the GATE please"), (3, 3));
        assert_eq!(compare("", "the gate"), (0, 0));
        assert_eq!(compare("...", "..."), (0, 0));
    }

    #[test]
    fn a_changed_word_ends_a_row_but_not_the_order() {
        assert_eq!(
            compare("we paint the old gate green", "we paint the new gate green"),
            (3, 5)
        );
        assert_eq!(compare("one two three", "three two one"), (1, 1));
    }

    #[test]
    fn the_same_word_again_and_again_is_few_different_words() {
        assert!(has_few_different_words("gate gate gate gate gate gate"));
        assert!(has_few_different_words(
            "so the the the the the the the the"
        ));
        assert!(!has_few_different_words("no no no no"));
        assert!(!has_few_different_words(
            "we paint the gate and then we paint the old bench"
        ));
    }
}
