//! Runnable demo for [`modelfold::TokenCountLM`].

use modelfold::TokenCountLM;

fn main() {
    let seq = [1u32, 2, 3, 1, 2, 3, 1, 2, 3];
    let mut lm = TokenCountLM::new(4, 8);
    lm.fold(&seq);
    let r = lm.reader();

    let ctx = [1u32, 2];
    println!("ctx {:?} -> argmax {}", ctx, r.argmax(&ctx));
    println!("bits/token {:.3}", r.bits_per_token(&seq));
    println!("generate {:?}", r.generate(&ctx, 4));

    let half = seq.len() / 2;
    let (mut a, mut b) = (TokenCountLM::new(4, 8), TokenCountLM::new(4, 8));
    a.fold_range(&seq, 0, half);
    b.fold_range(&seq, half, seq.len());
    let mut merged = TokenCountLM::new(4, 8);
    merged.merge(&a);
    merged.merge(&b);
    println!("merge exact {}", merged.signature() == lm.signature());
    merged.unfold(&b);
    println!("unfold exact {}", merged.signature() == a.signature());
}
