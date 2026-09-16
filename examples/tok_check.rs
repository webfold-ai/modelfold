use modelfold::tokenizer::Tokenizer;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let tok = Tokenizer::from_file(&args[1]);
    let text = std::fs::read_to_string(&args[2]).unwrap();
    let ids = tok.encode(&text);
    println!("{} {:?}", ids.len(), ids);
}
