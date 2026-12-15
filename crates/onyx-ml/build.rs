fn main() {
    // The `laravel` feature embeds these at compile time.
    println!("cargo::rerun-if-changed=database/migrations");
}
