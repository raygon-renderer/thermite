//! Prints the generated `Simd` grid, one slot per line with its bounds. `just simd-grid-doc`
//! writes the output to the thermite skill's `references/simd-grid.md`.

fn main() {
    print!("{}", thermite_macros::simd_grid!(reference));
}
