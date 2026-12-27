use difftop_rs::sphere_manifold_2d;
fn main() {
    let s2 = sphere_manifold_2d();
    let checksum = (s2.dimension() as i64) * 100 + s2.atlas.charts.len() as i64;
    println!(
        "PROVING difftop-rs dim={} charts={} checksum={}",
        s2.dimension(),
        s2.atlas.charts.len(),
        checksum
    );
    assert_eq!(s2.dimension(), 2);
}
