use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

const SHADERS: &[(&str, &str)] = &[
    ("pedefeitor.vert", "pedefeitor_vert"),
    ("pedefeitor_rop.frag", "pedefeitor_rop_frag"),
    ("pedefeitor_clip.frag", "pedefeitor_clip_frag"),
    ("pedefeitor_group_mrt.frag", "pedefeitor_group_mrt_frag"),
    ("pedefeitor_elem_split.frag", "pedefeitor_elem_split_frag"),
    ("pedefeitor_fsi.frag", "pedefeitor_fsi_frag"),
    ("pedefeitor_roaa.frag", "pedefeitor_roaa_frag"),
    ("pedefeitor_resolve.comp", "pedefeitor_resolve_comp"),
];

fn find_glslang() -> Option<PathBuf> {
    if let Ok(p) = env::var("PEDEFEITOR_GLSLANG") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    for bin in ["glslangValidator", "glslang"] {
        if Command::new(bin).arg("--version").output().is_ok() {
            return Some(PathBuf::from(bin));
        }
    }
    None
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let shader_dir = manifest_dir.join("shaders");
    let checked_in_spv_dir = shader_dir.join("spv");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    println!("cargo:rerun-if-env-changed=PEDEFEITOR_GLSLANG");
    println!(
        "cargo:rerun-if-changed={}",
        shader_dir.join("abi.glsl").display()
    );
    for (src, _) in SHADERS {
        println!("cargo:rerun-if-changed={}", shader_dir.join(src).display());
    }

    let glslang = find_glslang();

    for (src, stem) in SHADERS {
        for (suffix, use_f16) in [("f16", "1"), ("f32", "0")] {
            let file_name = format!("{stem}_{suffix}.spv");
            let out_path = out_dir.join(&file_name);
            let checked_in = checked_in_spv_dir.join(&file_name);
            println!("cargo:rerun-if-changed={}", checked_in.display());

            let compiled = if let Some(ref compiler) = glslang {
                compile_with_glslang(compiler, &shader_dir, src, use_f16, &out_path)
            } else {
                false
            };

            if !compiled {
                assert!(
                    checked_in.is_file(),
                    "Missing pre-compiled SPIR-V module {} and glslangValidator not found in PATH",
                    checked_in.display()
                );
                std::fs::copy(&checked_in, &out_path).unwrap_or_else(|e| {
                    panic!(
                        "Failed to copy pre-compiled SPIR-V {} -> {}: {e}",
                        checked_in.display(),
                        out_path.display()
                    )
                });
            }
        }
    }
}

fn compile_with_glslang(
    compiler: &Path,
    shader_dir: &Path,
    src: &str,
    use_f16: &str,
    out_path: &Path,
) -> bool {
    let status = Command::new(compiler)
        .arg("-V")
        .arg("--target-env")
        .arg("vulkan1.3")
        .arg("--target-env")
        .arg("spirv1.6")
        .arg(format!("-I{}", shader_dir.display()))
        .arg(format!("-DUSE_F16={use_f16}"))
        .arg("-o")
        .arg(out_path)
        .arg(shader_dir.join(src))
        .status();
    matches!(status, Ok(s) if s.success())
}
